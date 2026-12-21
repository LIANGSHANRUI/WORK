"""钉钉 Stream 模式连接器（app.dingtalk 包）。

职责：
1. 使用钉钉官方 dingtalk_stream SDK 建立长连接，接收机器人消息回调；
2. 按 msg_id 做 Redis SETNX 去重（TTL 1 小时），避免钉钉重复投递导致重复入队；
3. 把回调数据写入 Redis Stream（ding:inbound），由 Worker（app.worker.consumer）异步消费；
4. 入队成功后返回 ACK；入队失败返回系统异常，让钉钉重新投递，保证消息不丢。

启动方式（推荐）：
    uv run python -m app.dingtalk.stream

注意：钉钉 Stream 连接器只保留一个进程；多个连接器进程会抢占 Stream 连接。
"""

import argparse
import logging
import os
from typing import Optional

# 钉钉 Stream SDK
from dingtalk_stream import AckMessage
import dingtalk_stream
import redis.asyncio as redis
from dotenv import load_dotenv

from app.config import ROOT, env

# 以模块方式启动时，加载项目根目录的 .env
load_dotenv(ROOT / ".env")

# 钉钉应用凭据（Stream 模式）
DINGDING_ID = env("DINGDING_ID")
DINGDING_SECRET = env("DINGDING_SECRET")
# 入站消息 Stream 名称（与 Worker consumer.py 约定一致）
INBOUND_STREAM = "ding:inbound"
# 消息去重标记的过期时间（秒）：1 小时
DEDUPE_TTL_SECONDS = 3600


def setup_logger() -> logging.Logger:
    """配置连接器进程的日志输出格式。"""
    logger = logging.getLogger()
    handler = logging.StreamHandler()
    handler.setFormatter(
        logging.Formatter('%(asctime)s %(name)-8s %(levelname)-8s %(message)s [%(filename)s:%(lineno)d]'))
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    return logger


def define_options():
    """解析命令行参数：--client_id / --client_secret 默认取 .env 中的 DINGDING_ID / DINGDING_SECRET。"""
    parser = argparse.ArgumentParser()
    parser.add_argument(
        '--client_id', default=DINGDING_ID, dest='client_id',
        help='app_key or suite_key from https://open-dev.digntalk.com'
    )
    parser.add_argument(
        '--client_secret', default=DINGDING_SECRET, dest='client_secret',
        help='app_secret or suite_secret from https://open-dev.digntalk.com'
    )
    options = parser.parse_args()
    return options


class InboundMessageHandler(dingtalk_stream.ChatbotHandler):
    """机器人消息回调处理器：去重 -> 写入入站队列 -> ACK。"""

    def __init__(self, logger: logging.Logger = None):
        # 显式调用父类初始化（ChatbotHandler 继承自 CallbackHandler）
        super(dingtalk_stream.ChatbotHandler, self).__init__()
        if logger:
            self.logger = logger
        else:
            self.logger = logging.getLogger(__name__)
        # Redis 连接懒加载单例
        self._redis: Optional[redis.Redis] = None

    async def _get_redis(self) -> redis.Redis:
        """获取（首次调用时创建）连接器专用的 Redis 客户端。"""
        if self._redis is None:
            self._redis = redis.from_url(
                os.getenv("REDIS_URL", "redis://localhost:6379/0"),
                decode_responses=True,
                socket_timeout=10,
            )
        return self._redis

    async def process(self, callback: dingtalk_stream.CallbackMessage):
        """处理一条钉钉机器人消息回调。

        返回值必须是 (AckMessage.STATUS_*, message) 元组：
        - STATUS_OK：处理成功，钉钉不再重投；
        - STATUS_SYSTEM_EXCEPTION：入队失败，让钉钉重新投递该消息。
        """
        incoming_message = dingtalk_stream.ChatbotMessage.from_dict(callback.data)
        # 优先使用回调头里的 message_id；缺失时回退到消息体里的 message_id
        msg_id = callback.headers.message_id or incoming_message.message_id or ""
        text = incoming_message.text.content.strip() if incoming_message.text else ""
        sender_staff_id = callback.data.get("senderStaffId") or incoming_message.sender_staff_id or ""

        # 记录关键日志，便于排查入站消息链路
        self.logger.info("inbound message msg_id=%s conversation_id=%s sender_staff_id=%s",
                         msg_id, incoming_message.conversation_id, sender_staff_id)
        self.logger.info("callback data keys=%s", sorted(callback.data.keys()))
        # 尝试从回调数据或扩展字段读取发送人 unionId（用于消息落库与后续分析）
        sender_union_id = callback.data.get("senderUnionId") or incoming_message.extensions.get("senderUnionId") or ""

        try:
            r = await self._get_redis()
            if msg_id:
                # SETNX 去重：第一次处理返回 True；重复消息直接 ACK 跳过
                first = await r.set(f"dedupe:{msg_id}", "1", nx=True, ex=DEDUPE_TTL_SECONDS)
                if not first:
                    self.logger.info("duplicate msgId=%s skipped", msg_id)
                    return AckMessage.STATUS_OK, 'OK'
            # 只把 Worker 处理所需的字段写入入站 Stream
            await r.xadd(INBOUND_STREAM, {
                "msg_id": msg_id,
                "conversation_id": incoming_message.conversation_id or "",
                "sender_staff_id": sender_staff_id,
                "sender_union_id": sender_union_id,
                "text": text,
                "session_webhook": incoming_message.session_webhook or "",
                "session_webhook_expired_time": str(incoming_message.session_webhook_expired_time or ""),
                "is_group": "1" if incoming_message.conversation_type == "2" else "0",
                "msg_type": incoming_message.message_type or "",
            })
        except Exception:
            # 入队失败不静默丢消息：返回 500 让钉钉 Stream 重新投递
            self.logger.exception("enqueue failed msg_id=%s", msg_id)
            return AckMessage.STATUS_SYSTEM_EXCEPTION, 'ENQUEUE_FAILED'

        return AckMessage.STATUS_OK, 'OK'


def main():
    """连接器入口：建立 DingTalkStreamClient 长连接并注册机器人消息回调处理器。"""
    logger = setup_logger()
    options = define_options()

    credential = dingtalk_stream.Credential(options.client_id, options.client_secret)
    client = dingtalk_stream.DingTalkStreamClient(credential)
    # 注册机器人消息 topic 的回调处理器
    client.register_callback_handler(
        dingtalk_stream.chatbot.ChatbotMessage.TOPIC,
        InboundMessageHandler(logger),
    )
    client.start_forever()


if __name__ == '__main__':
    main()
