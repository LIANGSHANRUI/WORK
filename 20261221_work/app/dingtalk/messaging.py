"""钉钉机器人消息服务（app.dingtalk 包）。

包含两种发送方式：
1. reply_webhook：通过钉钉回调携带的 sessionWebhook 被动回复当前会话，
   sessionWebhook 自带会话凭证，无需 accessToken；
2. send_active_message：使用应用 accessToken 主动发消息，
   单聊走 robot/oToMessages/batchSend，群聊走 robot/groupMessages/send。

注意：主动消息的 userIds 使用 userId(staffId)，不是 unionId。
"""

import json
import logging

import httpx

from app.config import env
from app.dingtalk.client import DingTalkError, dingtalk_request

logger = logging.getLogger("im")

# 主动发送单聊消息接口（机器人批量单人发送）
BATCH_SEND_URL = "https://api.dingtalk.com/v1.0/robot/oToMessages/batchSend"
# 主动发送群聊消息接口
GROUP_SEND_URL = "https://api.dingtalk.com/v1.0/robot/groupMessages/send"


async def reply_webhook(session_webhook: str, text: str) -> dict:
    """通过 sessionWebhook 被动回复当前会话。

    Args:
        session_webhook: 钉钉回调中的会话 Webhook 地址。
        text: 回复的文本内容。

    Returns:
        {"sent": True}

    Raises:
        ValueError: webhook 或文本为空。
        DingTalkError: webhook 返回 HTTP >= 400。
    """
    if not session_webhook:
        raise ValueError("session_webhook 不能为空")
    if not text:
        raise ValueError("text 不能为空")
    # 显式声明 Content-Type: application/json，请求体为钉钉机器人文本消息格式：
    # {"msgtype": "text", "text": {"content": "消息内容"}}。
    # sessionWebhook 本身带有会话凭证，所以不需要 x-acs-dingtalk-access-token 请求头。
    header = {
        "Content-Type": "application/json",
    }
    json_data = {
        "msgtype": "text",
        "text": {"content": text},
    }
    async with httpx.AsyncClient(timeout=10) as c:
        resp = await c.post(session_webhook, json=json_data, headers=header)
    # 钉钉 webhook 返回 4xx/5xx 时抛出统一的上层错误，由路由层转换为 502 响应。
    if resp.status_code >= 400:
        raise DingTalkError(resp.status_code, f"webhook 回复失败: {resp.text[:200]}")
    return {"sent": True}


async def send_active_message(
    target_type: str,
    text: str,
    user_ids: list[str] | None = None,
    open_conversation_id: str | None = None,
    msg_key: str = "sampleText",
) -> dict:
    """主动发送钉钉消息（单聊 oToMessages/batchSend / 群聊 groupMessages/send）。

    Args:
        target_type: 目标类型："user"（单聊）或 "group"（群聊）。
        text: 消息文本。
        user_ids: 单聊接收人 userId 列表（target_type="user" 时必填）。
        open_conversation_id: 群聊会话 ID（target_type="group" 时必填）。
        msg_key: 钉钉机器人消息模板 key，默认 sampleText（纯文本）。

    Returns:
        {"sent": True, "processQueryKey": ..., "raw": 钉钉原始响应}

    Raises:
        DingTalkError: 未配置机器人 code 或钉钉接口调用失败。
        ValueError: 参数缺失或 target_type 非法。
    """
    # 机器人编码必须配置，否则钉钉拒绝请求
    robot_code = env("DINGTALK_ROBOT_CODE")
    if not robot_code:
        raise DingTalkError(500, "DINGTALK_ROBOT_CODE 未配置")
    msg_key = msg_key or "sampleText"
    # 钉钉新版主动消息的 msgParam 要求是 JSON 字符串（而不是对象）
    msg_param = json.dumps({"content": text}, ensure_ascii=False)

    # 单聊：按 userId 列表批量发送
    if target_type == "user":
        if not user_ids:
            raise ValueError("user_ids 不能为空")
        body = {
            "robotCode": robot_code,
            "userIds": user_ids,
            "msgKey": msg_key,
            "msgParam": msg_param,
        }
        resp = await dingtalk_request("POST", BATCH_SEND_URL, json_body=body)
        return {"sent": True, "processQueryKey": resp.get("processQueryKey"), "raw": resp}

    # 群聊：按 openConversationId 发送
    if target_type == "group":
        if not open_conversation_id:
            raise ValueError("open_conversation_id 不能为空")
        body = {
            "robotCode": robot_code,
            "openConversationId": open_conversation_id,
            "msgKey": msg_key,
            "msgParam": msg_param,
        }
        resp = await dingtalk_request("POST", GROUP_SEND_URL, json_body=body)
        return {"sent": True, "processQueryKey": resp.get("processQueryKey"), "raw": resp}

    raise ValueError("target_type 只能是 user 或 group")
