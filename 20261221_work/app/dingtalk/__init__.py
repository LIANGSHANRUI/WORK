"""钉钉机器人封装包。

将项目中所有与钉钉机器人交互的代码集中到本包，对外提供统一入口：

- client：钉钉 OpenAPI 通用客户端（accessToken 缓存、鉴权请求头、重试、DingTalkError）；
- identity：userId -> unionId / deptId 映射与 Redis 缓存；
- messaging：sessionWebhook 被动回复与主动发送单聊/群聊消息；
- calendar：创建钉钉日程；
- todo：创建钉钉待办；
- approval：发起钉钉审批实例；
- stream：钉钉 Stream 模式连接器（接收回调、去重、写入入站队列、ACK）。

业务层（API 路由、Agent 工具、服务层、Worker）统一通过本包调用钉钉能力，
不再直接拼接钉钉接口地址或处理鉴权/重试细节。

使用示例：
    from app.dingtalk import DingTalkError, messaging
    await messaging.reply_webhook(webhook, "你好")
"""

from app.dingtalk import approval, calendar, identity, messaging, todo
from app.dingtalk.client import DingTalkError, dingtalk_request, get_access_token
from app.dingtalk.identity import resolve_dept_id, resolve_union_id, resolve_user_info

# 显式声明对外公开的符号，便于阅读与静态检查
__all__ = [
    "DingTalkError",
    "get_access_token",
    "dingtalk_request",
    "resolve_user_info",
    "resolve_union_id",
    "resolve_dept_id",
    "identity",
    "messaging",
    "calendar",
    "todo",
    "approval",
]
