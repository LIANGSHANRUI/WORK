"""钉钉待办服务（app.dingtalk 包）。

调用钉钉新版 OpenAPI 在指定用户下创建待办，并支持幂等：
- 幂等结果缓存在 PostgreSQL idempotency 表（key = todo:{user_id}:{source_id}）；
- source_id 会同时作为 sourceId 传给钉钉。

注意：user_id 与 executor_ids 均要求为 unionId。
"""

from urllib.parse import quote

from app.dingtalk.client import dingtalk_request
from app.services import idempotency


async def create_todo(
    user_id: str,
    subject: str,
    description: str | None = None,
    due_time_ms: int | None = None,
    executor_ids: list[str] | None = None,
    priority: int | None = None,
    notify: bool = True,
    source_id: str | None = None,
) -> dict:
    """创建待办。user_id / executor_ids 必须是 unionId（见 6.3 映射表）。

    Args:
        user_id: 待办所属用户 unionId。
        subject: 待办标题。
        description: 待办描述（可选）。
        due_time_ms: 截止时间 Unix 毫秒时间戳（可选）。
        executor_ids: 执行人 unionId 列表；为空时默认执行人为 user_id。
        priority: 优先级，只能是 10/20/30/40。
        notify: 是否开启钉钉通知。
        source_id: 业务来源 ID，同时用于幂等。

    Returns:
        {"todo_id": ..., "id": ..., "subject": ..., "raw": 钉钉原始响应}

    Raises:
        ValueError: 必填参数缺失或 priority 非法。
        DingTalkError: 钉钉接口调用失败。
    """
    # 参数清洗与校验
    user_id = (user_id or "").strip()
    subject = (subject or "").strip()
    if not user_id:
        raise ValueError("user_id 不能为空")
    if not subject:
        raise ValueError("subject 不能为空")
    if priority is not None and priority not in (10, 20, 30, 40):
        raise ValueError("priority 只能是 10/20/30/40")

    # 本地幂等缓存键：传了 source_id 才启用
    cache_key = f"todo:{user_id}:{source_id}" if source_id else None
    cached = await idempotency.get_idempotent_result(cache_key)
    if cached is not None:
        return cached

    # 执行人为空时默认落到本人
    executors = [e for e in (executor_ids or []) if e] or [user_id]
    # 组装钉钉待办请求体
    body: dict = {
        "subject": subject,
        "executorIds": executors,
        "notifyConfigs": {"dingNotify": "1" if notify else "0"},
    }
    if description:
        body["description"] = description
    if due_time_ms is not None:
        body["dueTime"] = int(due_time_ms)
    if priority is not None:
        body["priority"] = int(priority)
    if source_id:
        body["sourceId"] = source_id

    # unionId 做路径转义；operatorId 查询参数指定操作人
    url = f"https://api.dingtalk.com/v1.0/todo/users/{quote(user_id, safe='')}/tasks"
    resp = await dingtalk_request("POST", url, json_body=body, params={"operatorId": user_id})
    result = {
        "todo_id": resp.get("id"),
        "id": resp.get("id"),
        "subject": subject,
        "raw": resp,
    }
    # 保存幂等结果
    await idempotency.save_idempotent_result(cache_key, "todo", result)
    return result
