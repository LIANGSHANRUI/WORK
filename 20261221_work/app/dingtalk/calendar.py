"""钉钉日历服务（app.dingtalk 包）。

负责调用钉钉新版 OpenAPI 在用户主日历下创建日程，并支持幂等：
- 幂等结果缓存在 PostgreSQL idempotency 表（key = calendar:{user_id}:{idempotency_key}）；
- 同时把 idempotency_key 通过 x-client-token 请求头传给钉钉，利用钉钉侧幂等能力。

注意：日程接口中的 user_id 与 attendee_union_ids 均要求为 unionId。
"""

from urllib.parse import quote

from app.dingtalk.client import dingtalk_request
from app.services import idempotency

# 默认时区：北京时间
DEFAULT_TZ = "Asia/Shanghai"


async def create_event(
    user_id: str,
    summary: str,
    start: dict,
    end: dict,
    description: str | None = None,
    attendee_union_ids: list[str] | None = None,
    reminders: list[dict] | None = None,
    idempotency_key: str | None = None,
) -> dict:
    """创建日程。user_id 必须是 unionId（见 6.3 映射表）。

    Args:
        user_id: 日程所属用户 unionId。
        summary: 日程标题。
        start: 开始时间，形如 {"date_time": "...", "time_zone": "Asia/Shanghai"}。
        end: 结束时间，结构同 start。
        description: 日程描述（可选）。
        attendee_union_ids: 参会人 unionId 列表（可选）。
        reminders: 提醒配置列表（可选），如 [{"reminder_type": "dingtalk", "minutes": 15}]。
        idempotency_key: 幂等键（可选）。

    Returns:
        {"event_id": ..., "id": ..., "summary": ..., "raw": 钉钉原始响应}

    Raises:
        ValueError: 必填参数缺失。
        DingTalkError: 钉钉接口调用失败。
    """
    # 参数清洗与必填校验
    user_id = (user_id or "").strip()
    summary = (summary or "").strip()
    if not user_id:
        raise ValueError("user_id 不能为空")
    if not summary:
        raise ValueError("summary 不能为空")
    if not start or not start.get("date_time"):
        raise ValueError("start.date_time 不能为空")
    if not end or not end.get("date_time"):
        raise ValueError("end.date_time 不能为空")

    # 本地幂等缓存键：传了 idempotency_key 才启用缓存
    cache_key = f"calendar:{user_id}:{idempotency_key}" if idempotency_key else None
    cached = await idempotency.get_idempotent_result(cache_key)
    if cached is not None:
        return cached

    # 组装钉钉日程请求体：字段名使用钉钉要求的驼峰格式
    body: dict = {
        "summary": summary,
        "start": {
            "dateTime": start["date_time"],
            "timeZone": start.get("time_zone") or DEFAULT_TZ,
        },
        "end": {
            "dateTime": end["date_time"],
            "timeZone": end.get("time_zone") or DEFAULT_TZ,
        },
    }
    if description:
        body["description"] = description
    if attendee_union_ids:
        # 日程参会人使用 unionId
        body["attendees"] = [{"id": a} for a in attendee_union_ids if a]
    if reminders:
        # 把内部下划线风格字段转换为钉钉驼峰风格
        mapped = []
        for r in reminders:
            mapped.append({
                "reminderType": r.get("reminder_type") or "dingtalk",
                "minutes": int(r.get("minutes", 15)),
            })
        body["reminders"] = mapped

    # 传 x-client-token 让钉钉侧也按幂等键去重
    headers = {"x-client-token": idempotency_key} if idempotency_key else None
    # unionId 放入 URL 路径前做转义，避免特殊字符破坏路径
    url = f"https://api.dingtalk.com/v1.0/calendar/users/{quote(user_id, safe='')}/calendars/primary/events"
    resp = await dingtalk_request("POST", url, json_body=body, headers=headers)
    result = {
        "event_id": resp.get("id"),
        "id": resp.get("id"),
        "summary": summary,
        "raw": resp,
    }
    # 保存幂等结果
    await idempotency.save_idempotent_result(cache_key, "calendar", result)
    return result
