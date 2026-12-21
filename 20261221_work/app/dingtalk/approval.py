"""钉钉审批服务（app.dingtalk 包）。

负责调用钉钉新版 OpenAPI 发起审批实例（workflow/processInstances），
并提供基于请求内容的幂等缓存（PostgreSQL idempotency 表）：

- 调用方传了 idempotency_key 时直接使用该 key；
- 未传时对“发起人 + 模板 + 部门 + 表单 + 审批人”做 SHA-256 摘要作为幂等键，
  因此完全相同内容的重复提交会返回首次结果，不同内容可再次发起。
"""

import hashlib
import json

from app.dingtalk.client import dingtalk_request
from app.dingtalk.identity import resolve_dept_id
from app.services import idempotency

# 钉钉发起审批实例接口地址
PROCESS_INSTANCE_URL = "https://api.dingtalk.com/v1.0/workflow/processInstances"


async def create_approval(
    originator_user_id: str,
    process_code: str,
    form_component_values: list[dict],
    dept_id: int | None = None,
    approver_user_ids: list[str] | None = None,
    idempotency_key: str | None = None,
) -> dict:
    """发起审批。originator_user_id 是 userId（senderStaffId），不是 unionId。

    Args:
        originator_user_id: 审批发起人 userId。
        process_code: 审批模板 processCode。
        form_component_values: 表单组件值列表，每项形如 {"name": ..., "value": ...}。
        dept_id: 发起人部门 ID；为空时自动调用钉钉用户详情接口解析。
        approver_user_ids: 审批人 userId 列表（非 unionId）。
        idempotency_key: 可选幂等键；为空时按请求内容自动生成。

    Returns:
        {"instance_id": ..., "id": ..., "raw": 钉钉原始响应}

    Raises:
        ValueError: 必填参数缺失或无法解析部门 ID。
        DingTalkError: 钉钉接口调用失败。
    """
    # 参数清洗与必填校验
    originator_user_id = (originator_user_id or "").strip()
    process_code = (process_code or "").strip()
    if not originator_user_id:
        raise ValueError("originator_user_id 不能为空")
    if not process_code:
        raise ValueError("process_code 不能为空")
    if not form_component_values:
        raise ValueError("form_component_values 不能为空")

    # 未显式传部门 ID 时，从钉钉用户详情中解析第一个部门
    if dept_id is None:
        dept_id = await resolve_dept_id(originator_user_id)
        if dept_id is None:
            raise ValueError("dept_id 未传且无法从用户详情解析（需要成员信息读权限 qyapi_get_member）")

    # 未传幂等键时按请求内容生成稳定的 SHA-256 摘要（前 32 位）
    if not idempotency_key:
        digest_src = json.dumps(
            [originator_user_id, process_code, dept_id, form_component_values, approver_user_ids or []],
            ensure_ascii=False, sort_keys=True,
        )
        idempotency_key = hashlib.sha256(digest_src.encode("utf-8")).hexdigest()[:32]
    cache_key = f"approval:{idempotency_key}"
    # 命中去重缓存则直接返回首次调用结果
    cached = await idempotency.get_idempotent_result(cache_key)
    if cached is not None:
        return cached

    # 组装钉钉接口请求体
    body: dict = {
        "originatorUserId": originator_user_id,
        "processCode": process_code,
        "deptId": int(dept_id),
        "formComponentValues": form_component_values,
    }
    if approver_user_ids:
        # 审批人的 userIds 使用 userId，不使用 unionId
        body["approvers"] = [{"actionType": "NONE", "userIds": approver_user_ids}]

    resp = await dingtalk_request("POST", PROCESS_INSTANCE_URL, json_body=body)
    result = {
        "instance_id": resp.get("instanceId"),
        "id": resp.get("instanceId"),
        "raw": resp,
    }
    # 保存幂等结果，后续相同请求直接复用
    await idempotency.save_idempotent_result(cache_key, "approval", result)
    return result
