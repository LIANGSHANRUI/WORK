"""钉钉身份映射模块（app.dingtalk 包）。

钉钉不同接口对用户标识的要求不同：
- 机器人消息回调、审批发起人、主动消息等使用 userId（即回调里的 senderStaffId）；
- 日程参会人、待办执行人等接口要求使用 unionId。

本模块负责把 userId 解析为 unionId 和部门 ID 列表，并把结果在 Redis 中缓存 7 天，
减少对钉钉 /topapi/v2/user/get 接口的调用。
"""

import logging

import httpx

from app.dingtalk.client import get_access_token
from app.connector.redis_client import get_redis

logger = logging.getLogger("identity")

# 钉钉旧版 oapi 查询用户详情接口
USER_GET_URL = "https://oapi.dingtalk.com/topapi/v2/user/get"
# unionId 缓存 7 天（秒）
UNION_TTL_SECONDS = 7 * 24 * 3600
# 用户部门列表缓存 7 天（秒）
USER_CACHE_TTL_SECONDS = 7 * 24 * 3600


async def resolve_user_info(user_id: str) -> dict | None:
    """userId(staffId) -> {unionid, dept_id_list}，结果缓存 Redis 7 天。

    缓存结构：
    - ding:union:{user_id} 存放 unionId；
    - ding:dept:{user_id} 存放以逗号分隔的部门 ID 列表（如 "123,456"）。

    Args:
        user_id: 钉钉 userId（senderStaffId）。

    Returns:
        成功返回 {"unionid": str, "dept_id_list": list[int]}；
        用户 ID 为空、调用失败或权限不足时返回 None（不向上抛异常）。
    """
    if not user_id:
        return None
    r = get_redis()
    key = f"ding:union:{user_id}"
    cached_union = await r.get(key)
    cached_dept = await r.get(f"ding:dept:{user_id}")
    # 命中 unionId 缓存：直接还原部门列表并返回
    if cached_union:
        dept_list = []
        if cached_dept:
            # 过滤掉非法片段后转为 int，避免脏缓存导致解析异常
            dept_list = [int(x) for x in cached_dept.split(",") if x.strip().lstrip("-").isdigit()]
        return {"unionid": cached_union, "dept_id_list": dept_list}

    try:
        # 调用钉钉旧版 oapi 接口 /topapi/v2/user/get 查询用户详情，换取 unionId 和部门列表。
        # 1) 请求头显式声明表单编码（Content-Type: application/x-www-form-urlencoded;charset=utf-8）；
        # 2) userid 和 access_token 都放在表单请求体 data 中一起提交，
        #    由 httpx 负责把 dict 编码为 form-urlencoded 字符串。
        token = await get_access_token()
        header = {
            "Content-Type": "application/x-www-form-urlencoded;charset=utf-8",
        }
        data = {
            "userid": user_id,          # 钉钉 userId（即消息里的 senderStaffId）
            "access_token": token,      # 应用级 accessToken，与请求参数放在同一个表单体中
        }
        async with httpx.AsyncClient(timeout=15) as c:
            resp = await c.post(USER_GET_URL, data=data, headers=header)
        # oapi 接口返回格式为
        # {"errcode": 0, "errmsg": "ok", "result": {"unionid": ..., "dept_id_list": [...]}}，
        # errcode == 0 表示成功，下面解析 result 并写入 Redis 缓存。
        data = resp.json()
        if data.get("errcode") == 0:
            result = data.get("result") or {}
            union_id = result.get("unionid")
            if union_id:
                dept_list = result.get("dept_id_list") or []
                # 写入 unionId 缓存；部门列表可能为空，非空时才写
                await r.set(key, union_id, ex=UNION_TTL_SECONDS)
                if dept_list:
                    await r.set(f"ding:dept:{user_id}", ",".join(str(d) for d in dept_list), ex=USER_CACHE_TTL_SECONDS)
                logger.info("resolved unionId for user_id=%s", user_id)
                return {"unionid": union_id, "dept_id_list": dept_list}
        # 钉钉返回业务错误（如权限不足、用户不存在）：记录告警并返回 None
        logger.warning(
            "resolve user info failed user_id=%s errcode=%s errmsg=%s",
            user_id, data.get("errcode"), data.get("errmsg"),
        )
        return None
    except Exception:
        # 网络异常、解析失败等：记录堆栈并降级返回 None，由调用方决定后续处理
        logger.exception("resolve user info error user_id=%s", user_id)
        return None


async def resolve_union_id(user_id: str) -> str | None:
    """把 userId 解析为 unionId；解析失败返回 None。"""
    info = await resolve_user_info(user_id)
    return info["unionid"] if info else None


async def resolve_dept_id(user_id: str) -> int | None:
    """把 userId 解析为其所属的第一个部门 ID；无部门或解析失败返回 None。"""
    info = await resolve_user_info(user_id)
    if info and info.get("dept_id_list"):
        return int(info["dept_id_list"][0])
    return None
