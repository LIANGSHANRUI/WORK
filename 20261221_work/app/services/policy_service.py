"""规则（agent_policies）管理与版本控制服务。

规则来源：用户反馈经反思任务（worker/reflection.py）提炼生成，初始状态为 pending；
当置信度达到 AUTO_ACTIVATE_CONFIDENCE 时自动进入启用流程。

版本管理：
- 同一主题（policy_key）的规则共享 key、version 递增；
- 激活新版本时会归档同 key 的其他 active 版本；
- 若存在上一生效版本且回归评估通过率下降超过 ROLLBACK_DROP_THRESHOLD，
  则自动回滚（新版本归档、不生效）。

评估联动：
- activate_policy 调用 evals.run.evaluate_rules 跑固定用例；
- 评估结果与历史通过率对比后落库 eval_runs。
"""

import asyncio
import hashlib
import json
import logging
from datetime import datetime

from psycopg.rows import dict_row

from app.db.pool import get_pool

logger = logging.getLogger("policy")

# 置信度达到该阈值时，反思任务会自动启用规则
AUTO_ACTIVATE_CONFIDENCE = 0.8
# 回归评估通过率下降超过该阈值时，自动回滚（不启用新版本）
ROLLBACK_DROP_THRESHOLD = 0.15


def _iso(v):
    """把 datetime 转为 ISO 字符串，其他类型原样返回（用于 JSON 响应序列化）。"""
    return v.isoformat() if isinstance(v, datetime) else v


def _public(row: dict) -> dict:
    """把 agent_policies 表行转换为对外输出的字典（裁剪字段并转换时间格式）。"""
    return {
        "policy_id": row["id"],
        "user_id": row.get("user_id"),
        "scope": row.get("scope"),
        "rule": row.get("rule"),
        "source_feedback_ids": row.get("source_feedback_ids") or [],
        "status": row.get("status"),
        "version": row.get("version"),
        "confidence": row.get("confidence"),
        "policy_key": row.get("policy_key"),
        "previous_version_id": row.get("previous_version_id"),
        "created_at": _iso(row.get("created_at")),
        "updated_at": _iso(row.get("updated_at")),
    }


def _add_suggestion_sync(user_id, scope, rule, confidence, key, feedback_ids):
    """同步插入一条 pending 规则建议。

    - policy_key 格式：{scope}:{user_id 或 global}:{主题 key 或规则内容 sha1 前 10 位}；
      同一主题的规则共享 policy_key，便于按版本管理；
    - version = 该 policy_key 下当前最大版本 + 1；
    - previous_version_id 记录同 key 下当前 active 的版本 ID（如果有）。
    """
    policy_key = f"{scope}:{user_id or 'global'}:{(key or hashlib.sha1(rule.encode('utf-8')).hexdigest()[:10]).strip()}"
    pool = get_pool()
    with pool.connection() as conn:
        with conn.cursor(row_factory=dict_row) as cur:
            # 计算新版本号
            cur.execute("SELECT COALESCE(MAX(version), 0) AS maxv FROM agent_policies WHERE policy_key = %s", (policy_key,))
            version = int(cur.fetchone()["maxv"]) + 1
            # 查找同 key 当前生效版本，记录为上一版本
            cur.execute(
                "SELECT id FROM agent_policies WHERE policy_key = %s AND status = 'active' ORDER BY version DESC LIMIT 1",
                (policy_key,),
            )
            prev = cur.fetchone()
            prev_id = prev["id"] if prev else None
            cur.execute(
                """INSERT INTO agent_policies
                       (user_id, scope, rule, source_feedback_ids, status, version, confidence, policy_key, previous_version_id)
                   VALUES (%s, %s, %s, %s::jsonb, 'pending', %s, %s, %s, %s)
                   RETURNING *""",
                (user_id, scope, rule, json.dumps(feedback_ids or [], ensure_ascii=False),
                 version, confidence, policy_key, prev_id),
            )
            return _public(cur.fetchone())


async def add_rule_suggestion(user_id, rule, confidence, key=None, scope="user", feedback_ids=None) -> dict:
    """新增一条待启用（pending）的规则建议，返回规则对外字典。"""
    return await asyncio.to_thread(
        _add_suggestion_sync, user_id, scope, rule, float(confidence), key, feedback_ids or []
    )


def _get_policy_sync(policy_id: int) -> dict | None:
    """同步按主键查询规则原始表行。"""
    pool = get_pool()
    with pool.connection() as conn:
        with conn.cursor(row_factory=dict_row) as cur:
            cur.execute("SELECT * FROM agent_policies WHERE id = %s", (policy_id,))
            return cur.fetchone()


def _set_status_sync(policy_id: int, status: str):
    """同步更新规则状态并刷新 updated_at。"""
    pool = get_pool()
    with pool.connection() as conn:
        with conn.cursor() as cur:
            cur.execute("UPDATE agent_policies SET status = %s, updated_at = now() WHERE id = %s", (status, policy_id))


async def set_status(policy_id: int, status: str) -> None:
    """异步更新规则状态。"""
    await asyncio.to_thread(_set_status_sync, policy_id, status)


def _active_same_key_sync(policy_key: str, exclude_id: int) -> int | None:
    """同步查询同 policy_key 下除 exclude_id 外的 active 规则 ID；没有返回 None。"""
    pool = get_pool()
    with pool.connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT id FROM agent_policies WHERE policy_key = %s AND status = 'active' AND id <> %s LIMIT 1",
                (policy_key, exclude_id),
            )
            row = cur.fetchone()
            return int(row[0]) if row else None


async def _archive_same_key(policy_key: str, exclude_id: int) -> int | None:
    """归档同 policy_key 下的其他 active 版本，返回被归档的那条规则 ID（没有则 None）。"""
    prev_active = await asyncio.to_thread(_active_same_key_sync, policy_key, exclude_id)
    pool = get_pool()

    def _run():
        # 把同 key 的其他 active 规则置为 archived
        with pool.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "UPDATE agent_policies SET status = 'archived', updated_at = now() WHERE policy_key = %s AND status = 'active' AND id <> %s",
                    (policy_key, exclude_id),
                )
    await asyncio.to_thread(_run)
    return prev_active


async def activate_policy(policy_id: int, run_eval: bool = True) -> dict:
    """启用一条规则。若同 key 存在已生效的上一版本且回归评估下降超阈值，则自动回滚（不启用）。

    Args:
        policy_id: 规则 ID。
        run_eval: 是否在启用前执行回归评估（默认 True）。

    Returns:
        包含 activated、auto_rolled_back、eval、policy 等字段的结果字典。

    Raises:
        KeyError: 规则不存在。
        ValueError: 规则已归档，不能启用。
    """
    row = await asyncio.to_thread(_get_policy_sync, policy_id)
    if row is None:
        raise KeyError(policy_id)
    # 已生效：直接返回幂等结果
    if row["status"] == "active":
        return {"activated": True, "policy": _public(row), "already_active": True}
    # 已归档：不允许重新启用
    if row["status"] == "archived":
        raise ValueError(f"规则 {policy_id} 已归档，不能再启用")

    policy_key = row.get("policy_key") or f"user:{row.get('user_id')}:{row['id']}"

    # 候选规则集 = 当前生效规则（排除同 key）+ 本规则
    current_rules = await list_active_rules(row.get("user_id") or "", exclude_key=policy_key)
    candidate_rules = [r["rule"] for r in current_rules] + [row["rule"]]

    # 记录同 key 的上一生效版本 ID，用于判断是否需要回归对比
    prev_active_id = await asyncio.to_thread(_active_same_key_sync, policy_key, policy_id)
    eval_result = None
    baseline_rate = None
    if run_eval:
        try:
            # 延迟导入，避免服务层启动时依赖 evals 模块
            from evals.run import evaluate_rules, latest_eval_rate, record_eval_run
            if prev_active_id is not None:
                # 只有存在上一版本时才需要基线通过率用于对比
                baseline_rate = await asyncio.to_thread(latest_eval_rate)
            eval_result = await evaluate_rules(candidate_rules, policy_id=policy_id)
            await record_eval_run(eval_result, rules=candidate_rules, policy_id=policy_id)
        except Exception:
            # 评估失败不阻塞启用流程，按“无评估结果”处理
            logger.exception("regression eval failed policy_id=%s", policy_id)
            eval_result = None

    # 回归评估下降超阈值：自动回滚（归档新版本，保留上一版本 active）
    if (
        prev_active_id is not None
        and eval_result is not None
        and baseline_rate is not None
        and baseline_rate - eval_result["pass_rate"] > ROLLBACK_DROP_THRESHOLD
    ):
        # 自动回滚：候选版本不生效，保留上一版本
        await set_status(policy_id, "archived")
        return {
            "activated": False,
            "auto_rolled_back": True,
            "reason": f"回归通过率下降 {baseline_rate:.2f} -> {eval_result['pass_rate']:.2f}，超过阈值 {ROLLBACK_DROP_THRESHOLD}",
            "baseline_pass_rate": baseline_rate,
            "eval": eval_result,
            "policy": _public(await asyncio.to_thread(_get_policy_sync, policy_id)),
        }

    # 正常启用：先归档同 key 的旧版本，再把本规则置为 active
    archived_prev = await _archive_same_key(policy_key, policy_id)
    await set_status(policy_id, "active")
    updated = await asyncio.to_thread(_get_policy_sync, policy_id)
    return {
        "activated": True,
        "auto_rolled_back": False,
        "baseline_pass_rate": baseline_rate,
        "eval": eval_result,
        "policy": _public(updated),
        "archived_previous_policy_id": archived_prev,
    }


def _rollback_sync(policy_id: int) -> dict:
    """同步执行规则回滚：归档当前 active 规则，并恢复同 key 版本号最大的更早版本。

    Returns:
        {"found": False}：规则不存在；
        {"found": True, "active": False, "status": ...}：规则不是 active；
        {"found": True, "active": True, "rolled_back_to": 上一版本行, "archived_policy_id": ...}。
    """
    pool = get_pool()
    with pool.connection() as conn:
        with conn.cursor(row_factory=dict_row) as cur:
            cur.execute("SELECT * FROM agent_policies WHERE id = %s", (policy_id,))
            row = cur.fetchone()
            if row is None:
                return {"found": False}
            if row["status"] != "active":
                return {"found": True, "active": False, "status": row["status"]}
            # 查找同 policy_key 中版本号更小的最近一版
            cur.execute(
                """SELECT * FROM agent_policies
                   WHERE policy_key = %s AND version < %s AND id <> %s
                   ORDER BY version DESC LIMIT 1""",
                (row["policy_key"], row["version"], policy_id),
            )
            prev = cur.fetchone()
            # 归档当前规则
            cur.execute("UPDATE agent_policies SET status = 'archived', updated_at = now() WHERE id = %s", (policy_id,))
            if prev:
                # 恢复上一版本为 active
                cur.execute("UPDATE agent_policies SET status = 'active', updated_at = now() WHERE id = %s", (prev["id"],))
            return {"found": True, "active": True, "rolled_back_to": prev, "archived_policy_id": policy_id}


async def rollback_policy(policy_id: int) -> dict:
    """回滚一条 active 规则到同主题的上一版本。

    Raises:
        KeyError: 规则不存在。
        ValueError: 规则当前不是 active 状态，不能回滚。
    """
    res = await asyncio.to_thread(_rollback_sync, policy_id)
    if not res["found"]:
        raise KeyError(policy_id)
    if not res.get("active"):
        raise ValueError(f"规则 {policy_id} 当前状态为 {res.get('status')}，只有 active 规则可以回滚")
    prev = res.get("rolled_back_to")
    return {
        "policy_id": policy_id,
        "archived_policy_id": policy_id,
        "rolled_back_to": _public(prev) if prev else None,
        "active_rule": prev["rule"] if prev else None,
    }


def _list_policies_sync(user_id=None, status=None) -> list[dict]:
    """同步查询规则列表，可按 user_id / status 过滤，最多返回 200 条。"""
    pool = get_pool()
    sql = "SELECT * FROM agent_policies WHERE 1=1"
    params: list = []
    if user_id:
        sql += " AND user_id = %s"
        params.append(user_id)
    if status:
        sql += " AND status = %s"
        params.append(status)
    sql += " ORDER BY policy_key, version DESC, id DESC LIMIT 200"
    with pool.connection() as conn:
        with conn.cursor(row_factory=dict_row) as cur:
            cur.execute(sql, params)
            return [_public(r) for r in cur.fetchall()]


async def list_policies(user_id=None, status=None) -> list[dict]:
    """异步查询规则列表。"""
    return await asyncio.to_thread(_list_policies_sync, user_id, status)


def _list_active_rules_sync(user_id: str, exclude_key: str | None = None) -> list[dict]:
    """同步查询对指定用户生效的规则。

    规则范围：该用户的 user 级规则 + 所有 team/global 级规则，可按 policy_key 排除。
    排序优先级：user > team > global，同级按置信度、版本号、ID 降序，最多 20 条。
    """
    pool = get_pool()
    params: list = [user_id or ""]
    sql = """SELECT id, user_id, scope, rule, version, confidence, policy_key
             FROM agent_policies
             WHERE status = 'active' AND (user_id = %s OR scope IN ('team', 'global'))"""
    if exclude_key:
        sql += " AND COALESCE(policy_key, '') <> %s"
        params.append(exclude_key)
    sql += """ ORDER BY CASE scope WHEN 'user' THEN 0 WHEN 'team' THEN 1 ELSE 2 END,
                        confidence DESC NULLS LAST, version DESC, id DESC LIMIT 20"""
    with pool.connection() as conn:
        with conn.cursor(row_factory=dict_row) as cur:
            cur.execute(sql, params)
            return [dict(r) for r in cur.fetchall()]


async def list_active_rules(user_id: str, exclude_key: str | None = None) -> list[dict]:
    """异步查询对指定用户生效的规则列表（用于注入 Agent 提示词与启用候选集计算）。"""
    return await asyncio.to_thread(_list_active_rules_sync, user_id, exclude_key)
