"""长期记忆服务。

核心能力：
1. add_memory：写入记忆；同一 user_id + kind + content 已存在时做去重合并
   （取较高重要度、补全来源与向量），并调用 embedding 服务生成 1024 维向量；
2. search_memories：混合检索——中文二元组/英文词关键词匹配（ILIKE）与
   pgvector 余弦相似度向量检索结果合并，取较高分并排序返回。

降级策略：
- embedding 未配置或调用失败时 vec 为 None，检索自动退化为纯关键词检索，
  写入时 embedding 字段保持为空，不影响主流程；
- 所有同步数据库/向量操作通过 asyncio.to_thread 执行，避免阻塞事件循环。
"""

import asyncio
import logging
import re
import uuid

from psycopg.rows import dict_row

from app.db.pool import get_pool
from app.services.embedding import embed, to_pgvector

logger = logging.getLogger("memory")


def _bigram_terms(query: str) -> list[str]:
    """把查询切成用于 ILIKE 的关键词：保留完整串、英文/数字词和中文二元组，按长度降序。

    示例："评审会时间" -> ["评审会时间", "评审会", "审会时", "会时间", ...]
    返回结果会去掉被更长词包含的短词（避免 SQL OR 条件冗余），最多保留 10 个词。

    Args:
        query: 原始查询字符串。

    Returns:
        去重、按长度降序且互相不包含的关键词列表。
    """
    q = query.strip()
    if not q:
        return []
    terms: set[str] = set()
    # 完整查询串
    terms.add(q)
    # 英文/数字/下划线词（长度 >= 2）
    for w in re.findall(r"[A-Za-z0-9_]+", q):
        if len(w) >= 2:
            terms.add(w)
    # 中文连续片段：单字保留，长度为 2 以上的片段切出所有相邻二元组
    for chunk in re.findall(r"[一-鿿]+", q):
        if len(chunk) == 1:
            terms.add(chunk)
        for i in range(len(chunk) - 1):
            terms.add(chunk[i:i + 2])
    # 去掉被更长词包含的短词，避免 SQL 条件过多
    sorted_terms = sorted(terms, key=len, reverse=True)
    kept: list[str] = []
    for t in sorted_terms:
        if not any(t in k for k in kept):
            kept.append(t)
    return kept[:10]


def _row_to_item(row: dict, score: float) -> dict:
    """把数据库行转换为对外的记忆条目字典，统一字段名与类型。"""
    created = row.get("created_at")
    return {
        "memory_id": row["id"],
        "content": row["content"],
        "kind": row.get("kind"),
        "scope": row.get("scope"),
        "source": row.get("source"),
        "importance": float(row["importance"]) if row.get("importance") is not None else None,
        "score": round(float(score), 4),
        "created_at": created.isoformat() if created else None,
    }


def _add_memory_sync(user_id, content, scope, kind, source, importance, vec) -> dict:
    """同步写入记忆（含去重合并）。由 add_memory 通过线程池调用。

    Returns:
        {"memory_id": str, "dedup": bool}，dedup=True 表示已存在相同记忆并做了更新。
    """
    pool = get_pool()
    with pool.connection() as conn:
        with conn.cursor(row_factory=dict_row) as cur:
            # 按 user_id + kind + content 查找已有记忆
            cur.execute(
                "SELECT id FROM memories WHERE user_id=%s AND kind=%s AND content=%s LIMIT 1",
                (user_id, kind, content),
            )
            existing = cur.fetchone()
            if existing:
                # 已存在：重要度取较大值，来源/向量仅在原值为空时补全
                cur.execute(
                    """UPDATE memories
                       SET importance = GREATEST(COALESCE(importance, 0), %s),
                           source = COALESCE(source, %s),
                           embedding = COALESCE(embedding, %s::vector)
                       WHERE id = %s""",
                    (importance, source, vec, existing["id"]),
                )
                return {"memory_id": existing["id"], "dedup": True}

            # 不存在：生成新 ID 并插入
            memory_id = "mem_" + uuid.uuid4().hex[:16]
            cur.execute(
                """INSERT INTO memories (id, user_id, scope, kind, content, source, importance, embedding)
                   VALUES (%s, %s, %s, %s, %s, %s, %s, %s::vector)""",
                (memory_id, user_id, scope, kind, content, source, importance, vec),
            )
            return {"memory_id": memory_id, "dedup": False}


async def add_memory(
    user_id: str,
    content: str,
    scope: str = "user",
    kind: str = "fact",
    source: str | None = None,
    importance: float = 0.5,
) -> dict:
    """写入或更新一条长期记忆。

    Args:
        user_id: 用户 ID。
        content: 记忆内容。
        scope: 作用域，默认 "user"。
        kind: 记忆类型，默认 "fact"。
        source: 来源标记（可选）。
        importance: 重要度 0~1，超出范围会被裁剪。

    Returns:
        {"memory_id": str, "dedup": bool}

    Raises:
        ValueError: user_id 或 content 为空。
    """
    user_id = (user_id or "").strip()
    content = (content or "").strip()
    if not user_id:
        raise ValueError("user_id 不能为空")
    if not content:
        raise ValueError("content 不能为空")
    # 重要度裁剪到 [0, 1]
    importance = max(0.0, min(1.0, float(importance)))

    # 生成向量（失败时 emb 为 None，退化为仅关键词检索）
    emb = await embed([content])
    vec = to_pgvector(emb[0]) if emb else None
    return await asyncio.to_thread(
        _add_memory_sync, user_id, content, scope, kind, source, importance, vec
    )


def _search_memories_sync(user_id, terms, top_k, kind, vec) -> list[dict]:
    """同步执行混合检索：关键词匹配 + 向量检索，合并后按分数排序返回前 top_k 条。

    Args:
        user_id: 用户 ID。
        terms: 关键词列表（来自 _bigram_terms）。
        top_k: 返回条数上限。
        kind: 可选记忆类型过滤。
        vec: 查询向量字符串（pgvector 格式），为 None 时跳过向量检索。

    Returns:
        排序后的记忆条目列表。
    """
    results: dict[str, dict] = {}  # id -> item，用于合并两种检索结果
    pool = get_pool()
    with pool.connection() as conn:
        with conn.cursor(row_factory=dict_row) as cur:
            # 1) 关键词匹配（中文二元组 OR）
            if terms:
                like_conds = " OR ".join(["content ILIKE %s"] * len(terms))
                params: list = [user_id] + [f"%{t}%" for t in terms]
                kind_sql = ""
                if kind:
                    kind_sql = " AND kind = %s"
                    params.append(kind)
                params.append(top_k)
                cur.execute(
                    f"""SELECT id, content, kind, scope, source, importance, created_at
                        FROM memories
                        WHERE user_id = %s AND ({like_conds}){kind_sql}
                        ORDER BY importance DESC NULLS LAST, created_at DESC
                        LIMIT %s""",
                    params,
                )
            else:
                # 空查询：按重要度与时间列出该用户的全部记忆
                params = [user_id]
                kind_sql = ""
                if kind:
                    kind_sql = " AND kind = %s"
                    params.append(kind)
                params.append(top_k)
                cur.execute(
                    f"""SELECT id, content, kind, scope, source, importance, created_at
                        FROM memories
                        WHERE user_id = %s{kind_sql}
                        ORDER BY importance DESC NULLS LAST, created_at DESC
                        LIMIT %s""",
                    params,
                )
            # 关键词命中的记忆：分数取 max(importance, 0.6)，保证排序时有基础权重
            for row in cur.fetchall():
                imp = float(row["importance"]) if row["importance"] is not None else 0.5
                results[row["id"]] = _row_to_item(row, max(imp, 0.6))

            # 2) 向量检索（余弦相似度），与关键词结果合并取较高分
            if vec:
                params2: list = [vec, user_id]
                kind_sql = ""
                if kind:
                    kind_sql = " AND kind = %s"
                    params2.append(kind)
                params2.extend([vec, top_k])
                cur.execute(
                    f"""SELECT id, content, kind, scope, source, importance, created_at,
                               1 - (embedding <=> %s::vector) AS vec_score
                        FROM memories
                        WHERE user_id = %s AND embedding IS NOT NULL{kind_sql}
                        ORDER BY embedding <=> %s::vector
                        LIMIT %s""",
                    params2,
                )
                for row in cur.fetchall():
                    score = float(row["vec_score"] or 0.0)
                    item = _row_to_item(row, score)
                    existing = results.get(row["id"])
                    if existing:
                        # 同时被两种方式命中：保留较高分
                        existing["score"] = max(existing["score"], item["score"])
                    else:
                        results[row["id"]] = item

    # 按分数降序、创建时间降序排序，取前 top_k 条
    items = sorted(
        results.values(),
        key=lambda x: (x["score"], x["created_at"] or ""),
        reverse=True,
    )
    return items[:top_k]


async def search_memories(
    user_id: str,
    query: str = "",
    top_k: int = 5,
    kind: str | None = None,
) -> list[dict]:
    """检索用户长期记忆（关键词 + 向量混合检索）。

    Args:
        user_id: 用户 ID（必填）。
        query: 查询文本；为空时返回按重要度/时间排序的记忆列表。
        top_k: 返回条数，会被限制在 1~50。
        kind: 可选记忆类型过滤。

    Returns:
        匹配的记忆条目列表（按 score 降序）。

    Raises:
        ValueError: user_id 为空。
    """
    user_id = (user_id or "").strip()
    if not user_id:
        raise ValueError("user_id 不能为空")
    top_k = max(1, min(50, int(top_k or 5)))
    q = (query or "").strip()

    # 关键词切词 + 查询向量生成（embedding 失败时 vec 为 None）
    terms = _bigram_terms(q) if q else []
    vec = None
    if q:
        emb = await embed([q])
        if emb:
            vec = to_pgvector(emb[0])
    return await asyncio.to_thread(_search_memories_sync, user_id, terms, top_k, kind, vec)
