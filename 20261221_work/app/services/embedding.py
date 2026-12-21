"""文本向量化服务（Embedding）。

对接 OpenAI 兼容的 /embeddings 接口（由环境变量 BASE_URL / OPENAI_API_KEY / EMBEDDING_MODEL 配置），
供 memory_service 做向量检索；任何失败都会降级返回 None，由调用方退化为关键词检索，不影响主流程。
"""

import logging

import httpx

from app.config import env

logger = logging.getLogger("embedding")

# 默认向量模型；需与数据库 memories.embedding 的维度（1024）保持一致
DEFAULT_EMBEDDING_MODEL = "text-embedding-v4"


async def embed(texts: list[str]) -> list[list[float]] | None:
    """调用 OpenAI 兼容的 /embeddings 接口。失败返回 None，由调用方降级为关键词检索。

    Args:
        texts: 待向量化的文本列表。

    Returns:
        与输入顺序一致的向量列表；未配置、HTTP 非 200 或发生异常时返回 None。
    """
    base = env("BASE_URL").rstrip("/")
    key = env("OPENAI_API_KEY")
    model = env("EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL)
    # 未配置 embedding 服务时直接降级
    if not base or not key:
        return None
    try:
        async with httpx.AsyncClient(timeout=30) as client:
            resp = await client.post(
                f"{base}/embeddings",
                headers={"Authorization": f"Bearer {key}"},
                json={"model": model, "input": texts},
            )
            if resp.status_code != 200:
                logger.warning("embedding failed HTTP %s: %s", resp.status_code, resp.text[:200])
                return None
            # 按 index 排序，保证返回顺序与输入一致（部分服务返回顺序不保证）
            data = sorted(resp.json()["data"], key=lambda d: d.get("index", 0))
            return [d["embedding"] for d in data]
    except Exception:
        # 网络/解析异常：记录堆栈并降级
        logger.exception("embedding request error")
        return None


def to_pgvector(values: list[float]) -> str:
    """把浮点数列表格式化为 pgvector 可接受的字符串形式，如 "[0.123,0.456]"。

    保留 8 位小数以控制 SQL 参数长度并保持足够精度。
    """
    return "[" + ",".join(f"{float(v):.8f}" for v in values) + "]"
