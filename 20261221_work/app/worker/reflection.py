"""反馈反思子 Agent。

触发方式：feedback_service.submit_feedback 向 Redis Stream 投递 type=reflect 消息，
由 Worker 的 process_task_entry 异步调用 process_reflect(feedback_id)。

处理流程：
1. 从 feedback 表读取反馈记录，若关联了 task_id 则加载任务轨迹；
2. 加载用户已有记忆（最近 10 条）与当前生效规则，拼装复盘提示词；
3. 调用大模型（结构化输出 ReflectionResult）：
   - experience：本次反馈提炼的经验总结，写入 memory（kind=experience）；
   - rules：可沉淀为长期规则的列表，写入 agent_policies（status=pending）；
4. 对每条新规则：若置信度 >= AUTO_ACTIVATE_CONFIDENCE，自动调用 activate_policy 启用
   （启用前会跑回归评估，评估下降超阈值会自动回滚）。

容错：模型调用最多尝试 2 次；任何单步异常只记录日志，不向上抛出。
"""

import logging

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from app.services import feedback_service, memory_service, policy_service, task_service
from course import course_model

logger = logging.getLogger("reflection")


class RuleSuggestion(BaseModel):
    """模型输出的单条规则建议结构。"""

    rule: str = Field(description="可复用的规则陈述，简洁明确，含具体数值/时间/格式，例如“该用户的评审会默认 14:00 开始”")
    confidence: float = Field(default=0.7, ge=0, le=1, description="置信度 0~1；用户明确纠错时给 0.85 以上")
    key: str = Field(default="", description="稳定主题标识，英文蛇形命名，同一主题规则必须用同一个 key，如 review_meeting_default_time")


class ReflectionResult(BaseModel):
    """模型反思输出的整体结构。"""

    experience: str = Field(description="本次反馈提炼出的经验总结，一到两句话")
    rules: list[RuleSuggestion] = Field(default_factory=list, description="可沉淀为长期规则的列表，没有就给空列表")


# 反思子 Agent 的系统提示词
REFLECT_SYSTEM = (
    "你是办公助理的反思子 Agent。根据用户反馈、任务轨迹和已有记忆进行复盘：\n"
    "1. 总结一条经验（experience）。\n"
    "2. 如果反馈包含可复用的偏好或纠正（特别是 rating=correction），提炼为具体可执行的规则（rules），"
    "规则里要带上明确的数值/时间/字段名；key 用稳定的英文蛇形主题标识。\n"
    "3. 置信度：用户明确纠正给 0.85~0.95；一般性点赞/点踩给 0.6~0.8；没有把握时给 0.5 以下。\n"
    "4. 只输出结构化结果。"
)


def _build_prompt(fb: dict, task_row: dict | None, memories: list[dict], active_rules: list[dict]) -> str:
    """拼装反思提示词（Markdown 风格分节）。

    包含：用户反馈、任务轨迹（若有）、已有记忆（最多 10 条）、当前生效规则。
    对过长字段做截断，控制 token 消耗。
    """
    lines = ["## 用户反馈"]
    lines.append(f"- rating: {fb.get('rating')}")
    if fb.get("correction"):
        lines.append(f"- correction: {fb.get('correction')}")
    if fb.get("target"):
        lines.append(f"- target: {fb.get('target')}")
    if fb.get("task_id"):
        lines.append(f"- task_id: {fb.get('task_id')}")
    lines.append("")
    lines.append("## 任务轨迹")
    if task_row:
        lines.append(f"- instruction: {task_row.get('instruction')}")
        lines.append(f"- status: {task_row.get('status')} progress: {task_row.get('progress')}")
        lines.append(f"- steps: {task_row.get('steps')}")
        if task_row.get("result"):
            # 结果截断到 500 字符
            lines.append(f"- result: {str(task_row.get('result'))[:500]}")
        if task_row.get("error"):
            # 错误截断到 300 字符
            lines.append(f"- error: {str(task_row.get('error'))[:300]}")
    else:
        lines.append("- 无关联长任务（来自普通对话）")
    lines.append("")
    lines.append("## 已有记忆")
    for m in memories[:10]:
        lines.append(f"- [{m.get('kind')}] {m.get('content')}")
    if not memories:
        lines.append("- 无")
    lines.append("")
    lines.append("## 当前生效规则")
    for r in active_rules:
        lines.append(f"- {r.get('rule')}")
    if not active_rules:
        lines.append("- 无")
    return "\n".join(lines)


async def _call_reflection_model(prompt_text: str) -> ReflectionResult | None:
    """调用大模型生成结构化反思结果，最多尝试 2 次；全部失败返回 None。"""
    for attempt in (1, 2):
        try:
            # with_structured_output 约束模型输出为 ReflectionResult 结构
            llm = course_model().with_structured_output(ReflectionResult)
            res = await llm.ainvoke([
                SystemMessage(content=REFLECT_SYSTEM),
                HumanMessage(content=prompt_text),
            ])
            # 兼容不同模型/解析器返回 Pydantic 对象或 dict 的情况
            if isinstance(res, ReflectionResult):
                return res
            if isinstance(res, dict):
                return ReflectionResult(**res)
        except Exception as e:
            logger.warning("reflection model call failed attempt=%s: %s", attempt, e)
    return None


async def process_reflect(feedback_id: str) -> None:
    """处理一条反馈的反思任务（由 Worker 在后台协程中调用）。

    步骤：加载反馈与上下文 -> 调用模型 -> 写入经验记忆 -> 保存规则建议并按置信度自动启用。
    """
    fb = await feedback_service.get_feedback(feedback_id)
    if not fb:
        logger.warning("feedback %s not found, drop reflect task", feedback_id)
        return
    user_id = fb.get("user_id") or ""

    # 若反馈关联了长任务，加载任务轨迹作为复盘上下文
    task_row = None
    if fb.get("task_id"):
        try:
            task_row = await task_service.get_task_row(fb["task_id"])
        except Exception:
            logger.exception("load related task failed task_id=%s", fb.get("task_id"))

    # 加载用户记忆与生效规则（任一失败均降级为空列表，不中断反思）
    memories: list[dict] = []
    active_rules: list[dict] = []
    try:
        memories = await memory_service.search_memories(user_id=user_id, query="", top_k=10)
        active_rules = await policy_service.list_active_rules(user_id)
    except Exception:
        logger.exception("load memory/policy context failed user_id=%s", user_id)

    prompt_text = _build_prompt(fb, task_row, memories, active_rules)
    result = await _call_reflection_model(prompt_text)
    if result is None:
        logger.warning("reflection discarded after retry feedback_id=%s", feedback_id)
        return

    # 经验总结写入长期记忆（kind=experience，重要度 0.8）
    if result.experience and result.experience.strip():
        try:
            await memory_service.add_memory(
                user_id=user_id,
                content=result.experience.strip(),
                kind="experience",
                source=f"feedback:{feedback_id}",
                importance=0.8,
            )
        except Exception:
            logger.exception("save experience memory failed feedback_id=%s", feedback_id)

    # 逐条处理模型提出的规则建议
    for sug in result.rules:
        rule_text = (sug.rule or "").strip()
        if not rule_text:
            continue
        # 把置信度裁剪到 [0, 1]
        conf = max(0.0, min(1.0, float(sug.confidence)))
        try:
            row = await policy_service.add_rule_suggestion(
                user_id=user_id,
                rule=rule_text,
                confidence=conf,
                key=(sug.key or None),
                scope="user",
                feedback_ids=[feedback_id],
            )
            logger.info(
                "rule suggestion saved policy_id=%s version=%s confidence=%s key=%s",
                row["policy_id"], row["version"], conf, sug.key,
            )
            # 置信度达到自动启用阈值：执行启用（内部会跑回归评估并可能自动回滚）
            if conf >= policy_service.AUTO_ACTIVATE_CONFIDENCE:
                act = await policy_service.activate_policy(row["policy_id"])
                logger.info(
                    "policy %s activation activated=%s auto_rolled_back=%s eval=%s",
                    row["policy_id"], act.get("activated"), act.get("auto_rolled_back"),
                    (act.get("eval") or {}).get("pass_rate"),
                )
                if act.get("auto_rolled_back"):
                    logger.warning("policy %s auto rolled back: %s", row["policy_id"], act.get("reason"))
        except Exception:
            logger.exception("save/activate rule failed feedback_id=%s", feedback_id)
