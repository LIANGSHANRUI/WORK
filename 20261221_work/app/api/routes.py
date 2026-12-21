"""HTTP API 路由定义（前缀 /api/v1）。

对应《钉钉机器人实现步骤》中的 13 个核心接口，以及规则管理、回归评估等扩展接口：
- 1~3   IM：被动回复、主动发消息、查询会话消息；
- 4~6   记忆与知识：写入记忆、检索记忆、文件 ingest（占位，返回 501）；
- 7~9   长任务：提交、查询、取消；
- 10~12 办公写操作：创建日程、创建待办、发起审批；
- 13    反馈与自学：提交反馈并异步触发反思；
- 扩展：规则列表/启用/回滚、回归评估执行。

约定：
- 所有接口统一使用 verify_token 依赖鉴权（router 级 dependencies）；
- 成功响应统一为 {"code": 0, "message": "ok", "data": ..., "trace_id": ...}；
- 业务校验错误抛 400，外部钉钉错误转 502，资源不存在 404，状态冲突 409。
"""

from fastapi import APIRouter, Depends, Header, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator

from app.api.deps import trace_id_of, verify_token
from app.dingtalk import DingTalkError, approval, calendar, messaging, todo
from app.services import (
    feedback_service,
    memory_service,
    message_service,
    policy_service,
    task_service,
)

# 所有路由统一挂在 /api/v1 下，并在路由级别统一执行 token 鉴权
router = APIRouter(prefix="/api/v1", dependencies=[Depends(verify_token)])


# ---------- 响应/异常辅助函数 ----------

def _ok(request: Request, data: dict) -> dict:
    """构造成功响应信封（code=0）。"""
    return {"code": 0, "message": "ok", "data": data, "trace_id": trace_id_of(request)}


def _bad_request(request: Request, message: str) -> HTTPException:
    """构造 400 参数/业务校验错误（统一信封放在 detail 中，由全局处理器输出）。"""
    return HTTPException(
        status_code=400,
        detail={"code": 400, "message": message, "data": {}, "trace_id": trace_id_of(request)},
    )


def _upstream_error(request: Request, err: DingTalkError) -> HTTPException:
    """把钉钉上游错误转换为 502，并限制错误详情长度避免响应过大。"""
    return HTTPException(
        status_code=502,
        detail={
            "code": 502,
            "message": f"钉钉接口调用失败（HTTP {err.status_code}）：{str(err)[:400]}",
            "data": {},
            "trace_id": trace_id_of(request),
        },
    )


def _not_implemented(request: Request, name: str) -> JSONResponse:
    """返回 501 占位响应（用于尚未实现的接口）。"""
    return JSONResponse(
        status_code=501,
        content={
            "code": 501,
            "message": f"{name} 暂未实现",
            "data": {},
            "trace_id": trace_id_of(request),
        },
    )


# ---------- 请求模型 ----------

class MemoryCreate(BaseModel):
    """POST /memories 请求体：写入一条长期记忆。"""

    user_id: str                                # 用户 ID（必填、非空）
    content: str                                # 记忆内容（必填、非空）
    scope: str = "user"                         # 作用域，默认 user
    kind: str = "fact"                          # 记忆类型，默认 fact
    source: str | None = None                   # 来源标记
    importance: float = Field(default=0.5, ge=0.0, le=1.0)  # 重要度 0~1

    @field_validator("user_id", "content")
    @classmethod
    def _non_empty(cls, v: str) -> str:
        """校验 user_id 与 content 不能为空白，并去除首尾空白。"""
        if not v or not v.strip():
            raise ValueError("不能为空")
        return v.strip()


class MemorySearch(BaseModel):
    """POST /memories/search 请求体：检索长期记忆。"""

    user_id: str                                # 用户 ID（必填、非空）
    query: str = ""                             # 查询文本，为空时退化为按重要度/时间列出
    top_k: int = Field(default=5, ge=1, le=50)  # 返回条数 1~50
    kind: str | None = None                     # 可选按记忆类型过滤

    @field_validator("user_id")
    @classmethod
    def _non_empty_user(cls, v: str) -> str:
        """校验 user_id 不能为空白并去除首尾空白。"""
        if not v or not v.strip():
            raise ValueError("不能为空")
        return v.strip()


class TimePoint(BaseModel):
    """日程起止时间点。"""

    date_time: str                              # ISO 8601 时间字符串（建议带时区）
    time_zone: str = "Asia/Shanghai"            # 时区，默认北京时间


class CalendarEventCreate(BaseModel):
    """POST /calendar/events 请求体：创建钉钉日程（user_id 为 unionId）。"""

    user_id: str                                # 日程所属用户 unionId
    summary: str                                # 日程标题
    description: str | None = None              # 日程描述
    start: TimePoint                            # 开始时间
    end: TimePoint                              # 结束时间
    attendee_union_ids: list[str] | None = None # 参会人 unionId 列表
    reminders: list[dict] | None = None         # 提醒配置，如 [{"minutes": 15}]
    online_meeting: dict | None = None  # 预留字段，当前版本不传给钉钉
    idempotency_key: str | None = None          # 幂等键，重复请求返回同一结果


class TodoCreate(BaseModel):
    """POST /todos 请求体：创建钉钉待办（user_id 为 unionId）。"""

    user_id: str                                # 待办所属用户 unionId
    subject: str                                # 待办标题
    description: str | None = None              # 待办描述
    due_time_ms: int | None = None              # 截止时间（Unix 毫秒时间戳）
    executor_ids: list[str] | None = None       # 执行人 unionId 列表，空则默认本人
    priority: int | None = None                 # 优先级：10/20/30/40
    notify: bool = True                         # 是否开启钉钉通知
    source_id: str | None = None                # 业务来源 ID，也用于幂等


class ApprovalCreate(BaseModel):
    """POST /approvals/instances 请求体：发起钉钉审批实例。"""

    originator_user_id: str                     # 发起人 userId（senderStaffId）
    process_code: str                           # 审批模板 processCode
    dept_id: int | None = None                  # 发起人部门 ID，空则自动从用户详情解析
    form_component_values: list[dict]           # 表单组件值列表
    approver_user_ids: list[str] | None = None  # 审批人 userId 列表
    idempotency_key: str | None = None          # 幂等键


class ReplyRequest(BaseModel):
    """POST /im/replies 请求体：通过 sessionWebhook 被动回复。"""

    session_webhook: str                        # 钉钉回调携带的会话 Webhook
    text: str                                   # 回复文本内容
    msg_key: str = "sampleText"                 # 保留字段（当前实现固定按文本消息回复）
    is_group: bool = False                      # 保留字段（是否群聊，当前实现不区分）


class MessageSendRequest(BaseModel):
    """POST /im/messages 请求体：主动发送消息。"""

    target_type: str                            # 目标类型：user（单聊）/ group（群聊）
    user_ids: list[str] | None = None           # 单聊接收人 userId 列表
    open_conversation_id: str | None = None     # 群聊会话 ID
    msg_key: str = "sampleText"                 # 消息模板 key
    content: dict                               # 消息内容，需包含 content 字段


class TaskCreate(BaseModel):
    """POST /tasks 请求体：提交长任务。"""

    conversation_id: str                        # 来源会话 ID
    user_id: str                                # 发起用户 userId
    instruction: str                            # 任务指令
    context: dict | None = None                 # 任务上下文（webhook、步骤配置等）
    priority: int | None = None                 # 优先级（写入 context.priority）


class FeedbackCreate(BaseModel):
    """POST /feedback 请求体：提交用户反馈。"""

    user_id: str                                # 用户 ID
    rating: str                                 # 评价：up / down / correction
    correction: str | None = None               # 纠正内容（correction 时必填）
    task_id: str | None = None                  # 关联任务 ID
    msg_id: str | None = None                   # 关联消息 ID
    target: str | None = None                   # 反馈对象标记


# ---------- 1~3 IM ----------

# 1. 通过 sessionWebhook 被动回复当前会话
@router.post("/im/replies")
async def reply_im(body: ReplyRequest, request: Request):
    try:
        res = await messaging.reply_webhook(
            session_webhook=body.session_webhook,
            text=body.text,
        )
    except ValueError as e:
        # 参数校验失败（如 webhook/text 为空）→ 400
        raise _bad_request(request, str(e))
    except DingTalkError as e:
        # 钉钉 webhook 返回 4xx/5xx → 502
        raise _upstream_error(request, e)
    return _ok(request, res)


# 2. 主动发送单聊/群聊消息
@router.post("/im/messages")
async def send_im_message(body: MessageSendRequest, request: Request):
    # 兼容 {"content": "xxx"} 结构，必须提供非空文本
    text = body.content.get("content") if isinstance(body.content, dict) else None
    if not text:
        raise _bad_request(request, "content.content 不能为空")
    try:
        res = await messaging.send_active_message(
            target_type=body.target_type,
            text=str(text),
            user_ids=body.user_ids,
            open_conversation_id=body.open_conversation_id,
            msg_key=body.msg_key,
        )
    except ValueError as e:
        raise _bad_request(request, str(e))
    except DingTalkError as e:
        raise _upstream_error(request, e)
    return _ok(request, res)


# 3. 查询本系统落库的会话消息（游标分页：after_id 之后的 limit 条）
@router.get("/im/conversations/{conversation_id:path}/messages")
async def get_conversation_messages(
    conversation_id: str, request: Request, limit: int = 50, after_id: int = 0
):
    # conversation_id 使用 :path 转换器，兼容其中包含 "/" 的会话 ID
    data = await message_service.list_messages(conversation_id, limit=limit, after_id=after_id)
    return _ok(request, data)


# ---------- 4~6 记忆与知识 ----------

# 4. 写入长期记忆（去重合并 + 生成 embedding）
@router.post("/memories")
async def create_memory(body: MemoryCreate, request: Request):
    try:
        result = await memory_service.add_memory(
            user_id=body.user_id,
            content=body.content,
            scope=body.scope,
            kind=body.kind,
            source=body.source,
            importance=body.importance,
        )
    except ValueError as e:
        raise _bad_request(request, str(e))
    return _ok(request, result)


# 5. 检索长期记忆（关键词 + 向量混合检索）
@router.post("/memories/search")
async def search_memories(body: MemorySearch, request: Request):
    try:
        items = await memory_service.search_memories(
            user_id=body.user_id, query=body.query, top_k=body.top_k, kind=body.kind
        )
    except ValueError as e:
        raise _bad_request(request, str(e))
    return _ok(request, {"items": items})


# 6. 文件 ingest：尚未实现，返回 501 占位
@router.post("/files/ingest")
async def ingest_file(request: Request):
    return _not_implemented(request, "POST /files/ingest")


# ---------- 7~9 长任务 ----------

# 7. 提交长任务，返回 202 Accepted；支持 Idempotency-Key 幂等
@router.post("/tasks", status_code=202)
async def create_task(
    body: TaskCreate,
    request: Request,
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
):
    try:
        res = await task_service.create_task(
            conversation_id=body.conversation_id,
            user_id=body.user_id,
            instruction=body.instruction,
            context=body.context,
            priority=body.priority,
            idempotency_key=idempotency_key,
        )
    except ValueError as e:
        raise _bad_request(request, str(e))
    return _ok(request, res)


# 8. 查询任务状态、进度与结果
@router.get("/tasks/{task_id}")
async def get_task(task_id: str, request: Request):
    task = await task_service.get_task(task_id)
    if task is None:
        raise HTTPException(
            status_code=404,
            detail={"code": 404, "message": f"任务不存在：{task_id}", "data": {}, "trace_id": trace_id_of(request)},
        )
    return _ok(request, task)


# 9. 请求取消任务（queued/running 可取消）
@router.post("/tasks/{task_id}/cancel")
async def cancel_task(task_id: str, request: Request):
    try:
        res = await task_service.request_cancel(task_id)
    except KeyError:
        # 任务不存在 → 404
        raise HTTPException(
            status_code=404,
            detail={"code": 404, "message": f"任务不存在：{task_id}", "data": {}, "trace_id": trace_id_of(request)},
        )
    except ValueError as e:
        # 任务已结束、不可取消 → 409 状态冲突
        raise HTTPException(
            status_code=409,
            detail={"code": 409, "message": str(e), "data": {}, "trace_id": trace_id_of(request)},
        )
    return _ok(request, res)


# ---------- 10~12 办公写操作 ----------

# 10. 创建钉钉日程
@router.post("/calendar/events")
async def create_calendar_event(body: CalendarEventCreate, request: Request):
    try:
        result = await calendar.create_event(
            user_id=body.user_id,
            summary=body.summary,
            start=body.start.model_dump(),      # 转为 dict 供服务层使用
            end=body.end.model_dump(),
            description=body.description,
            attendee_union_ids=body.attendee_union_ids,
            reminders=body.reminders,
            idempotency_key=body.idempotency_key,
        )
    except ValueError as e:
        raise _bad_request(request, str(e))
    except DingTalkError as e:
        raise _upstream_error(request, e)
    return _ok(request, result)


# 11. 创建钉钉待办
@router.post("/todos")
async def create_todo(body: TodoCreate, request: Request):
    try:
        result = await todo.create_todo(
            user_id=body.user_id,
            subject=body.subject,
            description=body.description,
            due_time_ms=body.due_time_ms,
            executor_ids=body.executor_ids,
            priority=body.priority,
            notify=body.notify,
            source_id=body.source_id,
        )
    except ValueError as e:
        raise _bad_request(request, str(e))
    except DingTalkError as e:
        raise _upstream_error(request, e)
    return _ok(request, result)


# 12. 发起钉钉审批实例
@router.post("/approvals/instances")
async def create_approval_instance(body: ApprovalCreate, request: Request):
    try:
        result = await approval.create_approval(
            originator_user_id=body.originator_user_id,
            process_code=body.process_code,
            dept_id=body.dept_id,
            form_component_values=body.form_component_values,
            approver_user_ids=body.approver_user_ids,
            idempotency_key=body.idempotency_key,
        )
    except ValueError as e:
        raise _bad_request(request, str(e))
    except DingTalkError as e:
        raise _upstream_error(request, e)
    return _ok(request, result)


# ---------- 13 反馈与自学 ----------

# 13. 提交用户反馈（落库、写记忆并投递反思任务到 Redis Stream）
@router.post("/feedback")
async def create_feedback(body: FeedbackCreate, request: Request):
    try:
        res = await feedback_service.submit_feedback(
            user_id=body.user_id,
            rating=body.rating,
            correction=body.correction,
            task_id=body.task_id,
            msg_id=body.msg_id,
            target=body.target,
        )
    except ValueError as e:
        raise _bad_request(request, str(e))
    return _ok(request, res)


# ---------- 扩展：规则（agent_policies）查询 / 启用 / 回滚、回归评估 ----------

# 查询规则列表，可按 user_id、status 过滤
@router.get("/policies")
async def list_policies(request: Request, user_id: str | None = None, status: str | None = None):
    items = await policy_service.list_policies(user_id=user_id, status=status)
    return _ok(request, {"items": items})


# 启用指定规则（可能触发回归评估；评估下降超过阈值时自动回滚）
@router.post("/policies/{policy_id}/activate")
async def activate_policy(policy_id: int, request: Request):
    try:
        res = await policy_service.activate_policy(policy_id)
    except KeyError:
        raise HTTPException(
            status_code=404,
            detail={"code": 404, "message": f"规则不存在：{policy_id}", "data": {}, "trace_id": trace_id_of(request)},
        )
    except ValueError as e:
        raise _bad_request(request, str(e))
    return _ok(request, res)


# 回滚指定生效规则到同主题的上一版本
@router.post("/policies/{policy_id}/rollback")
async def rollback_policy(policy_id: int, request: Request):
    try:
        res = await policy_service.rollback_policy(policy_id)
    except KeyError:
        raise HTTPException(
            status_code=404,
            detail={"code": 404, "message": f"规则不存在：{policy_id}", "data": {}, "trace_id": trace_id_of(request)},
        )
    except ValueError as e:
        # 仅 active 规则允许回滚，其余状态返回 409
        raise HTTPException(
            status_code=409,
            detail={"code": 409, "message": str(e), "data": {}, "trace_id": trace_id_of(request)},
        )
    return _ok(request, res)


# 手动触发一次全量生效规则的回归评估
@router.post("/evals/run")
async def run_evals(request: Request):
    # 延迟导入，避免 API 启动时加载 evals 依赖（与运行时评估共享同一实现）
    from evals.run import evaluate_rules, record_eval_run
    # 取所有 active 规则并去重
    policies = await policy_service.list_policies(status="active")
    rules: list[str] = []
    for p in policies:
        if p["rule"] not in rules:
            rules.append(p["rule"])
    result = await evaluate_rules(rules)
    await record_eval_run(result, rules=rules, policy_id=None)
    return _ok(request, result)
