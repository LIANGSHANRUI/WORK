-- DingAgent 数据库表结构（PostgreSQL + pgvector）
-- 包含：记忆、消息、长任务、反馈、规则、幂等记录、回归评估记录。
-- 所有建表语句均带 IF NOT EXISTS，可在已有库上重复执行。

-- 启用 pgvector 扩展，用于记忆的向量检索
CREATE EXTENSION IF NOT EXISTS vector;

-- 长期记忆表：按用户存储事实/偏好/经验等，支持关键词与向量两种检索方式
CREATE TABLE IF NOT EXISTS memories (
  id TEXT PRIMARY KEY,                   -- 记忆 ID，形如 mem_xxxxxxxxxxxxxxxx
  user_id TEXT NOT NULL,                 -- 所属用户 ID
  scope TEXT DEFAULT 'user',             -- 作用域：user / team / global
  kind TEXT DEFAULT 'fact',              -- 类型：fact / preference / feedback / experience 等
  content TEXT NOT NULL,                 -- 记忆正文
  source TEXT,                           -- 来源标记：agent、feedback:<id> 等
  importance REAL DEFAULT 0.5,           -- 重要度 0~1，排序时优先
  embedding vector(1024),                -- 文本向量（text-embedding-v4，1024 维），检索失败时可为空
  created_at TIMESTAMPTZ DEFAULT now(),  -- 创建时间
  last_used_at TIMESTAMPTZ               -- 最近使用时间（预留）
);

-- 会话消息表：记录机器人与用户的入站/出站消息，供会话历史查询接口使用
CREATE TABLE IF NOT EXISTS messages (
  id BIGSERIAL PRIMARY KEY,              -- 自增主键，用作消息列表分页游标（after_id）
  msg_id TEXT UNIQUE NOT NULL,           -- 钉钉消息 ID（出站消息为 out:uuid），唯一约束用于幂等去重
  conversation_id TEXT,                  -- 会话 ID
  sender_staff_id TEXT,                  -- 发送人 userId（出站消息为空）
  sender_union_id TEXT,                  -- 发送人 unionId（可选）
  content TEXT,                          -- 消息文本内容
  direction TEXT DEFAULT 'in',           -- 方向：in 入站 / out 出站
  created_at TIMESTAMPTZ DEFAULT now()   -- 创建时间
);

-- 长任务表：记录异步任务的状态、进度、步骤、结果与失败信息
CREATE TABLE IF NOT EXISTS tasks (
  id TEXT PRIMARY KEY,                   -- 任务 ID，形如 tsk_xxxxxxxxxxxxxxxx
  conversation_id TEXT,                  -- 来源会话 ID
  user_id TEXT,                          -- 发起用户 userId
  instruction TEXT,                      -- 任务指令文本
  status TEXT DEFAULT 'queued',          -- 状态：queued / running / succeeded / failed / cancelled
  progress INT DEFAULT 0,                -- 进度百分比 0~100
  steps JSONB DEFAULT '[]'::jsonb,       -- 步骤列表，每项为 {"name", "status"}
  result JSONB,                          -- 成功结果（如 {"answer": "..."}）
  error TEXT,                            -- 失败/取消原因
  cancel_requested BOOLEAN DEFAULT false,-- 是否已请求取消（Worker 每步开始前检查）
  retry_count INT DEFAULT 0,             -- 已重试次数（超过 TASK_MAX_RETRIES 进入死信队列）
  context JSONB DEFAULT '{}'::jsonb,     -- 任务上下文：session_webhook、task_type、steps 配置等
  idempotency_key TEXT UNIQUE,           -- 幂等键（来自 Idempotency-Key 请求头），防止重复提交
  started_at TIMESTAMPTZ,                -- 开始执行时间
  finished_at TIMESTAMPTZ,               -- 结束时间
  created_at TIMESTAMPTZ DEFAULT now(),  -- 创建时间
  updated_at TIMESTAMPTZ DEFAULT now()   -- 最近更新时间
);

-- 用户反馈表：记录点赞/点踩/纠正，作为反思与规则提炼的输入
CREATE TABLE IF NOT EXISTS feedback (
  id TEXT PRIMARY KEY,                   -- 反馈 ID，形如 fb_xxxxxxxxxxxxxxxx
  user_id TEXT,                          -- 反馈用户 ID
  task_id TEXT,                          -- 关联长任务 ID（用于短时间窗口内去重合并）
  msg_id TEXT,                           -- 关联消息 ID（可选）
  rating TEXT,                           -- 评价：up / down / correction
  correction TEXT,                       -- 纠正内容（rating=correction 时必填）
  target TEXT,                           -- 反馈对象标记（可选）
  created_at TIMESTAMPTZ DEFAULT now()   -- 创建时间
);

-- 规则表（agent_policies）：存放由反馈反思提炼出的规则，带版本与状态
CREATE TABLE IF NOT EXISTS agent_policies (
  id BIGSERIAL PRIMARY KEY,              -- 规则 ID
  user_id TEXT,                          -- 规则归属用户（团队/全局规则可为空）
  scope TEXT,                            -- 作用域：user / team / global
  rule TEXT NOT NULL,                    -- 规则正文，会注入到 Agent 系统消息中
  source_feedback_ids JSONB,             -- 来源反馈 ID 列表
  status TEXT DEFAULT 'pending',         -- 状态：pending / active / archived
  version INT DEFAULT 1,                 -- 同一 policy_key 下的版本号，递增
  confidence REAL,                       -- 置信度 0~1，达到阈值可自动启用
  created_at TIMESTAMPTZ DEFAULT now()   -- 创建时间
);

-- 幂等记录表：缓存外部写操作的结果（日程/待办/审批），重复请求直接返回缓存结果
CREATE TABLE IF NOT EXISTS idempotency (
  key TEXT PRIMARY KEY,                  -- 幂等键
  service TEXT,                          -- 所属服务：calendar / todo / approval
  result JSONB,                          -- 首次调用成功后的结果 JSON
  created_at TIMESTAMPTZ DEFAULT now()   -- 创建时间
);

-- M3/M4/M5 增量字段与表（已在实际数据库执行）
ALTER TABLE messages ADD COLUMN IF NOT EXISTS direction TEXT DEFAULT 'in';
ALTER TABLE tasks ADD COLUMN IF NOT EXISTS retry_count INT DEFAULT 0;
ALTER TABLE tasks ADD COLUMN IF NOT EXISTS context JSONB DEFAULT '{}'::jsonb;
ALTER TABLE tasks ADD COLUMN IF NOT EXISTS idempotency_key TEXT UNIQUE;
ALTER TABLE tasks ADD COLUMN IF NOT EXISTS started_at TIMESTAMPTZ;
ALTER TABLE tasks ADD COLUMN IF NOT EXISTS finished_at TIMESTAMPTZ;
ALTER TABLE agent_policies ADD COLUMN IF NOT EXISTS policy_key TEXT;            -- 稳定主题标识，用于同主题规则版本管理
ALTER TABLE agent_policies ADD COLUMN IF NOT EXISTS updated_at TIMESTAMPTZ DEFAULT now();
ALTER TABLE agent_policies ADD COLUMN IF NOT EXISTS previous_version_id BIGINT; -- 上一生效版本 ID
CREATE INDEX IF NOT EXISTS idx_agent_policies_key ON agent_policies(policy_key);

-- 回归评估记录表：每次评估的通过率与明细，用于规则启用前的回归对比
CREATE TABLE IF NOT EXISTS eval_runs (
  id BIGSERIAL PRIMARY KEY,              -- 评估记录 ID（latest_eval_rate 取最新一条）
  pass_rate REAL,                        -- 通过率 0~1
  passed INT,                            -- 通过用例数
  total INT,                             -- 总用例数
  details JSONB,                         -- 每个用例的详细结果
  rules_snapshot JSONB,                  -- 参与评估的规则快照
  policy_id BIGINT,                      -- 触发评估的规则 ID（可为空）
  created_at TIMESTAMPTZ DEFAULT now()   -- 创建时间
);
