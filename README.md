# Enterprise Private RAG · 企业级内网私有化可信知识问答系统

面向**单企业内网私有化部署**的企业级 RAG 知识问答与合规溯源系统。聚焦企业制度、工程合规与财税文档落地中的核心难题：**前置 ACL 零越权防挤占、三路混合召回与长上下文无截断重排、DOCX/PDF 表格行级定位与表头闭包、服务端逐字引文核验，以及异步入库与秒级撤权**。

---

## 核心工程特性

- **前置 ACL 下推过滤（Pre-filter ACL）**：在 PostgreSQL（`pgvector` + `tsvector` + GIN 权限数组）查询层直接执行五维 ABAC（部门/岗位/员工类型/项目/地点）权限过滤，彻底避免高密级文档挤占普通员工召回名额，并在 LLM 输入前执行二次防御性校验。
- **通用三路混合检索 + 阈值解耦**：`Dense (BGE-M3) + Lexical (BM25 / tsvector) + Exact (文号/条款号/代码/数值/表格单元格)` 加权 RRF 融合，接入无静默截断重排（`StrictLocalReranker` / HTTP TEI），按重排校准概率做相关性截断（修复 RRF 分数与余弦阈值错配导致的召回归零缺陷）；领域词典与字段规则通过外部 YAML 插件（`config/domain_schema.example.yaml`）按需加载，核心引擎 100% 领域无关。
- **表格行级溯源与 Table Closure**：按阅读顺序将 DOCX 与 PDF 表格拆分为原子化 `table_header` 与 `table_row`，逐行签发带行列坐标与 SHA-256 的 `citation_units`；重排时注入表头语义，返回阶段自动补齐关联表头而不挤占主证据 Top-K 名额。
- **服务端原文逐字核验与安全防线**：模型强制输出结构化引文 JSON，服务端校验 `source_id`、`citation_unit_id`、SHA-256 完整性、逐字 `quote` 子串及数值一致性；前置拦截中英文 Prompt Injection；自动识别同一制度多版本冲突。
- **私有化安全底座与一键交付**：
  - **异步入库流水线**：`POST /api/documents` 返回 `202 + job_id`，由 Redis + 独立 Worker 后台完成解析、向量化与入库，支持进度查询、失败重试与版本生命周期（`active` / `superseded` / `archived`）。
  - **认证与秒级撤权**：支持本地账密与标准 OIDC / 企微·钉钉 SSO 适配层；JWT 吊销（JTI 黑名单）与 `token_version` 同步至 Redis，离职/禁用秒级失效。
  - **统一模型网关**：支持一键切换云端 API（需显式开启 `EXTERNAL_LLM_APPROVED=true`）与内网私有模型（`vLLM` / `Ollama` 免外发审批）。
  - **可观测工作台（X-Ray）**：员工端支持点击引文展开原件抽屉并高亮精确片段；管理员可展开单次问答全链路检索轨迹（前置 ACL 范围、三路排名、RRF/重排分、表头闭包及核验状态）。

---

## 工作台实景展示（PostgreSQL + pgvector + Redis 实跑截图）

### 1. 原文逐字核验高亮抽屉 + 表格行级定位 + X-Ray 检索轨迹
点击任意结论中的引文徽章，右侧抽屉高亮展示精确命中的表格行与配对表头（`Table Closure`）、原件 SHA-256 摘要及重排得分：

![原文核验与X-Ray检索轨迹](docs/screenshots/01_qa_citation_xray.png)

### 2. SQL 前置 ACL 权限隔离与 Prompt Injection 防护
工程部员工（`eng_alice`）查询财务内控部专属 500 万审批红线时，前置 ACL 过滤直接将财务文档排除在可见集之外（`NO_AUTHORIZED_EVIDENCE`，越权泄露 `0`）；指令覆盖/绕过权限请求由安全防线前置拦截：

![前置ACL隔离与注入防护](docs/screenshots/02_acl_isolation_and_guard.png)

### 3. 文档管理与 Redis 异步入库流水线
支持官方公开 PDF（如国务院令第 673 号条例）与含复杂表格 DOCX 异步入库，展示 `Ingest Jobs` 状态、切片数、生效日期、版本状态与部门权限范围：

![异步入库与文档权限管理](docs/screenshots/03_async_ingest_and_docs.png)

---

## 公开高难语料消融评测摘要

在 100% 公开可复现的 11 份结构化制度与合规文档、36 道覆盖 6 类企业难题的基准测试中（模型：`BAAI/bge-m3` + `BAAI/bge-reranker-v2-m3`，CPU 实测，详见 [EVALUATION_REPORT.md](EVALUATION_REPORT.md)），逐步叠加核心机制的实测对照如下：

| 实验配置 | Hit@1 | Hit@5 | MRR@10 | 表格闭包完整率 | ACL 越权泄露 | 拒答/注入拦截率 | 引文逐字核验通过率 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| E0: Baseline（纯 Dense + 后置 ACL） | 88.5% | 92.3% | 0.9038 | 0.0% | 0 | 70.0% | N/A |
| E1: + Hybrid RRF & Pre-filter ACL | 92.3% | **100.0%** | 0.9551 | 0.0% | 0 | 70.0% | N/A |
| E2: + Strict Reranker（概率阈值解耦） | **96.2%** | 96.2% | **0.9615** | 0.0% | 0 | **100.0%** | N/A |
| E3: Full Enterprise（+ 表格闭包 + 核验器） | **96.2%** | 96.2% | **0.9615** | **100.0%** | **0** | **100.0%** | **100.0%** |

> 运行 `python -m eval.run_ablation --backend real` 可完整复现。

---

## 快速启动

### 方式一：Docker Compose 一键私有化部署（推荐）

```bash
cp .env.example .env
# 启动 PostgreSQL (pgvector) + Redis + API + 异步入库 Worker
docker compose up -d --build

# 如需同时拉起内网私有 Ollama 模型服务（数据不出网）：
docker compose --profile local-llm up -d --build
```

访问工作台：`http://localhost:8000`（演示默认账号：`admin` / `eng_alice` / `fin_bob`，密码 `DemoPass!2026`）。

### 方式二：本地轻量开发启动（SQLite + 内存队列）

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate  |  Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```

---

## 测试与安全门禁

```bash
# 1. 运行全量单元测试与 API 端到端测试
pytest tests -v

# 2. 运行 PostgreSQL (pgvector) + Redis 实时集成测试（需先启动 docker compose up -d postgres redis）
TEST_POSTGRES_URL=postgresql://rag_user:rag_password@localhost:5433/enterprise_rag \
TEST_REDIS_URL=redis://localhost:6380/0 \
pytest tests -v

# 3. 零敏感信息脱敏扫描
python scripts/sanitization_audit.py

# 4. 复现公开语料四阶段消融评测
python -m eval.run_ablation --backend real
```

详细架构与模块设计见 [ARCHITECTURE.md](ARCHITECTURE.md)。
