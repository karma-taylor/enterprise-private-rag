# 系统架构说明（Enterprise Private RAG）

## 1. 设计目标

本系统面向**单企业内网私有化部署**场景，解决通用开源 RAG 在企业制度、工程合规与财税文档落地中的 5 类典型生产痛点：

1. **高密级文档挤占召回名额（ACL Crowding-Out）**：传统“先查向量库 Top-K，再在应用层过滤权限”的方案，在多份高密级文档与普通员工查询高度重叠时，会导致合法文档被挤出 Top-K。本系统采用 **PostgreSQL SQL 前置过滤（Pre-filter ACL）**，将部门/岗位/员工类型/项目/地点五维白名单条件直接下推到 `pgvector` 与全文检索的 `WHERE` 子句，并在送入 LLM 前执行二次防御性校验。
2. **混合检索与余弦阈值错配**：RRF 融合分数（`rrf_k=60` 时上限约 `0.0164`）与余弦相似度量纲完全不同。本系统彻底解耦通道截断阈值：纯 Dense 走 `DENSE_MIN_SCORE`，混合检索走无静默截断重排模型的校准概率 `RERANKER_MIN_SCORE`。
3. **表格碎片化与缺失表头语义**：传统文档解析将 Word/PDF 表格整表拼接或按固定字符切分，导致数值脱离列名且无法签发精确引用。本系统按文档阅读顺序拆分原子化 `table_header` 与 `table_row`（含 `table_id`、`row_index`、`cells` 键值映射及行级 `citation_units`），重排时自动注入表头上下文，输出阶段通过 **Table Closure** 自动补齐关联表头而不挤占主证据 Top-K 名额。
4. **幻觉引文与数字篡改**：所有模型输出强制走结构化 JSON 契约，服务端对每条 `claim` 的 `source_id`、`citation_unit_id`、`content_sha256`、逐字 `quote` 子串及关键数值进行刚性核验，未通过直接拦截并记录审计事件。
5. **领域规则污染核心引擎**：核心检索引擎保持 100% 领域无关，行业术语别名、字段映射与自定义编号正则通过外部 YAML `DomainSchema` 插件按需注入。

---

## 2. 核心链路

### 2.1 异步入库与版本生命周期链路

```text
管理员上传 DOCX / PDF（携带 policy_id, effective_date, 五维 ABAC 权限）
  → 计算原件 SHA-256 归档，去重校验；可选自动将同编号更早版本标记 superseded
  → 写入 documents & ingest_jobs (status=queued)，推送 Redis 队列，接口 202 立即返回
  → 后台 Worker 消费任务：
      1) 状态切换 parsing：DOCX 阅读序段落+行级表格解析 / PDF pdfplumber 表格+文本+可选 OCR
      2) 生成语义段落切片 + 原子化 table_header / table_row 切片 + 逐字 citation_units (SHA-256)
      3) 状态切换 indexing：调用统一 Embedding 网关（本地 BGE-M3 或远程 TEI）批量向量化
      4) 单事务写入 PostgreSQL（chunks + pgvector + tsvector + GIN 权限数组），更新 status=indexed
```

### 2.2 在线问答、X-Ray 追踪与核验链路

```text
员工携带 JWT 提问
  → AuthService 校验 JWT 签名 + Redis JTI 黑名单 + Redis/DB token_version（离职/撤权秒级生效）
  → Prompt Injection 前置拦截（中英文指令覆盖/套取系统提示直接阻断）
  → HybridRetriever（Pre-filter ACL 下推）：
      ├─ Dense 通道（pgvector cosine）
      ├─ Lexical 通道（PostgreSQL tsvector + 确定性中英文/数字/日期 BM25）
      └─ Exact 通道（条款号/文号/编号/日期/数值/表格单元格精确命中 + 可选 DomainSchema）
  → 加权 RRF 融合 Top-Candidate → 长上下文无静默截断 Reranker（按校准概率阈值过滤）
  → Table Closure：为命中的 table_row 自动附带配对 table_header
  → 统一模型网关（内网私有 vLLM/Ollama 免外发审批；外部云端 API 需显式 EXTERNAL_LLM_APPROVED=true）
  → 服务端逐字核验（Verifier）+ 版本冲突检测 + 审计落库 + 返回前端高亮抽屉与 X-Ray Trace
```

---

## 3. 模块职责

| 模块 | 职责 |
| :--- | :--- |
| `app/retrieval.py` | 通用混合检索引擎（`DomainSchema` 插件、三路召回、RRF、重排阈值解耦、Table Closure、X-Ray Trace） |
| `app/parsers.py` / `app/chunking.py` | DOCX 阅读序段落与行级表格解析、PDF `pdfplumber` 表格/文本解析、可选 OCR 钩子、`citation_units` 生成 |
| `app/storage/postgres.py` | PostgreSQL + `pgvector` + `tsvector` + GIN 数组 Pre-filter ACL 持久化仓储 |
| `app/storage/memory_sqlite.py` | 零外部依赖 SQLite 仓储实现（用于 CI 单测与轻量本地运行） |
| `app/gateway.py` | 统一 LLM / Embedding / Reranker 网关（内网私有地址判定、外发审批拦截、HTTP/本地无缝切换） |
| `app/auth.py` / `app/queue.py` | JWT + Redis 秒级撤权与限流、OIDC/企微 SSO 适配层、Redis 异步入库队列 |
| `app/verifier.py` | 服务端逐字引文校验、数值防篡改检查、Prompt Injection 拦截与版本冲突检测 |
| `app/services.py` / `app/worker.py` | 异步入库编排、独立后台 Worker、问答编排与审计 |
| `app/static/` | 企业工作台 UI（员工问答、原文精确高亮抽屉、X-Ray 检索轨迹面板、入库任务与撤权管理） |
| `eval/` | 100% 公开可复现高难语料构建与 E0→E3 自动化消融评测套件 |
