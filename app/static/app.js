const state = {
  token: localStorage.getItem("rag_token") || "",
  user: null,
  lastSources: [],
};

const $ = (id) => document.getElementById(id);

function escapeHtml(str) {
  return String(str || "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

async function api(path, options = {}) {
  const headers = { ...(options.headers || {}) };
  if (state.token) headers["Authorization"] = `Bearer ${state.token}`;
  const resp = await fetch(path, { ...options, headers });
  const data = await resp.json().catch(() => ({}));
  if (!resp.ok) {
    throw new Error(data.detail || data.message || `HTTP ${resp.status}`);
  }
  return data;
}

async function refreshHealth() {
  try {
    const h = await api("/health/ready");
    $("sysStatus").innerHTML =
      `后端：<b>${h.storage_backend}</b> · 模式：<b>${h.retrieval_mode}</b><br/>` +
      `有效切片：<b>${h.active_chunks}</b> · 异步队列：<b>${h.async_ingest_enabled ? "ON" : "OFF"}</b>`;
  } catch (e) {
    $("sysStatus").textContent = "健康检查异常：" + e.message;
  }
}

async function loadMe() {
  if (!state.token) {
    $("loginBox").classList.remove("hidden");
    $("profileBox").classList.add("hidden");
    return;
  }
  try {
    const me = await api("/api/me");
    state.user = me;
    $("loginBox").classList.add("hidden");
    $("profileBox").classList.remove("hidden");
    $("profName").textContent = `${me.name} (${me.username})`;
    $("profMeta").textContent = `角色：${me.role} · 认证源：${me.auth_provider}`;
    $("profTags").innerHTML = [me.department, me.position, me.current_project, me.current_location]
      .filter(Boolean)
      .map((t) => `<span class="profile-tag">${escapeHtml(t)}</span>`)
      .join("");
  } catch {
    state.token = "";
    localStorage.removeItem("rag_token");
    $("loginBox").classList.remove("hidden");
    $("profileBox").classList.add("hidden");
  }
}

async function doLogin(username, password) {
  $("loginMsg").textContent = "正在登录…";
  try {
    const res = await api("/api/login", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ username, password }),
    });
    state.token = res.access_token;
    localStorage.setItem("rag_token", state.token);
    $("loginMsg").textContent = "";
    await loadMe();
  } catch (e) {
    $("loginMsg").textContent = e.message;
  }
}

function openCitationDrawer(sourceId, quote, unitId) {
  const src = state.lastSources.find((s) => s.source_id === sourceId);
  if (!src) return;
  $("drawerTitle").textContent = `《${src.policy_name}》`;
  $("drawerSub").textContent =
    `制度号 ${src.policy_id} · 生效 ${src.effective_date} · ${src.page ? "第 " + src.page + " 页" : src.section}` +
    (src.table_id ? ` · 表格 ${src.table_id} 行 #${src.row_index}` : "");

  const escapedText = escapeHtml(src.text);
  const escapedQuote = escapeHtml(quote || "");
  const highlighted = escapedQuote && escapedText.includes(escapedQuote)
    ? escapedText.replace(escapedQuote, `<span class="highlight-quote">${escapedQuote}</span>`)
    : escapedText;

  const headerHtml = src.table_headers && src.table_headers.length
    ? `<div style="margin-bottom:10px;padding:8px;background:#eff6ff;border-radius:6px;font-size:12px;">
         <b>关联表头（Table Closure）：</b>${escapeHtml(src.table_headers.join(" | "))}
       </div>`
    : "";

  $("drawerBody").innerHTML = `
    <div class="badges">
      <span class="badge badge-ok">服务端逐字核验通过</span>
      <span class="badge badge-info">类型：${escapeHtml(src.chunk_type)}</span>
      <span class="badge badge-info">Unit: ${escapeHtml(unitId || "-")}</span>
    </div>
    ${headerHtml}
    <div style="white-space:pre-wrap;background:#f8fafc;border:1px solid #e2e8f0;padding:12px;border-radius:8px;">${highlighted}</div>
    <div style="margin-top:12px;font-size:12px;color:#64748b;">
      原件 SHA-256 摘要：<code>${escapeHtml(src.content_hash || "-")}</code><br/>
      Source ID：<code>${escapeHtml(src.source_id)}</code> · 检索得分：<code>${src.score}</code>
    </div>
  `;
  $("citationDrawer").classList.remove("hidden");
}

function renderXray(trace) {
  if (!trace) return "";
  const rows = (trace.selected_hits || [])
    .map(
      (h) => `<tr>
        <td><code>${escapeHtml(h.source_id)}</code></td>
        <td>${escapeHtml(h.stage)}${h.is_closure ? " (表头闭包)" : ""}</td>
        <td>${h.channel_ranks?.dense ?? "-"}</td>
        <td>${h.channel_ranks?.lexical ?? "-"}</td>
        <td>${h.channel_ranks?.exact ?? "-"}</td>
        <td>${h.rrf_score ?? "-"}</td>
        <td><b>${h.reranker_probability ?? h.score}</b></td>
      </tr>`
    )
    .join("");
  return `
    <details class="xray-box">
      <summary>检索轨迹 X-Ray（${trace.acl_strategy} · 可见 ${trace.acl_visible_chunks}/${trace.total_corpus_chunks} 切片 · 耗时 ${trace.timings_ms?.total_ms ?? "-"} ms）</summary>
      <div class="xray-metrics">
        <span>模式：<b>${escapeHtml(trace.mode)}</b></span>
        <span>融合候选：<b>${trace.fused_candidates}</b></span>
        <span>重排模型：<b>${escapeHtml(trace.reranker_model || "未启用")}</b></span>
        <span>阈值策略：<b>${escapeHtml(trace.threshold_applied?.type || "-")} (>=${trace.threshold_applied?.min_score ?? "-"})</b></span>
        <span>表格闭包补齐：<b>${(trace.closure_added_ids || []).length}</b></span>
      </div>
      <table class="xray-table">
        <thead><tr><th>Source ID</th><th>阶段</th><th>Dense名次</th><th>BM25名次</th><th>Exact名次</th><th>RRF分</th><th>最终分</th></tr></thead>
        <tbody>${rows || '<tr><td colspan="7">无入选切片</td></tr>'}</tbody>
      </table>
    </details>
  `;
}

function appendAnswer(question, data) {
  const feed = $("chatFeed");
  if (feed.querySelector(".empty-state")) feed.innerHTML = "";

  const userEl = document.createElement("div");
  userEl.className = "msg-user";
  userEl.textContent = question;
  feed.appendChild(userEl);

  state.lastSources = data.sources || [];
  const botEl = document.createElement("div");
  botEl.className = "msg-bot";

  if (data.code === "ANSWERED" && data.answer) {
    const claims = [data.answer.core_conclusion, ...(data.answer.detailed_rules || [])].filter(Boolean);
    const claimsHtml = claims
      .map((c, idx) => {
        const src = state.lastSources.find((s) => s.source_id === c.source_id);
        const label = src
          ? `《${src.policy_name}》${src.page ? " P." + src.page : ""}${src.row_index != null ? " 行#" + src.row_index : ""}`
          : c.source_id;
        return `
          <div class="claim-item">
            <div><b>${idx === 0 ? "核心结论：" : "规则明细："}</b>${escapeHtml(c.claim)}</div>
            <button class="cite-pill" data-sid="${escapeHtml(c.source_id)}" data-quote="${escapeHtml(c.quote)}" data-uid="${escapeHtml(c.citation_unit_id)}">
              核验原文 · ${escapeHtml(label)}
            </button>
          </div>
        `;
      })
      .join("");

    botEl.innerHTML = `
      <div class="badges">
        <span class="badge badge-ok">已核验作答 (${data.verification?.checked_claims ?? claims.length} 条引文)</span>
        ${data.has_version_conflict ? '<span class="badge badge-warn">检测到多版本冲突，请核对生效日期</span>' : ""}
        <span class="badge badge-info">耗时 ${data.duration_ms ?? "-"} ms</span>
      </div>
      ${claimsHtml}
      ${data.answer.version_note ? `<div class="hint">${escapeHtml(data.answer.version_note)}</div>` : ""}
      ${renderXray(data.xray_trace)}
    `;
  } else {
    botEl.innerHTML = `
      <div class="badges">
        <span class="badge badge-err">${escapeHtml(data.reason || data.error_code || "UNRESOLVED")}</span>
      </div>
      <div>${escapeHtml(data.message || "当前资料不足，未形成制度结论。")}</div>
      ${renderXray(data.xray_trace)}
    `;
  }

  botEl.querySelectorAll(".cite-pill").forEach((btn) => {
    btn.addEventListener("click", () => {
      openCitationDrawer(btn.dataset.sid, btn.dataset.quote, btn.dataset.uid);
    });
  });

  feed.appendChild(botEl);
  feed.scrollTop = feed.scrollHeight;
}

async function refreshDocsAndJobs() {
  try {
    const [docs, jobs] = await Promise.all([api("/api/documents"), api("/api/jobs")]);
    $("jobsList").innerHTML = jobs.length
      ? `<table class="xray-table"><thead><tr><th>文件名</th><th>状态</th><th>切片数</th><th>错误</th></tr></thead><tbody>` +
        jobs
          .map(
            (j) =>
              `<tr><td>${escapeHtml(j.filename)}</td><td><b>${escapeHtml(j.status)}</b></td><td>${j.chunk_count}</td><td>${escapeHtml(j.error_message || "-")}</td></tr>`
          )
          .join("") +
        `</tbody></table>`
      : "暂无入库任务";

    $("docsTable").innerHTML = docs.length
      ? `<table class="xray-table"><thead><tr><th>制度名</th><th>编号</th><th>生效日期</th><th>版本状态</th><th>切片</th><th>权限范围</th></tr></thead><tbody>` +
        docs
          .map((d) => {
            const scope = [...(d.access?.eligible_departments || []), ...(d.access?.eligible_projects || [])].join(", ") || "全员";
            return `<tr><td>${escapeHtml(d.policy_name)}</td><td>${escapeHtml(d.policy_id)}</td><td>${escapeHtml(d.effective_date)}</td><td><b>${escapeHtml(d.version_status)}</b></td><td>${d.chunk_count}</td><td>${escapeHtml(scope)}</td></tr>`;
          })
          .join("") +
        `</tbody></table>`
      : "暂无已入库文档";
  } catch (e) {
    $("docsTable").textContent = e.message;
  }
}

async function refreshUsersAndAudit() {
  try {
    const [users, events] = await Promise.all([api("/api/admin/users"), api("/api/admin/audit")]);
    $("usersList").innerHTML =
      `<table class="xray-table"><thead><tr><th>工号</th><th>姓名</th><th>角色</th><th>部门/项目</th><th>Token版本</th><th>操作</th></tr></thead><tbody>` +
      users
        .map(
          (u) => `<tr>
            <td>${escapeHtml(u.employee_id)}</td>
            <td>${escapeHtml(u.name)}</td>
            <td>${escapeHtml(u.role)}</td>
            <td>${escapeHtml(u.profile?.department || "-")} / ${escapeHtml(u.profile?.current_project || "-")}</td>
            <td>v${u.token_version}</td>
            <td><button class="btn-danger" data-revoke="${escapeHtml(u.employee_id)}">秒级吊销会话</button></td>
          </tr>`
        )
        .join("") +
      `</tbody></table>`;

    $("usersList").querySelectorAll("[data-revoke]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        await api(`/api/admin/users/${btn.dataset.revoke}/revoke`, { method: "POST" });
        await refreshUsersAndAudit();
      });
    });

    $("auditList").innerHTML =
      `<table class="xray-table"><thead><tr><th>时间</th><th>操作者</th><th>动作</th><th>结果</th><th>原因</th></tr></thead><tbody>` +
      events
        .map(
          (e) =>
            `<tr><td>${escapeHtml(e.occurred_at)}</td><td>${escapeHtml(e.actor_id)}</td><td>${escapeHtml(e.action)}</td><td><b>${escapeHtml(e.outcome)}</b></td><td>${escapeHtml(e.reason || "-")}</td></tr>`
        )
        .join("") +
      `</tbody></table>`;
  } catch (e) {
    $("usersList").textContent = e.message;
  }
}

// Event bindings
document.querySelectorAll(".nav-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".nav-btn").forEach((b) => b.classList.remove("active"));
    document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
    btn.classList.add("active");
    $(`tab-${btn.dataset.tab}`).classList.add("active");
    if (btn.dataset.tab === "docs") refreshDocsAndJobs();
    if (btn.dataset.tab === "audit") refreshUsersAndAudit();
  });
});

$("btnLogin").addEventListener("click", () => doLogin($("loginUser").value, $("loginPass").value));
document.querySelectorAll("[data-quick]").forEach((btn) => {
  btn.addEventListener("click", () => {
    $("loginUser").value = btn.dataset.quick;
    $("loginPass").value = "DemoPass!2026";
    doLogin(btn.dataset.quick, "DemoPass!2026");
  });
});

$("btnLogout").addEventListener("click", async () => {
  try { await api("/api/logout", { method: "POST" }); } catch {}
  state.token = "";
  localStorage.removeItem("rag_token");
  await loadMe();
});

$("btnCloseDrawer").addEventListener("click", () => $("citationDrawer").classList.add("hidden"));
$("btnRefreshDocs").addEventListener("click", refreshDocsAndJobs);
$("btnRefreshAudit").addEventListener("click", refreshUsersAndAudit);

$("askForm").addEventListener("submit", async (e) => {
  e.preventDefault();
  const q = $("questionInput").value.trim();
  if (!q) return;
  if (!state.token) { alert("请先登录"); return; }
  $("btnAsk").disabled = true;
  try {
    const res = await api("/api/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        question: q,
        include_trace: $("chkXray").checked,
        include_superseded: $("chkSuperseded").checked,
      }),
    });
    appendAnswer(q, res);
    $("questionInput").value = "";
  } catch (err) {
    alert(err.message);
  } finally {
    $("btnAsk").disabled = false;
  }
});

$("uploadForm").addEventListener("submit", async (e) => {
  e.preventDefault();
  const file = $("upFile").files[0];
  if (!file) return;
  const fd = new FormData();
  fd.append("file", file);
  fd.append("policy_id", $("upPolicyId").value);
  fd.append("policy_name", $("upPolicyName").value);
  fd.append("effective_date", $("upEffDate").value);
  const splitList = (v) => JSON.stringify(v.split(/[,，]/).map((s) => s.trim()).filter(Boolean));
  fd.append("eligible_departments", splitList($("upDepts").value));
  fd.append("eligible_projects", splitList($("upProjects").value));
  fd.append("supersede_older_versions", $("upSupersede").checked ? "true" : "false");
  $("uploadMsg").textContent = "正在提交入库…";
  try {
    const res = await api("/api/documents", { method: "POST", body: fd });
    $("uploadMsg").textContent = `提交成功：状态=${res.status}，切片=${res.chunk_count}`;
    await refreshDocsAndJobs();
    await refreshHealth();
  } catch (err) {
    $("uploadMsg").textContent = err.message;
  }
});

refreshHealth();
loadMe();
