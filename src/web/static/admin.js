// Trang admin: giám sát, quản lý job, cập nhật Vector DB, quản lý model (API /api/admin/*, header X-Admin-Token).
const $ = (id) => document.getElementById(id);
const vn = (x, d = 1) => (x == null ? "—" : Number(x).toLocaleString("vi-VN", { maximumFractionDigits: d }));
const el = (tag, props = {}, ...kids) => { const n = Object.assign(document.createElement(tag), props); n.append(...kids); return n; };
let token = "";
try { token = sessionStorage.getItem("adminToken") || ""; } catch { /* trình duyệt chặn storage */ }

async function api(path, opts = {}) {
  const res = await fetch(path, { ...opts, headers: { "Content-Type": "application/json", "X-Admin-Token": token, ...(opts.headers || {}) } });
  const data = await res.json().catch(() => ({}));
  if (res.status === 401) { showLogin("Mã admin không đúng hoặc đã đổi."); throw new Error("401"); }
  if (!res.ok) throw new Error(data.detail || `Lỗi ${res.status}`);
  return data;
}

function showLogin(msg) {
  $("panel").hidden = true;
  $("login").hidden = false;
  $("login-error").hidden = !msg;
  $("login-error").textContent = msg || "";
  $("token").focus();
}

$("login").addEventListener("submit", async (e) => {
  e.preventDefault();
  token = $("token").value.trim();
  try { sessionStorage.setItem("adminToken", token); } catch { /* bỏ qua */ }
  start();
});

async function start() {
  const btn = $("login").querySelector("button");
  btn.disabled = true;
  btn.textContent = "Đang tải… (lần đầu sau khi bật server có thể mất 1–2 phút)";
  try {
    const ov = await api("/api/admin/overview");
    $("login").hidden = true;
    $("panel").hidden = false;
    renderOverview(ov);
    loadJobs();
  } catch (err) {
    if (err.message !== "401") showLogin(err.message);
  } finally {
    btn.disabled = false;
    btn.textContent = "Vào trang quản trị";
  }
}

// ---------- Giám sát + Vector DB + Model (cùng 1 lần gọi overview) ----------
const STATUS_VN = { done: "Xong", error: "Lỗi", running: "Đang chạy", review: "Chờ người dùng", queued: "Xếp hàng" };
const FIELD_VN = { title: "chức danh", years_experience: "số năm", education: "học vấn", skills: "kỹ năng" };

function renderOverview(ov) {
  const r = ov.runs, db = ov.db || {};
  $("busy-line").textContent = ov.busy ? "Máy đang xử lý một CV." : "Máy đang rảnh.";
  const fields = Object.entries(r.review.fields).map(([k, n]) => `${FIELD_VN[k] || k} ${n}`).join(", ");
  const tiles = [
    ["Lượt chạy gần đây", vn(r.n_runs, 0), `${vn(r.n_done, 0)} xong, ${vn(r.n_error, 0)} lỗi`],
    ["Không ra việc nào", vn(r.n_empty, 0), "lượt xong nhưng danh sách trống"],
    ["Thời gian / CV", r.total_s.p50 != null ? `${vn(r.total_s.p50)} giây` : "—", `trung vị; p95 ${vn(r.total_s.p95)} giây`],
    ["Người dùng sửa hồ sơ", r.review.n ? `${vn(r.review.n_edited, 0)}/${vn(r.review.n, 0)}` : "—", fields || "chưa có lượt sửa"],
    ["Lượt agent tự điều chỉnh", vn(r.agent?.n_runs_adjusted ?? 0, 0),
      Object.entries(r.agent?.actions || {}).map(([k, n]) => `${k} ${n}`).join(", ") || "chưa có"],
    ["Đọc CV trên CV thật", ov.feedback?.n ? `P ${vn(ov.feedback.skill_precision, 2)} · R ${vn(ov.feedback.skill_recall, 2)}` : "—",
      ov.feedback?.n ? `kỹ năng, từ ${vn(ov.feedback.n, 0)} lượt người dùng kiểm tra (${vn(ov.feedback.n_consent, 0)} đồng ý lưu CV); chức danh giữ nguyên ${vn(100 * ov.feedback.field_unchanged.title, 0)}%` : "chưa có phản hồi"],
    ["Job trong Vector DB", vn(db.total, 0), db.error ? db.error : `${vn(db.with_embedding, 0)} có vector`],
  ];
  $("tiles").replaceChildren(...tiles.map(([k, v, s]) => el("div", { className: "tile" },
    el("dt", { textContent: k }), el("dd", { className: "tile-v", textContent: v }), el("dd", { className: "tile-s", textContent: s }))));

  const max = Math.max(1, ...r.steps.map((s) => s.p50 || 0));
  $("steps-table").tBodies[0].replaceChildren(...r.steps.map((s) => el("tr", {},
    el("th", { scope: "row", textContent: s.label }), el("td", { className: "num", textContent: vn(s.n, 0) }),
    el("td", { className: "num", textContent: `${vn(s.p50)} s` }), el("td", { className: "num", textContent: `${vn(s.p95)} s` }),
    el("td", { className: "bar-col" }, el("span", { className: "bar", style: `--w:${(100 * (s.p50 || 0) / max).toFixed(1)}%` })))));

  $("recent-table").tBodies[0].replaceChildren(...r.recent.map((x) => el("tr", {},
    el("td", {}, el("a", { href: `/?run=${x.id}`, textContent: x.filename || x.id })),
    el("td", { textContent: STATUS_VN[x.status] || x.status, title: x.error || "" }),
    el("td", { className: "num", textContent: vn(x.seconds) }), el("td", { className: "num", textContent: vn(x.n_jobs, 0) }),
    el("td", { textContent: x.edited == null ? "—" : (x.edited.length ? x.edited.map((f) => FIELD_VN[f] || f).join(", ") : "giữ nguyên") }))));

  $("vdb-line").textContent = db.error ? db.error
    : `${vn(db.total, 0)} job, ${vn(db.with_embedding, 0)} có vector bge-m3, ${vn(db.with_skills, 0)} đã có kỹ năng (${db.skills_label}), ${vn(db.added_by_admin, 0)} job thêm từ trang này; crawl: ITviec ${vn(db.crawled?.itviec, 0)}, VietnamWorks ${vn(db.crawled?.vietnamworks, 0)}.`
      + (db.qdrant?.error ? ` ${db.qdrant.error}.` : db.qdrant ? ` Qdrant: ${vn(db.qdrant.points, 0)} job, `
        + (db.qdrant.stale_meta ? `${vn(db.qdrant.stale_meta, 0)} job metadata theo luật cũ — bấm "Cập nhật metadata".`
          : `metadata đúng luật ${db.qdrant.meta_version}.`) : "");
  renderTasks(ov.tasks);

  const m = ov.models;
  const rows = [
    ["Đọc CV (LLM)", m.cv_parser], ["Trích kỹ năng job (LLM)", `${m.job_skills} · nhãn lưu ${m.job_skills_label}`],
    ["Đọc JD (chiều JD → CV)", m.jd_parser], ["Embedding", `${m.embedding} (${m.embedding_device})`],
    ["Cross-encoder", m.reranker], ["Trọng số xếp hạng lại", Object.entries(m.rerank_weights).map(([k, v]) => `${k} ${v}`).join(" · ")],
    ["IVFFlat probes", String(m.ivfflat_probes)],
  ];
  $("model-table").tBodies[0].replaceChildren(...rows.map(([k, v]) => el("tr", {}, el("th", { scope: "row", textContent: k }), el("td", { textContent: v }))));
  const o = ov.ollama;
  $("cvp").replaceChildren(...(o.models.length ? o.models : [m.cv_parser]).map((n) =>
    el("option", { value: n, textContent: n, selected: n === m.cv_parser || n === `${m.cv_parser}:latest` })));
  $("ollama-line").textContent = o.ok
    ? `Ollama: ${o.models.length} model. Đang nạp: ${o.loaded.map((x) => `${x.name} (${vn(x.size_vram_gb)} GB VRAM)`).join(", ") || "không có"}.`
    : `Không kết nối được Ollama: ${o.error}`;
}

$("refresh").addEventListener("click", () => api("/api/admin/overview").then(renderOverview).catch(() => {}));

// ---------- Job ----------
let offset = 0;
const PAGE = 15;

async function loadJobs() {
  const q = $("q").value.trim();
  const data = await api(`/api/admin/jobs?q=${encodeURIComponent(q)}&limit=${PAGE}&offset=${offset}`);
  $("job-table").tBodies[0].replaceChildren(...(data.items.length ? data.items.map((j) => {
    const btn = el("button", { type: "button", className: "link", textContent: "Xem" });
    btn.addEventListener("click", () => showJob(j.job_id));
    return el("tr", {}, el("td", { textContent: j.title }), el("td", { textContent: j.company }),
      el("td", { textContent: j.experience || "—" }), el("td", { className: "num", textContent: j.skills.length || "—" }), el("td", {}, btn));
  }) : [el("tr", {}, el("td", { colSpan: 5, textContent: "Không có job nào khớp." }))]));
  $("prev").disabled = offset === 0;
  $("next").disabled = !data.has_more;
}

$("job-search").addEventListener("submit", (e) => { e.preventDefault(); offset = 0; loadJobs(); });
$("prev").addEventListener("click", () => { offset = Math.max(0, offset - PAGE); loadJobs(); });
$("next").addEventListener("click", () => { offset += PAGE; loadJobs(); });

async function showJob(id) {
  const j = await api(`/api/admin/jobs/${encodeURIComponent(id)}`);
  const del = el("button", { type: "button", className: "danger", textContent: "Xoá job này" });
  del.addEventListener("click", async () => {
    if (!confirm(`Xoá vĩnh viễn job "${j.title}" khỏi Vector DB?`)) return;
    await api(`/api/admin/jobs/${encodeURIComponent(id)}`, { method: "DELETE" });
    $("job-detail").hidden = true;
    loadJobs();
  });
  $("job-detail").replaceChildren(
    el("h3", { textContent: j.title }),
    el("p", { className: "path-org", textContent: `${j.company} · ${j.experience || "không rõ cấp độ"} · mã ${j.job_id} · ${j.has_embedding ? "có vector" : "CHƯA có vector"}` }),
    el("ul", { className: "tags" }, ...(j.skills.length ? j.skills : ["chưa trích kỹ năng"]).map((s) => el("li", { textContent: s }))),
    el("p", { className: "desc", textContent: j.description.length > 1200 ? `${j.description.slice(0, 1200)}…` : j.description }),
    del);
  $("job-detail").hidden = false;
  $("job-detail").scrollIntoView({ behavior: "smooth", block: "nearest" });
}

$("add-job").addEventListener("submit", async (e) => {
  e.preventDefault();
  const f = e.target, btn = f.querySelector("button[type=submit]");
  const body = { title: f.title.value.trim(), company: f.company.value.trim(), experience: f.experience.value || null,
                 description: f.description.value.trim(), extract_skills: f.extract_skills.checked };
  if (body.description.length < 50) { $("add-error").textContent = "Mô tả cần ít nhất 50 ký tự."; $("add-error").hidden = false; return; }
  btn.disabled = true; btn.textContent = "Đang nhúng…"; $("add-error").hidden = true;
  try {
    const j = await api("/api/admin/jobs", { method: "POST", body: JSON.stringify(body) });
    f.reset();
    $("q").value = j.job_id; offset = 0;
    await loadJobs();
    showJob(j.job_id);
  } catch (err) {
    $("add-error").textContent = err.message; $("add-error").hidden = false;
  } finally {
    btn.disabled = false; btn.textContent = "Thêm và nhúng vào Vector DB";
  }
});

// ---------- Việc nền ----------
let taskTimer = null;

function renderTasks(tasks) {
  $("tasks").replaceChildren(...tasks.map((t) => {
    const pct = t.total ? Math.round((100 * t.done) / t.total) : 100;
    const state = t.status === "running" ? `${t.done}/${t.total}` : t.status === "done" ? `xong ${t.done}/${t.total}` : `lỗi: ${t.error}`;
    return el("li", { className: `task ${t.status}` }, el("span", { textContent: t.label }),
      el("span", { className: "bar", style: `--w:${pct}%` }), el("span", { className: "num", textContent: state + (t.failed ? `, ${t.failed} job lỗi` : "") }));
  }));
  clearTimeout(taskTimer);
  if (tasks.some((t) => t.status === "running")) taskTimer = setTimeout(() => api("/api/admin/tasks").then(renderTasks).catch(() => {}), 3000);
}

document.querySelectorAll("form[data-task]").forEach((f) => f.addEventListener("submit", async (e) => {
  e.preventDefault();
  try {
    await api(`/api/admin/tasks/${f.dataset.task}`, { method: "POST", body: JSON.stringify({ limit: Number(f.querySelector("input").value) }) });
    renderTasks(await api("/api/admin/tasks"));
  } catch (err) { alert(err.message); }
}));

// ---------- Model ----------
$("cvp-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  try {
    const r = await api("/api/admin/models/cv-parser", { method: "PUT", body: JSON.stringify({ name: $("cvp").value }) });
    $("cvp-note").textContent = `Đã đổi: lượt tiếp theo đọc CV bằng ${r.cv_parser}.`;
    api("/api/admin/overview").then(renderOverview);
  } catch (err) { $("cvp-note").textContent = err.message; }
});

if (token) start(); else showLogin();
