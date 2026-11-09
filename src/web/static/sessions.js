const $ = (id) => document.getElementById(id);
const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
let cur = null;

async function api(url, opt) {
  const r = await fetch(url, opt);
  const j = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(typeof j.detail === "string" ? j.detail : `Lỗi ${r.status}`);
  return j;
}
const fail = (e) => { $("err").textContent = e.message; $("err").hidden = false; };

async function loadList() {
  const list = await api("/api/sessions");
  $("list").innerHTML = list.map((s) =>
    `<li><a href="#${s.id}">${esc(s.name)}</a> — ${esc(s.jd_title) || "không có JD"}, ${s.n_runs} CV</li>`).join("");
}

async function open(id) {
  cur = id;
  const s = await api(`/api/sessions/${id}`);
  $("detail").hidden = false;
  $("d-name").textContent = `${s.name}${s.jd_title ? " — " + s.jd_title : ""}`;
  $("rank").hidden = !s.jd_text;
  $("msg").textContent = "";
  $("rows").innerHTML = "<tr><th>File</th><th>Tên</th><th>Chức danh</th><th>Trạng thái</th></tr>" + s.runs.map((r) =>
    `<tr><td><a href="/?run=${r.id}">${esc(r.filename)}</a></td><td>${esc(r.cv.name)}</td><td>${esc(r.cv.title)}</td><td>${esc(r.status)}${r.error ? ": " + esc(r.error) : ""}</td></tr>`).join("");
}

$("new").addEventListener("submit", async (e) => {
  e.preventDefault();
  $("err").hidden = true;
  try {
    const { session_id } = await api("/api/sessions", { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify(Object.fromEntries(new FormData(e.target))) });
    e.target.reset();
    await loadList();
    location.hash = session_id;
  } catch (x) { fail(x); }
});

$("upload").addEventListener("submit", async (e) => {
  e.preventDefault();
  $("err").hidden = true;
  const body = new FormData(e.target);
  body.append("session_id", cur);
  try {
    await api("/api/batches", { method: "POST", body });
    $("msg").textContent = "Đã nộp. CV chạy lần lượt; bấm lại tên phiên để làm mới.";
    e.target.reset();
    loadList();
  } catch (x) { fail(x); }
});

$("rank").addEventListener("click", async () => {
  $("err").hidden = true;
  $("msg").textContent = "Đang xếp hạng…";
  try {
    const r = await api(`/api/sessions/${cur}/ranking`);
    $("msg").textContent = `JD yêu cầu: ${r.jd.skills.join(", ")}. Chỉ tính CV đã xong; điểm = tỉ lệ kỹ năng JD thấy trong CV.`;
    $("rows").innerHTML = "<tr><th>#</th><th>File</th><th>Điểm</th><th>Có</th><th>Chưa thấy trong CV</th></tr>" + r.ranking.map((x, i) =>
      `<tr><td>${i + 1}</td><td>${esc(x.filename)}</td><td>${x.score == null ? "–" : Math.round(x.score * 100) + "%"}</td><td>${esc(x.matched.join(", "))}</td><td>${esc(x.not_seen.join(", "))}</td></tr>`).join("");
  } catch (x) { $("msg").textContent = ""; fail(x); }
});

const route = () => { const id = location.hash.slice(1); if (id) open(id).catch(fail); };
window.addEventListener("hashchange", route);
loadList().then(route).catch(fail);
