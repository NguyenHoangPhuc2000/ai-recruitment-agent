const $ = (id) => document.getElementById(id);
let cur = null;

async function api(url, opt) {
  const r = await fetch(url, opt);
  const j = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(typeof j.detail === "string" ? j.detail : `Lỗi ${r.status}`);
  return j;
}
// err: lỗi tạo phiên (thanh bên); werr: mọi lỗi còn lại, hiện ngay dưới tiêu đề vùng làm việc, cạnh biểu mẫu nộp CV
const fail = (e, box = "werr") => { $(box).textContent = e.message; $(box).hidden = false; };
const STATE = { queued: "Đang chờ", running: "Đang chạy", review: "Chờ xác nhận", error: "Lỗi" };
const el = (tag, cls, text) => Object.assign(document.createElement(tag), { className: cls || "", textContent: text ?? "" });

async function loadList() {
  const list = await api("/api/sessions");
  if (!list.length) $("new-wrap").open = true;  // chưa có phiên nào: mở sẵn biểu mẫu tạo
  $("list").replaceChildren(...list.map((s) => {
    const li = el("li");
    const a = el("a", "", s.name);
    a.href = `#${s.id}`;
    if (s.id === cur) a.setAttribute("aria-current", "page");
    li.append(a, el("span", "", `${s.jd_title || "không có JD"} · ${s.n_runs} CV`));
    return li;
  }));
}

function strip(matched, notSeen) {
  // theo thứ tự kỹ năng của JD: mỗi cột là cùng một kỹ năng ở mọi CV (CV chưa xong: không có ô nào)
  const order = jdSkills.filter((t) => matched.includes(t) || notSeen.includes(t));
  matched = order.filter((t) => matched.includes(t));
  notSeen = order.filter((t) => notSeen.includes(t));
  const s = el("span", "strip");
  s.setAttribute("role", "img");
  s.setAttribute("aria-label", `Đã có ${matched.length} trên ${matched.length + notSeen.length} yêu cầu`);
  order.map((t) => [t, matched.includes(t)]).forEach(([t, ok]) => {
    const c = el("i", ok ? "cell met" : "cell");
    c.title = ok ? `Có: ${t}` : `Chưa thấy trong CV: ${t}`;
    s.append(c);
  });
  return s;
}

// x = hàng của phiên (chưa xếp hạng) hoặc của /ranking
function setHead(ranked) {
  $("detail").classList.toggle("plain", !ranked);
}

function row(i, x, ranked) {
  const r = el("div", "job");
  const main = el("div", "job-main");
  const cv = x.cv || {};
  const state = x.status && x.status !== "done" ? (STATE[x.status] || x.status) + (x.error ? `: ${x.error}` : "") : "";
  main.append(el("p", "job-title", cv.name || x.filename || "CV"),
    el("p", "job-org", [cv.title, x.filename, state].filter(Boolean).join(" · ")));
  const open = el("a", "toggle", "Xem");
  open.href = `/?run=${x.id}`;
  const total = ranked ? x.matched.length + x.not_seen.length : 0;  // "9/11" như trang gốc: số yêu cầu đã có, không phải điểm
  const act = x.status === "done" ? open : el("span");
  if (!ranked) { r.append(el("span", "rank", i + 1), main, act); return r; }  // chưa xếp hạng: không có dải ô / điểm để hiện
  r.append(el("span", "rank", i >= 0 ? i + 1 : ""), main, strip(x.matched, x.not_seen),
    el("span", "fit-text" + (total ? "" : " none"), total ? `${x.matched.length}/${total}` : "–"), act);
  return r;
}

let ranked = false, timer = null, rankedDone = -1, base = "", jdSkills = [], lastRanking = [], seq = 0, initFor = null;
const PENDING = (x) => !["done", "error", "review"].includes(x.status);

// Vẽ lại đúng chế độ đang xem; phiên có JD mở ra là xếp hạng luôn. Còn CV đang chạy thì tự làm mới sau 5 giây.
async function open(id) {
  cur = id;
  clearTimeout(timer);
  const my = ++seq;  // lời gọi open() mới hơn thì bỏ kết quả của lời gọi cũ (tránh vẽ chồng, nhân đôi vòng làm mới)
  const s = await api(`/api/sessions/${id}`);
  if (my !== seq) return;
  if (initFor !== id) { initFor = id; ranked = !!s.jd_text; rankedDone = -1; $("up-wrap").open = !s.runs.length; $("werr").hidden = true; }
  const done = s.runs.filter((x) => x.status === "done").length, pending = s.runs.filter(PENDING).length;
  $("empty").hidden = true;
  $("detail").hidden = false;
  $("results-title").textContent = s.name + (s.jd_title ? ` — ${s.jd_title}` : "");
  $("rank").hidden = !s.jd_text;
  if (ranked && done !== rankedDone) {  // xếp hạng tốn thời gian (so nghĩa bằng bge-m3): chỉ tính lại khi có CV mới xong
    try {
      const r = await api(`/api/sessions/${id}/ranking`);
      if (my !== seq) return;
      rankedDone = done;
      jdSkills = r.jd.skills;
      lastRanking = r.ranking;
      base = r.ranking.length ? `Xếp theo số trong ${jdSkills.length} kỹ năng của JD mà CV đã có.` : "Chưa có CV nào chạy xong.";
    } catch (x) { ranked = false; fail(x); }  // JD không trích được kỹ năng...: lùi về danh sách
  }
  if (ranked) {  // CV đã xong xếp theo điểm, CV chưa xong (đang chạy, lỗi...) nằm dưới, không có dải ô
    setHead(true);
    $("rows").replaceChildren(...lastRanking.map((x, i) => row(i, x, true)),
      ...s.runs.filter((x) => x.status !== "done").map((x) => row(-1, { ...x, matched: [], not_seen: [] }, true)));
  } else {
    setHead(false);
    $("rows").replaceChildren(...s.runs.map((x, i) => row(i, x, false)));
  }
  $("rank").textContent = ranked ? "Về danh sách" : "Xếp hạng theo JD";
  $("jd").hidden = !ranked;
  $("jd").textContent = `JD yêu cầu: ${jdSkills.join(" · ")}`;
  const note = ranked ? base : !s.jd_text && s.runs.length ? "Phiên này không có JD nên không xếp hạng được." : s.runs.length ? "" : "Chưa có CV nào. Nộp CV ở trên.";
  $("msg").textContent = pending ? `${note ? note + " · " : ""}${done}/${s.runs.length} CV đã xong` : note;
  if (pending) timer = setTimeout(() => open(id).catch(fail), 5000);
  loadList();
}

$("new").addEventListener("submit", async (e) => {
  e.preventDefault();
  $("err").hidden = true;
  try {
    const { session_id } = await api("/api/sessions", { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify(Object.fromEntries(new FormData(e.target))) });
    e.target.reset();
    $("new-wrap").open = false;
    location.hash = session_id;
  } catch (x) { fail(x, "err"); }
});

$("files").addEventListener("change", (e) => {
  const n = e.target.files.length;
  $("files-label").textContent = n ? `${n} CV đã chọn` : "Chọn CV để nộp vào phiên";
  $("send").hidden = !n;
});

$("upload").addEventListener("submit", async (e) => {
  e.preventDefault();
  $("werr").hidden = true;
  const body = new FormData(e.target);
  body.append("session_id", cur);
  try {
    await api("/api/batches", { method: "POST", body });
    e.target.reset();
    $("files").dispatchEvent(new Event("change"));
    await open(cur);  // hiện tiến độ và tự làm mới tới khi xong
    loadList();
  } catch (x) { fail(x); }
});

$("refresh").addEventListener("click", () => open(cur).catch(fail));

$("rank").addEventListener("click", () => {
  $("werr").hidden = true;
  ranked = !ranked;
  rankedDone = -1;
  $("msg").textContent = ranked ? "Đang xếp hạng…" : "";
  open(cur).catch(fail);
});

const route = () => { const id = location.hash.slice(1); if (id) open(id).catch(fail); };
window.addEventListener("hashchange", route);
loadList().then(route).catch(fail);
