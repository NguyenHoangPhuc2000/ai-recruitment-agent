// Trang tuyển dụng. Địa chỉ: # danh sách đợt, #new tạo đợt, #<đợt>/<vị trí>/<CV> bàn duyệt.
const $ = (id) => document.getElementById(id);
const el = (tag, cls, text) => Object.assign(document.createElement(tag), { className: cls || "", textContent: text ?? "" });
let cur = null, curJd = null, curRun = null;  // đợt, vị trí, CV đang mở
let curS = null, ranking = [], jdSkills = [], timer = null, seq = 0, drawn = "";

const CODE_VN = { bad_signature: "Sai định dạng file", unreadable: "File hỏng", no_text: "Không đọc được chữ", not_cv: "Không phải CV" };
const STATE = { queued: "Đang chờ", running: "Đang đọc", review: "Chờ xác nhận hồ sơ", done: "Đang chấm" };
const BANDS = ["Ít khả năng", "Cần xem", "Nên đọc trước"];  // cùng thứ tự với agent/fit.py BANDS
const MARKS = { pick: "Chọn", maybe: "Xem lại", reject: "Loại" };
const PENDING = (x) => x.status === "queued" || x.status === "running";

async function api(url, opt) {
  const r = await fetch(url, opt);
  const j = await r.json().catch(() => ({}));
  const d = j.detail;  // chuỗi, hoặc {code, message} khi file bị từ chối lúc tải lên
  if (!r.ok) throw new Error(d && d.code ? `${CODE_VN[d.code] || d.code}: ${d.message}` : typeof d === "string" ? d : `Máy chủ báo lỗi ${r.status}. Thử lại sau ít phút.`);
  return j;
}
const send = (url, method, body) => api(url, { method, headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
const fail = (e, box = "werr") => {
  $(box).textContent = e instanceof TypeError ? "Không kết nối được máy chủ. Kiểm tra máy chủ còn chạy rồi thử lại." : e.message;
  $(box).hidden = false;
};
const same = (a, b) => (a || "").trim().toLowerCase() === (b || "").trim().toLowerCase();
const jdName = (j) => j.title || `Vị trí ${j.id}`;
// máy đôi khi đọc chức danh thành tên: khi đó tên file nói rõ hơn
const who = (x) => (x.cv?.name && !same(x.cv.name, x.cv.title) ? x.cv.name : (x.filename || "CV").replace(/\.\w+$/, ""));
const years = (cv) => (cv.years_experience != null ? `${String(cv.years_experience).replace(".", ",")} năm kinh nghiệm` : "");
const curJD = () => curS?.jds.find((j) => j.id === curJd);

// Khoá nút và đổi chữ trong lúc chờ máy (đọc mô tả mất vài giây)
async function busy(btn, label, job, box) {
  const old = btn.textContent;
  $(box || "werr").hidden = true;
  btn.disabled = true; btn.textContent = label;
  try { await job(); } catch (e) { fail(e, box); }
  btn.disabled = false; btn.textContent = old;
}
function toggle(btn, panel, on) {
  $(panel).hidden = !on;
  $(btn).setAttribute("aria-expanded", on);
}

// ---------- Điều hướng ----------
const go = (sid, jd, run) => [sid, jd, run].filter(Boolean).join("/");
function show(view) {
  for (const v of ["v-list", "v-new", "v-sess"]) $(v).hidden = v !== view;
}
async function route() {
  const [sid, jd, run] = location.hash.slice(1).split("/");
  $("werr").hidden = true;
  if (!sid || sid === "new") {
    clearTimeout(timer); seq++;
    cur = curS = null;
    document.title = "Tuyển dụng";
    show(sid ? "v-new" : "v-list");
    if (sid) $("new").elements.name.focus(); else await loadList();
    return;
  }
  const moved = sid !== cur || (jd && jd !== curJd);
  curRun = run || null;
  if (!moved && curS) { drawRows(); return; }
  if (sid !== cur) { curS = null; $("title").textContent = "Đang mở…"; }
  curJd = jd || null;
  $("filters").reset();
  await load(sid);
}
const safeRoute = () => route().catch((e) => { if (!curS && cur !== null) show("v-list"); fail(e); });

async function loadList() {
  const list = await api("/api/sessions");
  $("list-empty").hidden = !!list.length;
  $("list").replaceChildren(...list.map((s) => {
    const li = el("li"), a = el("a");
    a.href = `#${s.id}`;
    a.append(el("b", "", s.name), el("span", "", s.jd_titles.join(", ") || "Chưa có vị trí"), el("span", "", `${s.n_runs} CV`),
      el("span", "", new Date(s.created_at * 1000).toLocaleDateString("vi-VN")));
    li.append(a);
    return li;
  }));
}

// ---------- Đọc đợt tuyển + bảng của vị trí đang mở; còn CV đang chạy hoặc chờ chấm thì tự đọc lại sau 5 giây ----------
async function load(id) {
  clearTimeout(timer);
  const my = ++seq;  // lời gọi mới hơn thì bỏ kết quả của lời gọi cũ
  const s = await api(`/api/sessions/${id}`);
  if (my !== seq) return;
  const jd = s.jds.find((j) => j.id === curJd) || s.jds[0];
  const r = jd?.confirmed ? await api(`/api/sessions/${id}/ranking?jd=${jd.id}`) : null;
  if (my !== seq) return;
  const first = cur !== id || !curS;
  cur = id; curS = s; curJd = jd?.id ?? null;
  ranking = r ? r.ranking : [];
  jdSkills = r ? r.jd.skills : [];
  show("v-sess");
  document.title = `${s.name} | Tuyển dụng`;
  $("title").textContent = s.name;
  const ready = s.jds.some((j) => j.confirmed);
  if (first) {
    drawn = "";
    $("note").textContent = "";
    toggle("jd-new-btn", "jd-new", !s.jds.length);
    toggle("up-btn", "upload", ready && !s.runs.length);
  }
  $("up-btn").hidden = !ready;
  drawTabs();
  drawJd(jd);
  drawProgress(r);
  chatSync(`${id}/${curJd ?? ""}`, !!jd, jd ? ranking.length : s.runs.filter((x) => x.status === "done").length);
  const state = JSON.stringify([curJd, r, s.runs]);
  if (state !== drawn) { drawn = state; drawRows(); }
  if (r?.pending || s.runs.some(PENDING)) timer = setTimeout(() => load(id).catch(retry), 5000);
}
// mất kết nối lúc tự đọc lại: báo và thử tiếp, tự hết khi máy chủ trở lại
function retry(e) {
  fail(e);
  const id = cur;
  timer = setTimeout(() => load(id).then(() => { $("werr").hidden = true; }).catch(retry), 10000);
}

function drawProgress(r) {
  const n = curS.runs.length, wait = curS.runs.filter(PENDING).length, scoring = r?.pending || 0;
  $("prog").hidden = !wait && !scoring;
  $("prog-fill").style.transform = `scaleX(${n ? (n - wait) / n : 0})`;
  const secs = curS.runs.filter((x) => x.status === "done" && x.seconds != null).slice(-10).map((x) => x.seconds);  // các CV vừa chạy xong
  const left = secs.length ? Math.ceil((secs.reduce((a, b) => a + b, 0) / secs.length) * wait / 60) : 0;
  $("msg").textContent = wait ? `Đã đọc ${n - wait}/${n} CV${left ? `, còn khoảng ${left} phút` : ""}. Đóng trang này máy vẫn chạy tiếp.`
    : `Đang chấm ${scoring} CV với vị trí này.`;
}

function drawTabs() {
  $("jd-tabs").replaceChildren(...curS.jds.map((j) => {
    const b = el("button", "", jdName(j));
    b.type = "button";
    if (!j.confirmed) b.append(el("small", "", "chờ duyệt"));
    b.setAttribute("aria-pressed", j.id === curJd);
    b.addEventListener("click", () => { location.hash = go(cur, j.id); });
    return b;
  }));
}

// ---------- Danh sách CV ----------
const F = $("filters").elements;
$("filters").addEventListener("input", () => drawRows());
$("filters").addEventListener("submit", (e) => e.preventDefault());

function strip(x) {  // theo thứ tự yêu cầu: mỗi cột là cùng một kỹ năng ở mọi CV
  const s = el("span", "strip");
  s.setAttribute("role", "img");
  s.setAttribute("aria-label", `Đã có ${x.matched.length} trên ${jdSkills.length} yêu cầu`);
  jdSkills.forEach((t) => {
    const c = el("i", x.matched.includes(t) ? "cell met" : "cell");
    c.title = t;
    s.append(c);
  });
  return s;
}

function cand(x, rank) {
  const b = el("button", `cand ${x.decision || ""}`), main = el("span");
  b.type = "button";
  b.dataset.id = x.id;
  main.append(el("span", "who", who(x)), el("span", "what", [x.cv.title, years(x.cv)].filter(Boolean).join(", ")));
  b.append(el("span", "n", rank), main, x.matched ? strip(x) : el("span"), el("span", "mark", MARKS[x.decision] || ""));
  b.addEventListener("click", () => pick(x.id, true));
  return b;
}

// Chọn một CV: ghi vào địa chỉ để mở lại đúng chỗ; replaceState để nút Quay lại không phải lùi qua từng CV
function pick(id, open) {
  curRun = id;
  history.replaceState(null, "", `#${go(cur, curJd, id)}`);
  drawRows();
  if (open && matchMedia("(max-width: 1080px)").matches) { $("card").focus({ preventScroll: true }); $("card").scrollIntoView(); }
}
$("rows").addEventListener("keydown", (e) => {  // mũi tên lên / xuống đi qua danh sách
  const step = { ArrowDown: 1, ArrowUp: -1 }[e.key];
  if (!step || !e.target.dataset.id) return;
  e.preventDefault();
  const all = [...$("rows").querySelectorAll(".cand")], next = all[all.indexOf(e.target) + step];
  if (next) { next.focus(); pick(next.dataset.id); }
});

const sameRank = (a, b) => a.band === b.band && a.p_fit === b.p_fit && a.score === b.score;

function drawRows() {
  const isRanked = !!curJD()?.confirmed;
  const focused = document.activeElement?.closest?.("#rows .cand")?.dataset.id;
  $("filters").hidden = $("rows-note").hidden = !ranking.length;
  const skill = F.skill.value;
  F.skill.replaceChildren(new Option("Tất cả", ""), ...jdSkills.map((t) => new Option(t, t)));
  F.skill.value = jdSkills.includes(skill) ? skill : "";
  const min = parseFloat(F.years.value);
  const shown = ranking.filter((x) => (!F.band.value || String(x.band) === F.band.value)
    && (!F.decision.value || (x.decision || "none") === F.decision.value)
    && (!F.skill.value || x.matched.includes(F.skill.value))
    && (Number.isNaN(min) || (x.cv.years_experience ?? -1) >= min));
  const count = (d) => ranking.filter((x) => x.decision === d).length;
  $("shown").textContent = !ranking.length ? "" : !shown.length ? "Không có CV nào khớp bộ lọc. Bỏ bớt điều kiện để xem lại."
    : [shown.length < ranking.length ? `Đang hiện ${shown.length} trên ${ranking.length} CV.` : "", `Đã chọn ${count("pick")}, xem lại ${count("maybe")}, loại ${count("reject")}.`].filter(Boolean).join(" ");

  const ids = new Set(ranking.map((x) => x.id)), rest = curS.runs.filter((x) => !ids.has(x.id));
  // đợt cũ không có mô tả công việc: chỉ là danh sách hồ sơ đã đọc
  const plain = curS.jds.length ? [] : rest.filter((x) => x.status === "done");
  const out = [];
  for (const band of [2, 1, 0, null]) {
    const g = shown.filter((x) => (x.band ?? null) === band);
    if (!g.length) continue;
    const h = el("h2", "group", BANDS[band] ?? "Chưa chấm được");
    h.append(el("span", "", `${g.length} CV`));
    // CV bằng điểm mang cùng số hạng (1, 1, 3): thứ tự giữa chúng không có nghĩa
    out.push(h, ...g.map((x) => cand(x, ranking.findIndex((y) => sameRank(x, y)) + 1)));
  }
  if (!curS.runs.length && isRanked) out.push(el("p", "hint", "Chưa có CV nào. Nộp CV để máy đọc và xếp thứ tự."));
  $("rows").replaceChildren(...out, ...plain.map((x) => cand(x, "")));

  const bad = rest.filter((x) => x.status === "error"), wait = rest.filter((x) => x.status !== "error" && !plain.includes(x));
  const line = (x, why) => { const li = el("li"); li.append(el("b", "", x.filename || "CV"), ` ${why}`); return li; };
  $("bad-wrap").hidden = !bad.length;
  $("bad").replaceChildren(...bad.map((x) => line(x, [CODE_VN[x.error_code], x.error].filter(Boolean).join(": "))));
  $("wait-wrap").hidden = !wait.length;
  $("wait-title").textContent = `Chưa có trong bảng: ${wait.length} CV`;
  $("wait").replaceChildren(...wait.map((x) => line(x, curJD() && !isRanked && x.status === "done" ? "Chờ duyệt yêu cầu" : STATE[x.status] || x.status)));

  const all = [...shown, ...plain];
  $("desk").classList.toggle("open", all.some((x) => x.id === curRun));
  const sel = all.find((x) => x.id === curRun) || all[0];
  $("rows").querySelectorAll(".cand").forEach((b) => { if (b.dataset.id === sel?.id) b.setAttribute("aria-current", "true"); });
  drawCard(sel);
  if (focused) $("rows").querySelector(`[data-id="${focused}"]`)?.focus({ preventScroll: true });  // vẽ lại không làm mất vị trí bàn phím
}

// ---------- Hồ sơ + bằng chứng + quyết định ----------
function drawCard(x) {
  const card = $("card");
  card.hidden = !x;
  if (!x) { card.dataset.id = ""; return; }
  const top = card.dataset.id === x.id ? card.scrollTop : 0, focused = card.contains(document.activeElement) && document.activeElement.dataset.v;
  card.dataset.id = x.id;
  const cv = x.cv, back = el("button", "toggle back", "Về danh sách");
  back.type = "button";
  back.addEventListener("click", () => { const id = curRun; curRun = null; history.replaceState(null, "", `#${go(cur, curJd)}`); drawRows(); $("rows").querySelector(`[data-id="${id}"]`)?.focus(); });
  const out = [back, el("h2", "", who(x)), el("p", "sub-line", [cv.title, years(cv), cv.education].filter(Boolean).join(", ")), el("p", "sub-line", x.filename || "")];
  if (x.matched) {
    const box = el("div", "decide");
    box.setAttribute("role", "group");
    box.setAttribute("aria-label", "Quyết định của bạn");
    Object.entries(MARKS).forEach(([v, label]) => {
      const b = el("button", "", label);
      b.type = "button";
      b.dataset.v = v;
      b.setAttribute("aria-pressed", x.decision === v);
      b.addEventListener("click", () => decide(x, x.decision === v ? null : v));
      box.append(b);
    });
    out.push(box);
    if (x.better_jd) out.push(el("p", "sub-line", `CV này hợp hơn với vị trí ${x.better_jd}.`));
    if (x.basis === "parsed") out.push(el("p", "sub-line", "Máy chủ không còn nội dung đầy đủ của CV này nên chỉ so với hồ sơ đã đọc và không xếp nhóm. Nộp lại CV vào đợt mới để so đủ."));
    else if (x.band == null) out.push(el("p", "sub-line", "Mô hình chưa chấm được CV này. Máy sẽ thử lại khi bạn mở bảng."));
    const why = new Map(x.evidence), ul = el("ul", "reqs");
    ul.append(...jdSkills.map((t) => {
      const ok = x.matched.includes(t), li = el("li"), d = el("div");
      d.append(el("b", "", t), el("small", "", ok ? why.get(t) || "Có trong CV" : "Chưa thấy trong CV"));
      li.append(el("i", ok ? "cell met" : "cell"), d);
      return li;
    }));
    out.push(el("h3", "", `Đã có ${x.matched.length} trên ${jdSkills.length} yêu cầu`), ul);
  }
  const flags = x.flags || x.inconsistencies || [];
  if (flags.length) {
    const ul = el("ul", "flags");
    ul.append(...flags.map((f) => el("li", "", f.detail)));
    out.push(el("h3", "", "Điểm cần hỏi lại ứng viên"), ul);
  }
  if (cv.skills?.length) {
    const ul = el("ul", "tags");
    ul.append(...cv.skills.map((t) => el("li", "", t)));
    out.push(el("h3", "", "Kỹ năng máy đọc được"), ul);
  }
  const full = el("a", "toggle full", "Mở hồ sơ đầy đủ");
  full.href = `/cv?run=${x.id}`;
  out.push(full);
  card.replaceChildren(...out);
  card.scrollTop = top;
  if (focused) card.querySelector(`[data-v="${focused}"]`)?.focus({ preventScroll: true });
}

async function decide(x, decision) {
  const old = x.decision;
  curRun = x.id;  // giữ nguyên CV đang xem dù bộ lọc hay thứ tự đổi
  x.decision = decision;
  drawRows();
  $("werr").hidden = true;
  try {
    await send(`/api/sessions/${cur}/decisions`, "PUT", { run_id: x.id, jd_id: curJd, decision });
    await load(cur);  // lần tự đọc lại đang chạy dở không vẽ đè quyết định cũ
  } catch (e) { x.decision = old; drawRows(); fail(e); }
}

// ---------- Duyệt yêu cầu ----------
let jdDrawn = "", draft = [];
function drawJd(jd) {
  $("jd-review-btn").hidden = !jd?.confirmed;
  $("desk").hidden = $("chat").hidden = !!jd && !jd.confirmed;  // chưa duyệt thì việc duy nhất là duyệt
  if (!jd) { $("jd-wrap").hidden = true; jdDrawn = ""; return; }
  const state = JSON.stringify([cur, jd]);
  if (state === jdDrawn) return;  // tự đọc lại không xoá phần HR đang sửa
  jdDrawn = state;
  draft = [...jd.skills];
  toggle("jd-review-btn", "jd-wrap", !jd.confirmed);
  $("jd-sum").textContent = jd.confirmed ? "Yêu cầu đang dùng để so CV" : `Duyệt yêu cầu: ${jdName(jd)}`;
  $("jd-ok").textContent = jd.confirmed ? "Lưu yêu cầu" : "Duyệt yêu cầu";
  $("jd-edit").elements.title.value = jd.title;
  $("jd-edit").elements.text.value = jd.text;
  drawDraft();
}

function drawDraft() {
  $("jd-hint").textContent = draft.length ? "Bỏ mục máy trích sai, thêm mục còn thiếu. Mọi CV được so theo danh sách này."
    : "Máy chưa trích được yêu cầu nào. Gõ từng yêu cầu vào ô bên dưới, hoặc cho máy trích lại.";
  $("jd-redo").hidden = !!draft.length;
  $("jd-ok").disabled = !draft.length;
  $("jd-skills").replaceChildren(...draft.map((t) => {
    const li = el("li", "", t), b = el("button");
    b.type = "button";
    b.innerHTML = '<svg viewBox="0 0 12 12" aria-hidden="true"><path d="M2 2l8 8M10 2l-8 8" stroke="currentColor" stroke-width="1.6"/></svg>';
    b.setAttribute("aria-label", `Bỏ ${t}`);
    b.addEventListener("click", () => { draft = draft.filter((x) => x !== t); drawDraft(); $("jd-add").focus(); });
    li.append(b);
    return li;
  }));
}
function addDraft() {
  const t = $("jd-add").value.trim();
  if (t && !draft.some((x) => same(x, t))) draft.push(t);
  $("jd-add").value = "";
  drawDraft();
}
$("jd-add-btn").addEventListener("click", addDraft);
$("jd-add").addEventListener("keydown", (e) => { if (e.key === "Enter") { e.preventDefault(); addDraft(); } });
$("jd-review-btn").addEventListener("click", () => toggle("jd-review-btn", "jd-wrap", $("jd-wrap").hidden));

const patchJd = (btn, label, body) => busy(btn, label, async () => {
  await send(`/api/sessions/${cur}/jds/${curJd}`, "PATCH", body);
  jdDrawn = "";
  await load(cur);
}).then(() => { const jd = curJD(); if (jd) $("jd-ok").textContent = jd.confirmed ? "Lưu yêu cầu" : "Duyệt yêu cầu"; });
$("jd-ok").addEventListener("click", async (e) => {
  addDraft();
  await patchJd(e.target, "Đang lưu…", { skills: draft, confirmed: true });
  if (curJD()?.confirmed && !curS.runs.length) toggle("up-btn", "upload", true);  // bước tiếp theo là nộp CV
});
$("jd-redo").addEventListener("click", (e) => patchJd(e.target, "Đang đọc mô tả…", { text: curJD().text }));
$("jd-edit").addEventListener("submit", (e) => { e.preventDefault(); patchJd($("jd-save"), "Đang đọc mô tả…", Object.fromEntries(new FormData(e.target))); });

$("jd-new-btn").addEventListener("click", () => { toggle("jd-new-btn", "jd-new", $("jd-new").hidden); if (!$("jd-new").hidden) $("jd-new").elements.title.focus(); });
$("jd-new").addEventListener("submit", (e) => {
  e.preventDefault();
  busy($("jd-new-send"), "Đang đọc mô tả…", async () => {
    const jd = await send(`/api/sessions/${cur}/jds`, "POST", Object.fromEntries(new FormData(e.target)));
    e.target.reset();
    toggle("jd-new-btn", "jd-new", false);
    location.hash = go(cur, jd.id);
  });
});

// ---------- Tạo / đổi tên / xoá đợt ----------
function numberJds() { [...$("new-jds").children].forEach((f, i) => { f.querySelector("legend").textContent = `Vị trí ${i + 1}`; }); $("more-jd").hidden = $("new-jds").children.length >= 5; }
$("more-jd").addEventListener("click", () => {
  const f = $("new-jds").firstElementChild.cloneNode(true);
  f.querySelectorAll("input, textarea").forEach((x) => { x.value = ""; });
  $("new-jds").append(f);
  numberJds();
  f.querySelector("input").focus();
});
$("new").addEventListener("submit", (e) => {
  e.preventDefault();
  const name = e.target.elements.name.value, jds = [...$("new-jds").children].map((f) => ({ title: f.querySelector("input").value, text: f.querySelector("textarea").value }))
    .filter((j) => j.title.trim() || j.text.trim());
  if (!name.trim()) { fail(new Error("Đặt tên cho đợt tuyển."), "err"); return e.target.elements.name.focus(); }
  if (!jds.length || jds.some((j) => !j.text.trim())) return fail(new Error("Mỗi vị trí cần có mô tả công việc."), "err");
  busy($("new-btn"), "Đang đọc mô tả…", async () => {
    const { session_id } = await send("/api/sessions", "POST", { name, jds });
    e.target.reset();
    $("new-jds").replaceChildren($("new-jds").firstElementChild);
    numberJds();
    location.hash = session_id;
  }, "err");
});

const renaming = (on) => { $("rename").hidden = !on; $("title").hidden = on; $("edit").hidden = on; };
$("edit").addEventListener("click", () => { renaming(true); const i = $("rename").elements.name; i.value = curS.name; i.focus(); i.select(); });
$("rename").addEventListener("keydown", (e) => { if (e.key === "Escape") { renaming(false); $("edit").focus(); } });
$("rename").addEventListener("submit", async (e) => {
  e.preventDefault();
  try { await send(`/api/sessions/${cur}`, "PATCH", { name: e.target.elements.name.value }); renaming(false); await load(cur); } catch (x) { fail(x); }
});

$("del").addEventListener("click", () => { $("del-ask").returnValue = ""; $("del-ask").showModal(); });
$("del-ask").addEventListener("close", async (e) => {
  if (e.target.returnValue !== "yes") return;
  try {
    clearTimeout(timer); seq++;
    await api(`/api/sessions/${cur}`, { method: "DELETE" });
    location.hash = "";
  } catch (x) { fail(x); }
});

// ---------- Nộp CV ----------
$("up-btn").addEventListener("click", () => toggle("up-btn", "upload", $("upload").hidden));
$("files").addEventListener("change", (e) => {
  const n = e.target.files.length;
  $("files-label").textContent = n ? `Đã chọn ${n} CV` : "Chọn hoặc thả CV vào đây";
  $("send").hidden = !n;
  $("send").textContent = `Nộp ${n} CV`;
});
["dragenter", "dragover"].forEach((ev) => $("upload").addEventListener(ev, (e) => { e.preventDefault(); $("upload").classList.add("dragging"); }));
["dragleave", "drop"].forEach((ev) => $("upload").addEventListener(ev, (e) => { e.preventDefault(); $("upload").classList.remove("dragging"); }));
$("upload").addEventListener("drop", (e) => { $("files").files = e.dataTransfer.files; $("files").dispatchEvent(new Event("change")); });
$("upload").addEventListener("submit", async (e) => {
  e.preventDefault();
  $("note").textContent = "";
  const body = new FormData(e.target), n = $("files").files.length;
  body.append("session_id", cur);
  let ok = false;
  await busy($("send"), "Đang gửi…", async () => {
    const { skipped_duplicates: dup } = await api("/api/batches", { method: "POST", body });
    $("note").textContent = `Đã nhận ${n - dup.length} CV.${dup.length ? ` Bỏ qua ${dup.length} CV đã có trong đợt: ${dup.join(", ")}.` : ""}`;
    toggle("up-btn", "upload", false);
    ok = true;
    await load(cur);
  });
  if (ok) { e.target.reset(); $("files").dispatchEvent(new Event("change")); }
});

// ---------- Hỏi về bảng của vị trí đang mở (cùng kiểu với ô chat của trang ứng viên) ----------
let chatKey = null, chatHist = [], chatBusy = false;
const IDEAS_JD = ["CV nào hợp JD nhất?", "Ai chưa thấy kỹ năng nào của JD?", "So sánh hai CV đầu bảng", "CV nào có điểm cần xem lại?"];
const IDEAS_PLAIN = ["Tóm tắt các CV trong đợt", "CV nào có điểm cần xem lại?"];

function chatSync(key, hasJd, done) {  // key = phiên/JD: đổi JD là bảng khác nên hội thoại mới
  $("chat").hidden = !done;  // cần ít nhất một CV đã xong
  if (chatKey === key) return;  // render lại khi poll: giữ hội thoại đang có
  chatKey = key; chatHist = []; chatBusy = false;
  $("chat-log").replaceChildren();
  $("chat-suggest").replaceChildren(...(hasJd ? IDEAS_JD : IDEAS_PLAIN).map((q) => {
    const li = el("li"), b = el("button", "", q);
    b.type = "button"; b.addEventListener("click", () => askChat(q));
    li.append(b); return li;
  }));
}

function turn(cls, who, text) {
  const li = el("li", `turn ${cls}`);
  li.append(el("span", "turn-who", who), el("p", "turn-text", text));
  $("chat-log").append(li);
  return li;
}

async function streamChat(url, body, onText) {
  const r = await fetch(url, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  if (!r.ok) throw new Error((await r.json().catch(() => ({}))).detail || `Lỗi ${r.status}`);
  const reader = r.body.getReader(), dec = new TextDecoder();
  let buf = "", final = null;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) return final;
    buf += dec.decode(value, { stream: true });
    const parts = buf.split("\n\n");
    buf = parts.pop();
    for (const p of parts) {
      const ev = JSON.parse(p.replace(/^data: /, ""));
      if (ev.final) final = ev.final; else onText(ev.text);
    }
  }
}

async function askChat(q) {
  q = q.trim();
  if (!q || chatBusy || !chatKey) return;
  chatBusy = true; $("chat-send").disabled = true; $("chat-q").value = "";
  turn("user", "Bạn", q);
  const bot = turn("bot wait", "Trợ lý", "Đang đọc dữ kiện…"), text = bot.querySelector(".turn-text");
  let res = null, err = "";
  try {
    res = await streamChat(`/api/sessions/${cur}/chat/stream`, { question: q, jd_id: curJd || "", history: chatHist.slice(-12) }, (t) => { bot.classList.remove("wait"); text.textContent = `Đang viết… (${t.split(/\s+/).length} chữ)`;  /* câu chỉ hiện sau khi đã qua bộ lọc */ });
  } catch (e) { err = e.message; }
  bot.classList.remove("wait");
  if (res && res.text) {
    text.textContent = res.text;
    const llm = res.source === "llm", facts = res.source === "facts";
    if (llm || facts) chatHist.push({ role: "user", text: q }, { role: "assistant", text: res.text });
    bot.append(el("p", "turn-meta", llm ? `Mô hình ngôn ngữ viết từ dữ kiện của bảng này (${res.seconds} giây).`
      : facts ? "Lấy thẳng từ thứ hạng và dữ kiện của bảng này, không qua mô hình ngôn ngữ."
      : "Câu mẫu: mô hình chưa trả lời được câu này từ dữ kiện."));
    $("chat-status").textContent = res.text;
  } else {
    bot.classList.add("err");
    text.textContent = err || "Chưa trả lời được lúc này (mô hình ngôn ngữ chưa phản hồi). Câu hỏi đã được giữ lại, bấm Hỏi để thử lại.";
    $("chat-q").value = q;
  }
  bot.scrollIntoView({ block: "nearest" });
  chatBusy = false; $("chat-send").disabled = false; $("chat-q").focus();
}

$("chat-form").addEventListener("submit", (e) => { e.preventDefault(); askChat($("chat-q").value); });

$("skip").addEventListener("click", (e) => { e.preventDefault(); $("main").focus(); });  // địa chỉ # dùng để điều hướng
window.addEventListener("hashchange", () => { renaming(false); safeRoute(); });
safeRoute();
