const $ = (id) => document.getElementById(id);
let cur = null;

async function api(url, opt) {
  const r = await fetch(url, opt);
  const j = await r.json().catch(() => ({}));
  const d = j.detail;  // chuỗi, hoặc {code, message} khi file bị từ chối lúc tải lên
  if (!r.ok) throw new Error(d && d.code ? `${CODE_VN[d.code] || d.code}: ${d.message}` : typeof d === "string" ? d : `Lỗi ${r.status}`);
  return j;
}
const CODE_VN = { bad_signature: "Sai định dạng file", unreadable: "File hỏng", no_text: "Không đọc được chữ", not_cv: "Không phải CV" };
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

function strip(matched, aliasMatched, notSeen, similar = []) {
  // theo thứ tự kỹ năng của JD: mỗi cột là cùng một kỹ năng ở mọi CV (CV chưa xong: không có ô nào)
  const exact = new Set(matched), aliases = new Set(aliasMatched), near = new Map(similar);
  const order = jdSkills.filter((t) => exact.has(t) || aliases.has(t) || notSeen.includes(t) || near.has(t));
  const s = el("span", "strip");
  s.setAttribute("role", "img");
  s.setAttribute("aria-label", `Khớp trực tiếp ${order.filter((t) => exact.has(t)).length}, qua cụm tương đương ${order.filter((t) => aliases.has(t)).length}`
    + ` trên ${order.length} yêu cầu` + (near.size ? `, ${near.size} gần giống` : ""));
  order.forEach((t) => {
    const c = el("i", exact.has(t) ? "cell met" : aliases.has(t) ? "cell alias" : near.has(t) ? "cell near" : "cell");
    c.title = exact.has(t) ? `Khớp trực tiếp: ${t}` : aliases.has(t) ? `Khớp qua cụm tương đương: ${t}`
      : near.has(t) ? `Gần giống: ${t} (CV ghi "${near.get(t)}")` : `Chưa thấy trong CV: ${t}`;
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
  const org = el("p", "job-org", [cv.title, x.filename].filter(Boolean).join(" · "));
  if (x.status && x.status !== "done") {  // trạng thái thành chip; file bị từ chối hiện mã lỗi riêng ("Không phải CV"...)
    const err = x.status === "error";
    org.append(" ", el("span", err ? "chip err" : "chip", (err && CODE_VN[x.error_code]) || STATE[x.status] || x.status), x.error ? ` ${x.error}` : "");
  }
  if (ranked && x.basis === "parsed") {  // JD đổi sau khi server khởi động lại: không còn toàn văn để so, điểm thường thấp hơn
    const c = el("span", "chip", "chỉ so hồ sơ đã đọc");
    c.title = "JD của phiên đổi sau khi CV này chạy và máy chủ không còn giữ toàn văn CV, nên chỉ so với kỹ năng, chức danh, học vấn máy đã đọc. Nộp lại CV để so với toàn văn.";
    org.append(" ", c);
  }
  main.append(el("p", "job-title", cv.name || x.filename || "CV"), org);
  const similar = x.similar || [];
  const aliasMatched = x.alias_matched || [];
  if (ranked && aliasMatched.length) {
    const details = new Map(x.alias_evidence || []);
    main.append(el("p", "job-org", `Khớp qua cụm tương đương, cần xem lại: ${aliasMatched.map((t) => details.get(t) || t).join("; ")}`));
  }
  if (ranked && similar.length) {  // máy chỉ thấy cụm gần nghĩa, không thấy đúng kỹ năng: nêu cả cụm của CV để người duyệt tự quyết
    main.append(el("p", "job-org", `Gần giống, cần xem lại: ${similar.map(([t, like]) => `${t} (CV ghi "${like}")`).join("; ")}`));
  }
  if (ranked && (x.hard_notes || []).length) main.append(el("p", "job-org", `Yêu cầu cứng: ${x.hard_notes.join("; ")}`));
  if (ranked && x.not_seen.length) main.append(el("p", "job-org", `Chưa thấy trong CV: ${x.not_seen.join(", ")}`));  // tên kỹ năng không chỉ nằm trong tooltip
  const open = el("a", "toggle", "Xem");
  open.href = `/?run=${x.id}`;
  const total = ranked ? x.matched.length + aliasMatched.length + similar.length + x.not_seen.length : 0;
  const covered = x.matched.length + aliasMatched.length;
  const act = x.status === "done" ? open : el("span");
  if (!ranked) { r.append(el("span", "rank", i + 1), main, act); return r; }  // chưa xếp hạng: không có dải ô / điểm để hiện
  r.append(el("span", "rank", i >= 0 ? i + 1 : ""), main, strip(x.matched, aliasMatched, x.not_seen, similar),
    el("span", "fit-text" + (total ? "" : " none"), total ? `${covered}/${total}` : "–"), act);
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
  curS = s;
  if (initFor !== id) { initFor = id; ranked = !!s.jd_text; rankedDone = -1; $("up-wrap").open = !s.runs.length; $("werr").hidden = true; }
  const done = s.runs.filter((x) => x.status === "done").length, pending = s.runs.filter(PENDING).length;
  $("empty").hidden = true;
  $("detail").hidden = false;
  $("results-title").textContent = s.name + (s.jd_title ? ` — ${s.jd_title}` : "");
  $("rank").hidden = !s.jd_text;
  chatSync(id, !!s.jd_text, done);
  if (ranked && done !== rankedDone) {  // xếp hạng tốn thời gian (so nghĩa bằng bge-m3): chỉ tính lại khi có CV mới xong
    try {
      const r = await api(`/api/sessions/${id}/ranking`);
      if (my !== seq) return;
      rankedDone = done;
      jdSkills = r.jd.skills.map((item) => typeof item === "string" ? item : item.skill);
      lastRanking = r.ranking;
      base = r.ranking.length ? `Xếp theo số trong ${jdSkills.length} kỹ năng của JD mà CV đã có; đồng điểm thì theo độ gần từ vựng với JD.` : "Chưa có CV nào chạy xong.";
    } catch (x) { ranked = false; fail(x); }  // JD không trích được kỹ năng...: lùi về danh sách
  }
  if (ranked) {  // CV đã xong xếp theo điểm, CV chưa xong (đang chạy, lỗi...) nằm dưới, không có dải ô
    setHead(true);
    // CV hòa điểm mang cùng số hạng (1, 1, 3): thứ tự giữa chúng không có nghĩa
    $("rows").replaceChildren(...lastRanking.map((x) => row(x.rank - 1, x, true)),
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

// Biểu mẫu tạo phiên dùng lại để sửa phiên đang mở (editing = id phiên đang sửa)
let curS = null, editing = null;
function formMode(id) {
  editing = id;
  $("new-sum").textContent = id ? "Sửa phiên" : "Tạo phiên mới";
  $("new-btn").textContent = id ? "Lưu" : "Tạo phiên";
}

$("new").addEventListener("submit", async (e) => {
  e.preventDefault();
  $("err").hidden = true;
  try {
    const was = editing;
    const { session_id } = await api(was ? `/api/sessions/${was}` : "/api/sessions", { method: was ? "PATCH" : "POST",
      headers: { "Content-Type": "application/json" }, body: JSON.stringify(Object.fromEntries(new FormData(e.target))) });
    $("new-wrap").open = false;  // sự kiện toggle dọn biểu mẫu
    if (was) { initFor = null; await open(session_id); } else location.hash = session_id;  // đổi JD: xếp hạng lại từ đầu
  } catch (x) { fail(x, "err"); }
});

$("new-wrap").addEventListener("toggle", (e) => { if (!e.target.open) { $("new").reset(); formMode(null); } });

$("edit").addEventListener("click", () => {
  formMode(cur);
  for (const k of ["name", "jd_title", "jd_text"]) $("new").elements[k].value = curS[k];
  $("new-wrap").open = true;
  $("new").elements.name.focus();
});

$("del").addEventListener("click", async () => {
  if (!confirm(`Xoá phiên "${curS.name}"? Các CV đã chạy vẫn xem lại được bằng liên kết riêng của từng CV.`)) return;
  try {
    clearTimeout(timer);
    seq++;  // bỏ lượt làm mới đang chờ của phiên vừa xoá
    await api(`/api/sessions/${cur}`, { method: "DELETE" });
    cur = null;
    history.replaceState(null, "", location.pathname);
    $("detail").hidden = true;
    $("empty").hidden = false;
    $("results-title").textContent = "Chọn hoặc tạo một phiên";
    await loadList();
  } catch (x) { fail(x); }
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
  $("rank").disabled = true;  // xếp hạng có thể mất vài giây: không cho bấm chồng
  open(cur).catch(fail).finally(() => { $("rank").disabled = false; });
});

// ---------- Hỏi về phiên (chat cấp phiên; cùng kiểu với ô chat của trang chính) ----------
let chatSid = null, chatHist = [], chatBusy = false;
const IDEAS_JD = ["CV nào hợp JD nhất?", "Ai chưa thấy kỹ năng nào của JD?", "So sánh hai CV đầu bảng", "CV nào có điểm cần xem lại?"];
const IDEAS_PLAIN = ["Tóm tắt các CV trong phiên", "CV nào có điểm cần xem lại?"];

function chatSync(id, hasJd, done) {
  $("chat").hidden = !done;  // cần ít nhất một CV đã xong
  if (chatSid === id) return;  // render lại khi poll: giữ hội thoại đang có
  chatSid = id; chatHist = []; chatBusy = false;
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
  if (!q || chatBusy || !chatSid) return;
  chatBusy = true; $("chat-send").disabled = true; $("chat-q").value = "";
  turn("user", "Bạn", q);
  const bot = turn("bot wait", "Trợ lý", "Đang đọc dữ kiện…"), text = bot.querySelector(".turn-text");
  let res = null, err = "";
  try {
    res = await streamChat(`/api/sessions/${chatSid}/chat/stream`, { question: q, history: chatHist.slice(-12) }, (t) => { bot.classList.remove("wait"); text.textContent = `Đang viết… (${t.split(/\s+/).length} chữ)`;  /* câu chỉ hiện sau khi đã qua bộ lọc */ });
  } catch (e) { err = e.message; }
  bot.classList.remove("wait");
  if (res && res.text) {
    text.textContent = res.text;
    const llm = res.source === "llm", facts = res.source === "facts";
    if (llm || facts) chatHist.push({ role: "user", text: q }, { role: "assistant", text: res.text });
    bot.append(el("p", "turn-meta", llm ? `Mô hình ngôn ngữ viết từ dữ kiện của phiên này (${res.seconds} giây).`
      : facts ? "Lấy thẳng từ thứ hạng và dữ kiện của phiên này, không qua mô hình ngôn ngữ."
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

const route = () => { const id = location.hash.slice(1); if (id) open(id).catch(fail); };
window.addEventListener("hashchange", route);
loadList().then(route).catch(fail);
