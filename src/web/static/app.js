// Web app CV -> Job: tải CV, theo dõi 5 bước thật của agent, hiển thị top-5 với dải yêu cầu.
const $ = (id) => document.getElementById(id);
const form = $("upload"), fileInput = $("file"), submit = $("submit");
let pollTimer = null;

const YEARS_SOURCE = {
  statement: "theo câu trong CV",
  date_ranges: "cộng từ các mốc thời gian làm việc",
  llm: "ước lượng từ CV",
  user: "theo bạn nhập",
};
const vn = (x) => String(x).replace(".", ",");
// Mã lỗi file bị từ chối (parsers/cv_validate.py) -> nhãn ngắn; thông báo đầy đủ do server gửi kèm
const CODE_VN = { bad_signature: "Sai định dạng file", unreadable: "File hỏng", no_text: "Không đọc được chữ", not_cv: "Không phải CV" };
// detail của FastAPI: chuỗi, hoặc {code, message} khi file bị từ chối lúc tải lên
const detailMsg = (d) => (d && d.code ? `${CODE_VN[d.code] || d.code}: ${d.message}` : typeof d === "string" ? d : "");
const CV_SOURCE = { text_layer: "đọc chữ trong file", ocr: "nhận dạng chữ trong ảnh (OCR)", text: "văn bản" };

function setFile(files) {
  if (!files || !files.length) return;
  const dt = new DataTransfer();
  [...files].forEach((f) => dt.items.add(f));
  fileInput.files = dt.files;
  $("file-name").textContent = files.length === 1 ? files[0].name
    : `${files.length} CV, xử lý theo lô: ${[...files].map((f) => f.name).join(", ")}`;
  $("file-name").hidden = false;
  $("form-error").hidden = true;
  submit.disabled = false;
}

fileInput.addEventListener("change", () => setFile(fileInput.files));
// Dán văn bản CV: gửi như một file .txt, đi cùng đường với file tải lên (kiểm tra CV, guard, đọc hồ sơ)
$("use-text").addEventListener("click", () => {
  const text = $("cv-text").value.trim();
  if (text) return setFile([new File([text], "cv-dan-truc-tiep.txt", { type: "text/plain" })]);
  $("form-error").textContent = "Chưa có nội dung CV để dùng.";
  $("form-error").hidden = false;
});
["dragenter", "dragover"].forEach((ev) => form.addEventListener(ev, (e) => { e.preventDefault(); form.classList.add("dragging"); }));
["dragleave", "drop"].forEach((ev) => form.addEventListener(ev, (e) => { e.preventDefault(); form.classList.remove("dragging"); }));
form.addEventListener("drop", (e) => setFile(e.dataTransfer.files));

const EMP_VN = { "full-time": "toàn thời gian", "part-time": "bán thời gian", contract: "hợp đồng", temporary: "tạm thời",
  internship: "thực tập", "per-diem": "theo ngày" };
const MODE_VN = { remote: "làm từ xa", hybrid: "làm kết hợp", onsite: "tại văn phòng" };
const EDU_VN = { "high school": "trung học", associate: "cao đẳng", bachelor: "đại học", master: "thạc sĩ", phd: "tiến sĩ" };

form.addEventListener("submit", async (e) => {
  e.preventDefault();
  const file = fileInput.files[0];
  if (!file) return;
  if (fileInput.files.length > 1) return submitBatch();
  submit.disabled = true;
  submit.textContent = "Đang gửi CV…";
  const body = new FormData();
  body.append("file", file);
  for (const name of ["market", "lang", "level", "max_age_days", "employment_type", "work_mode", "education"]) body.append(name, form.elements[name].value);
  if (form.elements.has_salary.checked) body.append("has_salary", "true");
  try {
    const res = await fetch("/api/runs", { method: "POST", body });
    const data = await res.json();
    if (!res.ok) throw new Error(detailMsg(data.detail) || "Không gửi được CV.");
    history.replaceState(null, "", `?run=${data.run_id}`);
    follow(data.run_id);
  } catch (err) {
    $("form-error").textContent = err.message;
    $("form-error").hidden = false;
    submit.disabled = false;
    submit.textContent = "Tìm việc phù hợp";
  }
});

let shownJobs = null;  // id lượt đã hiện danh sách việc (từ partial) -> lúc xong không vẽ lại, giữ bằng chứng đang mở
function follow(runId) {
  clearInterval(pollTimer);
  shownJobs = null;
  $("results-title").textContent = "Đang xử lý CV";
  $("waiting").hidden = false;
  $("batch").hidden = true;
  $("empty").hidden = true;
  $("jobs").hidden = true;
  $("tabs").hidden = true;
  setCareer("none");
  showTab("jobs");
  resetChat();
  $("agent-notes").hidden = true;
  $("review").hidden = true;
  $("cv").hidden = true;
  $("run-error").hidden = true;
  $("run-meta").hidden = true;
  $("progress").hidden = false;
  submit.textContent = "Đang xử lý…";
  const poll = async () => {
    const res = await fetch(`/api/runs/${runId}`);
    if (!res.ok) { showError("Không tìm thấy lượt xử lý này. Hãy tải CV lại."); return; }
    const run = await res.json();
    renderProgress(run);
    if (run.status === "running" && run.partial && shownJobs !== run.id) renderResult({ ...run, result: run.partial }, true);
    if (run.status === "review") { clearInterval(pollTimer); renderReview(run); }
    if (run.status === "done") { clearInterval(pollTimer); renderResult(run); }
    if (run.status === "error") {
      clearInterval(pollTimer);
      // file bị từ chối (parsers/cv_validate.py): lỗi của file, không phải của Postgres / Ollama
      showError(run.error_code ? `${CODE_VN[run.error_code] || run.error_code}: ${run.error}`
        : `Xử lý dừng giữa chừng: ${run.error}. Kiểm tra Postgres và Ollama đang chạy rồi thử lại.`);
    }
  };
  poll();
  pollTimer = setInterval(poll, 2000);
}

function renderProgress(run) {
  const list = $("progress");
  // Thanh theo tỉ lệ số giây máy chạy; bước người dùng sửa hồ sơ không tính vào thang đo
  const machine = (s) => s.node !== "review_profile" && s.seconds >= 0.05;
  const longest = Math.max(...run.steps.filter(machine).map((s) => s.seconds), 0.1);
  const total = run.steps.filter(machine).reduce((a, s) => a + s.seconds, 0);
  $("progress-total").hidden = run.status !== "done";
  $("progress-total").textContent = `Máy chạy tổng ${vn(total.toFixed(1))} giây`;
  list.replaceChildren(...run.steps.map((s) => {
    const li = document.createElement("li");
    // Lượt đã xong mà bước vẫn "running" nghĩa là graph bỏ qua bước đó (VD không có job để xếp hạng)
    const status = run.status === "done" && s.status === "running" ? "pending" : s.status;
    li.className = status;
    const label = document.createElement("span");
    label.textContent = s.label;
    const t = document.createElement("span");
    t.className = "t";
    t.textContent = s.seconds >= 0.05 ? `${vn(s.seconds)} giây`
      : s.seconds != null ? (s.node === "review_profile" ? "" : "dưới 0,1 giây")
      : (status === "running" ? "đang chạy" : status === "waiting" ? "đang chờ bạn" : "");
    li.append(label, t);
    if (machine(s)) {
      const bar = Object.assign(document.createElement("span"), { className: "bar" });
      bar.style.setProperty("--w", `${(100 * s.seconds / longest).toFixed(1)}%`);
      li.append(bar);
    }
    return li;
  }));
  if (run.status === "running" || run.status === "queued" || run.status === "review") {
    let note = list.nextElementSibling;
    if (!note || !note.classList.contains("progress-note")) {
      note = document.createElement("p");
      note.className = "progress-note";
      list.after(note);
    }
    note.textContent = run.status === "review"
      ? "Đã đọc xong CV. Kiểm tra hồ sơ rồi bấm “Tìm việc với hồ sơ này”."
      : "Lần đầu mất vài phút để nạp mô hình. Có thể quay lại sau, kết quả giữ theo đường dẫn trên thanh địa chỉ.";
  }
}

// ---------- Kiểm tra hồ sơ trước khi tìm việc (human-in-the-loop) ----------
let reviewRun = null, skills = [], parsedSkills = [];

const key = (s) => s.normalize("NFD").replace(/[̀-ͯ]/g, "").replace(/đ/gi, "d").toLowerCase().trim();
const skillCheck = new Map();   // key -> {known, canonical?, suggestion?} từ /api/suggest/check
const getJSON = async (url) => { const r = await fetch(url); if (!r.ok) throw new Error(r.status); return r.json(); };

// Ô gợi ý (combobox ARIA): gõ -> /api/suggest, ↑↓ chọn, Enter lấy, Esc đóng. Không phân biệt dấu / hoa-thường,
// gõ sai vẫn ra gợi ý gần đúng; con số = số tin tuyển dụng dùng đúng cách gọi đó.
function combobox(input, list, kind, { exclude = () => [], onPick }) {
  let items = [], active = -1, seq = 0, timer = null;
  const close = () => {
    list.hidden = true;
    input.setAttribute("aria-expanded", "false");
    input.removeAttribute("aria-activedescendant");
    active = -1;
  };
  const highlight = (i) => {
    active = i;
    [...list.children].forEach((li, j) => li.setAttribute("aria-selected", String(j === i)));
    if (i >= 0) {
      input.setAttribute("aria-activedescendant", list.children[i].id);
      list.children[i].scrollIntoView({ block: "nearest" });
    } else input.removeAttribute("aria-activedescendant");
  };
  const pick = (i) => { const it = items[i]; close(); if (it) onPick(it.text, it); };
  const render = () => {
    if (!items.length || document.activeElement !== input) return close();
    list.replaceChildren(...items.map((it, i) => {
      const li = document.createElement("li");
      li.id = `${list.id}-${i}`;
      li.setAttribute("role", "option");
      const t = Object.assign(document.createElement("span"), { className: "ac-text", textContent: it.text });
      const meta = Object.assign(document.createElement("span"), { className: "ac-meta",
        textContent: (it.match === "fuzzy" ? "gần đúng · " : "") + `${it.count.toLocaleString("vi-VN")} tin` });
      li.append(t, meta);
      li.addEventListener("mousedown", (e) => e.preventDefault());  // giữ focus ở ô nhập
      li.addEventListener("click", () => pick(i));
      return li;
    }));
    list.hidden = false;
    input.setAttribute("aria-expanded", "true");
    highlight(-1);
  };
  const load = async () => {
    const q = input.value.trim(), my = ++seq;
    if (!q) { items = []; return close(); }
    try {
      const ex = exclude().join("|");
      const data = await getJSON(`/api/suggest?kind=${kind}&limit=8&q=${encodeURIComponent(q)}`
        + (ex ? `&exclude=${encodeURIComponent(ex)}` : ""));
      if (my !== seq) return;      // đã có lần gõ mới hơn
      items = data.items;
      render();
    } catch { close(); }
  };
  input.addEventListener("input", () => { clearTimeout(timer); timer = setTimeout(load, 140); });
  input.addEventListener("focus", () => { if (input.value.trim()) load(); });
  input.addEventListener("blur", () => setTimeout(close, 100));
  input.addEventListener("keydown", (e) => {
    const open = !list.hidden && items.length;
    if (e.key === "ArrowDown" || e.key === "ArrowUp") {
      e.preventDefault();
      if (!open) { load(); return; }
      const n = items.length + 1;   // thêm vị trí -1 = quay về chữ đang gõ
      highlight(((active + 1 + (e.key === "ArrowDown" ? 1 : -1) + n) % n) - 1);
    } else if (e.key === "Enter" && open && active >= 0) {
      e.preventDefault();
      e.stopImmediatePropagation();
      pick(active);
    } else if (e.key === "Escape" && open) {
      e.preventDefault();
      close();
    }
  });
}

async function checkSkills() {
  const todo = skills.filter((s) => !skillCheck.has(key(s)));
  if (!todo.length) return;
  try {
    const data = await getJSON(`/api/suggest/check?items=${encodeURIComponent(todo.join("|"))}`);
    data.items.forEach((r) => skillCheck.set(key(r.text), r));
    renderSkillChips();
  } catch { /* gợi ý là phụ, lỗi thì bỏ qua */ }
}

function renderSkillChips() {
  const unknown = [];
  $("r-skills").replaceChildren(...skills.map((s, i) => {
    const li = document.createElement("li"), info = skillCheck.get(key(s));
    if (!parsedSkills.includes(s.toLowerCase())) li.classList.add("added");
    li.append(s);
    if (info && !info.known) {
      li.classList.add("unknown");
      li.title = "Chưa thấy trong tin tuyển dụng nào — kiểm tra chính tả";
      unknown.push(s);
      if (info.suggestion) {
        const fix = Object.assign(document.createElement("button"),
          { type: "button", className: "fix", textContent: `→ ${info.suggestion}` });
        fix.setAttribute("aria-label", `Sửa ${s} thành ${info.suggestion}`);
        fix.addEventListener("click", () => {
          if (skills.some((x, j) => j !== i && key(x) === key(info.suggestion))) skills.splice(i, 1);
          else skills[i] = info.suggestion;
          skillCheck.set(key(info.suggestion), { known: true });
          renderSkillChips();
          loadRelated();
        });
        li.append(fix);
      }
    }
    const x = Object.assign(document.createElement("button"), { type: "button", className: "rm",
      innerHTML: '<svg viewBox="0 0 12 12" fill="none" stroke="currentColor" stroke-width="1.5" aria-hidden="true"><path d="M2 2l8 8M10 2l-8 8"/></svg>' });
    x.setAttribute("aria-label", `Xoá kỹ năng ${s}`);
    x.addEventListener("click", () => { skills.splice(i, 1); renderSkillChips(); loadRelated(); $("r-new-skill").focus(); });
    li.append(x);
    return li;
  }));
  const note = $("r-skills-note");
  note.hidden = !unknown.length;
  note.textContent = unknown.length
    ? `${unknown.length} kỹ năng (viền đứt) chưa thấy trong tin tuyển dụng nào nên khó khớp việc. `
      + "Sửa chính tả, bấm gợi ý “→”, hoặc giữ nguyên nếu đúng."
    : "";
}

function addSkill(text, known = false) {
  const input = $("r-new-skill"), s = (text ?? input.value).trim();
  if (s && !skills.some((x) => key(x) === key(s))) {
    skills.push(s);
    if (known) skillCheck.set(key(s), { known: true });
    renderSkillChips();
    checkSkills();
    loadRelated();
  }
  input.value = "";
  input.focus();
}
combobox($("r-new-skill"), $("r-skill-list"), "skill", { exclude: () => skills, onPick: (t) => addSkill(t, true) });
$("r-add").addEventListener("click", () => addSkill());
$("r-new-skill").addEventListener("keydown", (e) => { if (e.key === "Enter") { e.preventDefault(); addSkill(); } });
combobox($("r-title"), $("r-title-list"), "title", { onPick: (t) => { $("r-title").value = t; loadRelated(); } });
$("r-title").addEventListener("keydown", (e) => { if (e.key === "Enter") e.preventDefault(); });  // Enter không gửi form khi đang gõ
let relatedTimer = null;
$("r-title").addEventListener("input", () => { clearTimeout(relatedTimer); relatedTimer = setTimeout(loadRelated, 700); });

// Kỹ năng hay đi kèm chức danh (đếm trên tin tuyển dụng thật) -> bấm để thêm: hồ sơ đủ hơn, khớp yêu cầu job hơn
let relatedSeq = 0;
async function loadRelated() {
  const title = $("r-title").value.trim(), my = ++relatedSeq, box = $("r-related");
  if (title.length < 3) { box.hidden = true; return; }
  try {
    const data = await getJSON(`/api/suggest/related-skills?limit=10&title=${encodeURIComponent(title)}`
      + `&exclude=${encodeURIComponent(skills.join("|"))}`);
    if (my !== relatedSeq) return;
    if (!data.items.length) { box.hidden = true; return; }
    $("r-related-h").textContent = `Hay gặp trong tin “${title}” (${data.items[0].of} tin) — bấm để thêm nếu bạn có:`;
    $("r-related-list").replaceChildren(...data.items.map((it) => {
      const li = document.createElement("li");
      const b = Object.assign(document.createElement("button"), { type: "button", textContent: `+ ${it.text}` });
      b.title = `${it.count}/${it.of} tin yêu cầu`;
      b.setAttribute("aria-label", `Thêm kỹ năng ${it.text}`);
      b.addEventListener("click", () => addSkill(it.text, true));
      li.append(b);
      return li;
    }));
    box.hidden = false;
  } catch { box.hidden = true; }
}

// Mâu thuẫn trong CV (parsers/cv_consistency.py): chỉ gắn cờ để người duyệt xem, không kết luận gian lận
const RULE_VN = {
  future_date: "Ngày làm việc ở tương lai",
  reversed_range: "Ngày kết thúc trước ngày bắt đầu",
  overlap: "Hai công việc chồng thời gian",
  years_mismatch: "Số năm khai khác tổng thời gian làm việc",
  skill_years_exceeds: "Số năm dùng kỹ năng dài hơn cả sự nghiệp",
};
const SEV_VN = { high: "nên xem trước", medium: "nên xem", low: "tham khảo" };
function renderFlags(ul, list) {
  ul.hidden = !list.length;
  ul.replaceChildren(...list.map((f) => {
    const li = document.createElement("li");
    const b = document.createElement("strong");
    b.textContent = `${RULE_VN[f.rule] || f.rule} (${SEV_VN[f.severity] || f.severity})`;
    li.append(b, ` ${f.detail}`);
    return li;
  }));
  if (list.length) {
    const note = document.createElement("li");
    note.className = "flags-note";
    note.textContent = "Máy chỉ đánh dấu chỗ cần xem lại, không kết luận CV sai hay gian lận. Có thể là việc làm song song hoặc CV ghi tóm tắt.";
    ul.append(note);
  }
}

function renderReview(run) {
  if (reviewRun === run.id) return;
  reviewRun = run.id;
  $("results-title").textContent = "Kiểm tra hồ sơ đọc được";
  $("waiting").hidden = true;
  submit.disabled = !fileInput.files[0];
  submit.textContent = "Tìm việc phù hợp";
  const p = run.profile, cv = p.cv;
  $("review").hidden = false;
  $("cv").hidden = true;
  $("review-src").textContent = `Cách đọc: ${CV_SOURCE[p.cv_meta.source] || "không rõ"}${cv.name ? `, CV của ${cv.name}` : ""}.`
    + (p.integrity.level && p.integrity.level !== "clean" ? " CV có dấu hiệu bất thường, kết quả cần người duyệt." : "");
  renderFlags($("r-flags"), p.integrity.inconsistencies || []);
  $("r-title").value = cv.title || "";
  $("r-years").value = cv.years_experience ?? "";
  $("r-years-src").textContent = cv.years_experience != null ? `Máy tính ${YEARS_SOURCE[p.cv_meta.years_source] || "ước lượng"}.` : "Máy chưa xác định được, hãy điền.";
  $("r-edu").value = cv.education || "";
  skills = [...(cv.skills || [])];
  parsedSkills = skills.map((s) => s.toLowerCase());
  renderSkillChips();
  checkSkills();
  loadRelated();
  // CV high/critical: dừng ở đây, chỉ chạy tiếp khi người dùng tick xác nhận đã đọc cảnh báo
  const risky = p.integrity.level === "high" || p.integrity.level === "critical";
  $("r-guard").hidden = !risky;
  $("r-guard-ack").checked = false;
  $("r-guard-text").textContent = `CV bị đánh giá ${p.integrity.level}: ${(p.integrity.findings || []).join(", ") || "có dấu hiệu chèn lệnh / chữ ẩn"}. Tôi đã xem và đồng ý chạy tiếp.`;
  $("r-submit").disabled = risky;
  $("r-submit").textContent = "Tìm việc với hồ sơ này";
  $("review-error").hidden = true;
  $("r-title").focus();
}

$("r-guard-ack").addEventListener("change", (e) => { $("r-submit").disabled = !e.target.checked; });

$("review").addEventListener("submit", async (e) => {
  e.preventDefault();
  if ($("r-new-skill").value.trim()) addSkill();  // chữ đang gõ dở cũng tính
  const years = $("r-years").value.trim();
  const body = { title: $("r-title").value.trim(), education: $("r-edu").value.trim(), skills,
                 allow_training: $("r-consent").checked,
                 years_experience: years === "" ? null : Number(years.replace(",", ".")) };
  if (years !== "" && !(body.years_experience >= 0 && body.years_experience <= 60)) {
    $("review-error").textContent = "Số năm kinh nghiệm cần là số từ 0 đến 60.";
    $("review-error").hidden = false;
    $("r-years").focus();
    return;
  }
  $("r-submit").disabled = true;
  $("r-submit").textContent = "Đang tìm việc…";
  try {
    const res = await fetch(`/api/runs/${reviewRun}/confirm`, {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Không gửi được hồ sơ.");
    $("review").hidden = true;
    const id = reviewRun;
    reviewRun = null;
    follow(id);
  } catch (err) {
    $("review-error").textContent = err.message;
    $("review-error").hidden = false;
    $("r-submit").disabled = false;
    $("r-submit").textContent = "Tìm việc với hồ sơ này";
  }
});

const FIELD_VN = { title: "chức danh", years_experience: "số năm kinh nghiệm", education: "học vấn", skills: "kỹ năng" };

function showError(msg) {
  $("results-title").textContent = "Chưa xử lý xong";
  $("waiting").hidden = true;
  document.querySelector(".progress-note")?.remove();
  $("run-error").textContent = msg;
  $("run-error").hidden = false;
  submit.disabled = !fileInput.files[0];
  submit.textContent = "Tìm việc phù hợp";
}

function renderResult(run, partial = false) {
  const r = run.result;
  $("waiting").hidden = true;
  const profileOnly = !r.jobs.length && !!run.session_fit;  // CV của phiên có JD: chỉ đọc hồ sơ, không tìm việc
  $("results-title").textContent = r.jobs.length ? `${r.jobs.length} việc hợp nhất với CV này` : profileOnly ? "Hồ sơ ứng viên" : "Không tìm thấy việc nào";
  if (!partial) {
    document.querySelector(".progress-note")?.remove();
    submit.disabled = !fileInput.files[0];
    submit.textContent = "Tìm việc phù hợp";
  }
  if (shownJobs !== run.id) {
    shownJobs = run.id;

    // Hồ sơ
    $("cv").hidden = false;
    $("cv").open = profileOnly;
    $("cv-name").textContent = r.cv.name || "Chưa đọc được tên";
    $("cv-title").textContent = r.cv.title && key(r.cv.title) !== key(r.cv.name || "") ? r.cv.title : "";
    $("cv-years").textContent = r.cv.years_experience != null
      ? `${r.cv.years_experience} năm, ${YEARS_SOURCE[r.cv_meta.years_source] || "ước lượng"}`
      : "Chưa xác định được";
    $("cv-edu").textContent = r.cv.education || "Chưa thấy trong CV";
    $("cv-source").textContent = CV_SOURCE[r.cv_meta.source] || r.cv_meta.source || "";
    renderFlags($("cv-flags"), r.integrity.inconsistencies || []);
    const lvl = r.integrity.level;
    $("cv-guard").textContent = !lvl || lvl === "clean"
      ? "Không thấy chữ ẩn hay câu lệnh chèn vào CV"
      : `Có dấu hiệu bất thường (${r.integrity.findings.filter((f) => f !== "inconsistency").join(", ")}). Kết quả cần người duyệt.`;
    $("cv-skills").replaceChildren(...(r.cv.skills || []).map((s) => Object.assign(document.createElement("li"), { textContent: s })));
    const changed = run.review?.changed || [];
    $("cv-edited").hidden = !run.review;
    $("cv-edited").textContent = changed.length
      ? `Bạn đã sửa ${changed.map((k) => FIELD_VN[k] || k).join(", ")} trước khi tìm việc.`
      : "Bạn đã giữ nguyên hồ sơ máy đọc.";

    // Việc làm
    const tpl = $("job-tpl"), list = $("jobs");
    list.replaceChildren(...r.jobs.map((job, i) => {
      const node = tpl.content.firstElementChild.cloneNode(true);
      node.querySelector(".rank").textContent = i + 1;
      node.querySelector(".job-title").textContent = job.name;
      node.querySelector(".company").textContent = job.company || "";
      node.querySelector(".level").textContent = (job.experience_level || "")
        + (job.n_similar ? ` · +${job.n_similar} tin tương tự đã gộp` : "");
      // similar_skills: [kỹ năng của tin, cụm của CV] máy chỉ thấy gần nghĩa, không thấy đúng chữ -> mức riêng, không tính là đã có
      const near = new Map(job.similar_skills || []);
      const met = (job.matched_skills || []).filter((s) => !near.has(s)), missing = job.missing_skills || [];
      const total = met.length + near.size + missing.length;
      const strip = node.querySelector(".strip");
      strip.setAttribute("aria-label", `Đáp ứng ${met.length} trên ${total} yêu cầu` + (near.size ? `, ${near.size} gần giống` : ""));
      [...met.map((s) => [s, "met"]), ...[...near.keys()].map((s) => [s, "near"]), ...missing.map((s) => [s, ""])].forEach(([s, kind], j) => {
        const c = document.createElement("i");
        c.className = kind ? `cell ${kind}` : "cell";
        c.title = kind === "met" ? `Có: ${s}` : kind === "near" ? `Gần giống: ${s} (CV ghi "${near.get(s)}")` : `Chưa thấy trong CV: ${s}`;
        c.style.setProperty("--i", j);
        c.style.setProperty("--j", i);
        strip.append(c);
      });
      const fitText = node.querySelector(".fit-text");
      fitText.textContent = total ? `${met.length}/${total}` : "Chưa trích được";
      fitText.classList.toggle("none", !total);
      const why = Object.fromEntries((job.match_evidence || []).map(([s, e]) => [s, e]));
      node.querySelector(".ev-met").replaceChildren(...(met.length ? met : ["Chưa có yêu cầu nào khớp"]).map((s) => {
        const li = document.createElement("li");
        li.textContent = s;
        if (why[s]) {
          const w = document.createElement("span");
          w.className = "why";
          w.textContent = why[s].replace("≈", "gần với").replace(/\((\d)\.(\d+)\)/, "(độ giống $1,$2)");
          li.append(w);
        }
        return li;
      }));
      node.querySelector(".ev-near-col").hidden = !near.size;
      node.querySelector(".ev-near").replaceChildren(...[...near].map(([s, like]) => {
        const li = Object.assign(document.createElement("li"), { textContent: s });
        li.append(Object.assign(document.createElement("span"), { className: "why", textContent: `CV ghi "${like}"` }));
        return li;
      }));
      node.querySelector(".ev-missing").replaceChildren(...(missing.length ? missing : ["Mọi yêu cầu đều đã thấy trong CV"]).map((s) => Object.assign(document.createElement("li"), { textContent: s })));
      // Hai danh sách ở trên đã nói phần kỹ năng; dòng này chỉ thêm cấp độ và điểm xếp hạng
      const parts = [];
      if (job.experience_level) parts.push(`Tin tuyển cấp ${job.experience_level}, CV có ${r.cv.years_experience ?? "?"} năm kinh nghiệm.`);
      if (job.rerank_score != null) parts.push(`Điểm xếp hạng ${job.rerank_score.toFixed(2).replace(".", ",")} (gộp độ liên quan, mức đáp ứng yêu cầu và cấp độ).`);
      node.querySelector(".reason").textContent = parts.join(" ");
      const btn = node.querySelector(".toggle"), ev = node.querySelector(".evidence");
      btn.addEventListener("click", () => {
        const open = ev.hidden;
        ev.hidden = !open;
        btn.setAttribute("aria-expanded", String(open));
        btn.textContent = open ? "Ẩn bằng chứng" : "Xem bằng chứng";
        if (open) loadLLM(`/api/runs/${run.id}/jobs/${i}/explain`, node.querySelector(".llm-reason"), "Đang viết giải thích…");
      });
      const votes = [...node.querySelectorAll(".vote-btn")], note = node.querySelector(".vote-note");
      const showVote = (v) => votes.forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.vote === v)));
      showVote(job.feedback);
      node.querySelector(".vote").hidden = partial;  // lượt chưa xong thì chưa nhận đánh giá
      votes.forEach((b) => b.addEventListener("click", async () => {
        const vote = b.getAttribute("aria-pressed") === "true" ? null : b.dataset.vote;  // bấm lại để bỏ chọn
        try {
          const res = await fetch(`/api/runs/${run.id}/jobs/${i}/feedback`, { method: "POST",
            headers: { "Content-Type": "application/json" }, body: JSON.stringify({ vote }) });
          if (!res.ok) throw new Error();
          job.feedback = vote;
          showVote(vote);
          note.textContent = vote ? "Đã ghi nhận." : "Đã bỏ đánh giá.";
        } catch { note.textContent = "Chưa ghi được, thử lại sau."; }
      }));
      return node;
    }));
    list.hidden = !r.jobs.length;
    $("tabs").hidden = !r.jobs.length;
    if (partial) setCareer("loading");  // việc đã xếp xong, tư vấn nghề còn chạy nền: đọc việc trước, tab kia báo khi xong
    list.classList.remove("reveal");
    void list.offsetWidth;
    list.classList.add("reveal");
  }
  if (partial) return;  // tư vấn nghề + thời gian xử lý hiện khi lượt xong

  renderCareer(r);
  startChat(run.id);
  renderDecisions(r, run.filters);
  if (r.career && r.career.facts) loadLLM(`/api/runs/${run.id}/career-advice`, $("career-llm"), "Đang viết lời tư vấn…");

  const tok = r.token_usage || {};
  const nTok = (tok.prompt_tokens || 0) + (tok.completion_tokens || 0);
  const F = run.filters || {};
  const fdesc = [F.market === "vn" ? "tin tại Việt Nam" : F.market === "intl" ? "tin quốc tế" : "",
                 F.lang === "vi" ? "tin tiếng Việt" : F.lang === "en" ? "tin tiếng Anh" : "",
                 F.level ? `cấp ${F.level}` : "", F.max_age_days ? `đăng trong ${F.max_age_days} ngày` : "",
                 F.employment_type ? `loại việc ${EMP_VN[F.employment_type] || F.employment_type}` : "",
                 F.work_mode ? (MODE_VN[F.work_mode] || F.work_mode) : "",
                 F.education ? `không đòi bằng cao hơn ${EDU_VN[F.education] || F.education}` : "",
                 F.has_salary ? "có ghi lương" : ""].filter(Boolean);
  $("run-meta").textContent = (fdesc.length ? `Bộ lọc: ${fdesc.join(", ")}. ` : "") + `Mô hình ngôn ngữ dùng ${nTok.toLocaleString("vi-VN")} token. `
    + "Mọi mô hình chạy trên máy này, CV không được gửi ra ngoài và file tải lên đã xoá sau khi đọc.";
  $("run-meta").hidden = false;
  $("results").focus();
}

function fitStrip(met, missing, near = new Map()) {
  const strip = document.createElement("span");
  strip.className = "strip";
  strip.setAttribute("role", "img");
  strip.setAttribute("aria-label", `Đã có ${met.length} trên ${met.length + near.size + missing.length} yêu cầu` + (near.size ? `, ${near.size} gần giống` : ""));
  [...met.map((s) => [s, "met"]), ...[...near.keys()].map((s) => [s, "near"]), ...missing.map((s) => [s, ""])].forEach(([s, kind]) => {
    const c = document.createElement("i");
    c.className = kind ? `cell ${kind}` : "cell";
    c.title = kind === "met" ? `Có: ${s}` : kind === "near" ? `Gần giống: ${s} (CV ghi "${near.get(s)}")` : `Chưa thấy trong CV: ${s}`;
    strip.append(c);
  });
  return strip;
}

// Giải thích / tư vấn do LLM lõi viết THEO YÊU CẦU từ dữ kiện đã kiểm (agent/hr_reasoning.py); sai -> câu mẫu.
const llmCache = new Map();
// Đọc SSE từ `${url}/stream`: sự kiện {text} hiện chữ dần, {final} là kết quả đã qua kiểm (có thể khác chữ đã hiện)
async function streamLLM(url, onText, body) {
  const r = await fetch(`${url}/stream`, body ? { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) } : { method: "POST" });
  if (!r.ok) return null;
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

async function loadLLM(url, box, waitText) {
  if (!box) return;
  const text = box.querySelector(".llm-text"), src = box.querySelector(".llm-src");
  box.hidden = false;
  if (!llmCache.has(url)) {
    text.textContent = waitText; src.textContent = "";
    llmCache.set(url, streamLLM(url, (t) => { text.textContent = t; }).catch(() => null));
  }
  const res = await llmCache.get(url);
  if (!res) { box.hidden = true; llmCache.delete(url); return; }
  if (res.source !== "llm") llmCache.delete(url); // câu mẫu: lần mở sau hỏi lại server, Ollama có thể đã lên
  text.textContent = res.text;
  src.textContent = res.source === "llm"
    ? `Mô hình ngôn ngữ viết từ các dữ kiện ở trên (${res.seconds} giây).`
    : "Câu mẫu dựng từ dữ kiện, chưa qua mô hình ngôn ngữ.";
}

// Hỏi về kết quả (agent/chat.py): trả lời từ dữ kiện của lượt, SSE cộng dồn chữ; lịch sử gửi kèm (server cắt còn 6 tin)
const CHAT_IDEAS = ["Tóm tắt ứng viên này", "Việc nào hợp nhất, còn thiếu gì?", "CV có điểm gì bất thường không?", "Nên hỏi gì khi phỏng vấn?"];
let chatRun = null, chatHist = [], chatBusy = false;

function resetChat() {
  chatRun = null; chatHist = []; chatBusy = false;
  $("chat").hidden = true;
  $("chat-log").replaceChildren();
  $("chat-status").textContent = "";
}

function startChat(runId) {
  if (chatRun === runId) return;  // renderResult chạy lại khi poll: giữ hội thoại đang có
  resetChat();
  chatRun = runId;
  $("chat-suggest").replaceChildren(...CHAT_IDEAS.map((q) => {
    const li = document.createElement("li"), b = document.createElement("button");
    b.type = "button"; b.textContent = q; b.addEventListener("click", () => askChat(q));
    li.append(b); return li;
  }));
  $("chat").hidden = false;
}

function turn(cls, who, text) {
  const li = document.createElement("li");
  li.className = `turn ${cls}`;
  const w = document.createElement("span"), t = document.createElement("p");
  w.className = "turn-who"; w.textContent = who; t.className = "turn-text"; t.textContent = text;
  li.append(w, t);
  $("chat-log").append(li);
  return li;
}

async function askChat(q) {
  q = q.trim();
  if (!q || chatBusy || !chatRun) return;
  chatBusy = true; $("chat-send").disabled = true; $("chat-q").value = "";
  turn("user", "Bạn", q);
  const bot = turn("bot wait", "Trợ lý", "Đang đọc dữ kiện…"), text = bot.querySelector(".turn-text");
  let res = null;
  try {
    res = await streamLLM(`/api/runs/${chatRun}/chat`, (t) => { bot.classList.remove("wait"); text.textContent = `Đang viết… (${t.split(/\s+/).length} chữ)`;  /* câu chỉ hiện sau khi đã qua bộ lọc */ },
                          { question: q, history: chatHist.slice(-12) });
  } catch (e) { res = null; }
  bot.classList.remove("wait");
  if (res && res.text) {
    text.textContent = res.text;
    const llm = res.source === "llm", facts = res.source === "facts";
    if (llm || facts) chatHist.push({ role: "user", text: q }, { role: "assistant", text: res.text });
    const m = document.createElement("p");
    m.className = "turn-meta";
    m.textContent = llm ? `Mô hình ngôn ngữ viết từ dữ kiện của lượt này (${res.seconds} giây).`
                        : facts ? "Lấy thẳng từ thứ hạng và dữ kiện của lượt này, không qua mô hình ngôn ngữ."
                        : "Câu mẫu: mô hình chưa trả lời được câu này từ dữ kiện.";
    bot.append(m);
    $("chat-status").textContent = res.text;  // đọc một lần khi xong, không đọc từng chữ lúc đang viết
  } else {
    bot.classList.add("err");
    text.textContent = "Chưa trả lời được lúc này (mô hình ngôn ngữ chưa phản hồi). Câu hỏi đã được giữ lại, bấm Hỏi để thử lại.";
    $("chat-q").value = q;
  }
  bot.scrollIntoView({ block: "nearest" });
  chatBusy = false; $("chat-send").disabled = false; $("chat-q").focus();
}

$("chat-form").addEventListener("submit", (e) => { e.preventDefault(); askChat($("chat-q").value); });

// Quyết định của agent (agent/graph/controller.py): thử lại, đổi cách tìm, tự kiểm giải thích
const ACTION_VN = { reparse: "Đọc lại CV", reparse_ocr: "Đọc lại CV bằng OCR", reparse_failed: "Đọc lại CV thất bại",
  "retry:cv_text": "Tìm lại", "retry:profile": "Tìm lại bằng hồ sơ", accept_result: "Dùng kết quả hiện có",
  re_extract: "Trích lại yêu cầu job", drop_ungrounded: "Bỏ mục không có căn cứ" };
function renderDecisions(r, filters) {
  const ds = r.decisions || [];
  const weak = ds.find((d) => d.action === "accept_result");
  // Việc đứng đầu chỉ đáp ứng < 35% yêu cầu khi đang giới hạn một thị trường: thường là ngành ít tin ở thị trường đó
  // (vd. điều dưỡng trong tin ITviec / VietnamWorks). Đo 2026-11-07: CV hợp thị trường đứng đầu >= 0,5.
  const top = (r.jobs || [])[0], met = top ? (top.matched_skills || []).length : 0;
  const tot = top ? met + (top.missing_skills || []).length : 0;
  const narrow = ["vn", "intl"].includes((filters || {}).market);
  const scope = !weak && narrow && tot > 0 && met / tot < 0.35;
  $("agent-notes").hidden = !ds.length && !scope;
  $("agent-warn").hidden = !weak && !scope;
  $("agent-warn").textContent = weak
    ? "Hồ sơ có ít thông tin nên các việc dưới đây chỉ khớp ở mức thấp. Hãy bổ sung chức danh và kỹ năng rồi tìm lại để có kết quả tốt hơn."
    : scope ? "Việc đứng đầu mới đáp ứng ít yêu cầu. Phạm vi việc đang giới hạn ở một thị trường nên ngành của bạn có thể ít tin: thử chọn phạm vi \"Tất cả\" rồi tìm lại."
    : "";
  $("agent-sum").parentElement.hidden = !ds.length;
  if (!ds.length) return;
  $("agent-sum").textContent = `Tự điều chỉnh ${ds.length} lần trong lượt này`;
  $("agent-list").replaceChildren(...ds.map((d) => Object.assign(document.createElement("li"),
    { textContent: `${ACTION_VN[d.action] || d.action}: ${d.reason}` })));
}

// Hướng phát triển (agent/career.py): kỹ năng nên học + chức danh ở cấp tiếp theo — đều chọn bằng code từ dữ kiện đã kiểm
// Hai tab: "Việc hợp nhất" (mặc định) và "Hướng phát triển". careerState: none (chưa có / không có gợi ý) | loading | ready
let activeTab = "jobs", careerState = "none";
function showTab(name) {
  activeTab = name === "career" && careerState === "none" ? "jobs" : name;
  const career = activeTab === "career";
  $("tab-jobs").setAttribute("aria-selected", String(!career));
  $("tab-career").setAttribute("aria-selected", String(career));
  $("jobs-panel").hidden = career;
  $("career").hidden = !career;
  syncCareerNote();
}
function syncCareerNote() {
  $("tab-career-note").textContent = careerState === "loading" ? "đang chuẩn bị…"
    : careerState === "ready" && activeTab !== "career" ? "mới" : "";
}
function setCareer(state) {
  careerState = state;
  $("tab-career").hidden = state === "none";
  $("career-wait").hidden = state !== "loading";
  if (state === "loading") { $("gaps-block").hidden = true; $("paths-block").hidden = true; }
  showTab(activeTab);
}
$("tab-jobs").addEventListener("click", () => showTab("jobs"));
$("tab-career").addEventListener("click", () => showTab("career"));
$("tabs").addEventListener("keydown", (e) => {  // mũi tên trái / phải đổi tab (chỉ 2 tab) và đưa tiêu điểm theo
  if (!["ArrowLeft", "ArrowRight"].includes(e.key) || careerState === "none") return;
  showTab(activeTab === "jobs" ? "career" : "jobs");
  $(`tab-${activeTab}`).focus();
});

function renderCareer(r) {
  const c = r.career || {}, gaps = c.skill_gaps || [], paths = c.paths || [];
  $("gaps-block").hidden = !gaps.length;
  $("paths-block").hidden = !paths.length;
  setCareer(gaps.length || paths.length ? "ready" : "none");
  const k = r.jobs.length;

  $("gaps").replaceChildren(...gaps.map((g) => {
    const row = document.createElement("li");
    const name = Object.assign(document.createElement("span"), { className: "gap-name", textContent: g.skill });
    const strip = document.createElement("span");
    strip.className = "strip";
    strip.setAttribute("role", "img");
    const titles = g.jobs.map((i) => r.jobs[i]?.name).filter(Boolean);
    strip.setAttribute("aria-label", `${g.n_jobs} trên ${k} việc cần: ${titles.join("; ")}`);
    for (let i = 0; i < k; i++) {
      const cell = document.createElement("i");
      cell.className = g.jobs.includes(i) ? "cell need" : "cell";
      cell.title = `Việc ${i + 1}: ${r.jobs[i].name}${g.jobs.includes(i) ? " (cần)" : ""}`;
      strip.append(cell);
    }
    const note = document.createElement("span");
    note.className = "gap-alias";
    note.textContent = `${g.n_jobs}/${k} việc cần` + (g.aliases.length ? `, cũng ghi là ${g.aliases.join(", ")}` : "");
    row.append(name, strip, note);
    return row;
  }));

  $("paths-title").textContent = `Bước tiếp theo: vị trí cấp ${c.next_level}`;
  const years = r.cv.years_experience != null ? `${r.cv.years_experience} năm kinh nghiệm, tương ứng cấp ${c.current_level}` : `cấp ${c.current_level}`;
  $("paths-lede").textContent = c.next_level === c.current_level
    ? `CV của bạn đã ở cấp cao nhất (${years}). Đây là các vị trí cùng cấp gần với hồ sơ nhất.`
    : `CV của bạn có ${years}. Đây là các chức danh cấp ${c.next_level} gần với hồ sơ nhất trong số tin tuyển dụng, kèm yêu cầu bạn đã có và chưa thấy trong CV.`;
  $("paths").replaceChildren(...paths.map((p) => {
    const row = document.createElement("li");
    row.className = "path";
    const title = Object.assign(document.createElement("p"), { className: "path-title", textContent: p.title });
    const org = Object.assign(document.createElement("p"), { className: "path-org" });
    org.textContent = [p.company, p.n_similar > 1 ? `${p.n_similar} tin cùng chức danh` : ""].filter(Boolean).join(" · ");
    const fit = document.createElement("div");
    fit.className = "fit";
    const near = new Map(p.similar_skills || []);
    const met = (p.matched_skills || []).filter((s) => !near.has(s)), missing = p.missing_skills || [];
    const total = met.length + near.size + missing.length;
    fit.append(fitStrip(met, missing, near), Object.assign(document.createElement("span"), {
      className: "fit-text", textContent: total ? `Đã có ${met.length}/${total} yêu cầu` : "Chưa trích được yêu cầu" }));
    const lists = document.createElement("div");
    lists.className = "path-lists";
    if (met.length) lists.append(Object.assign(document.createElement("p"), { innerHTML: "<b>Đã có:</b> " }));
    if (met.length) lists.lastChild.append(met.join(", "));
    if (near.size) lists.append(Object.assign(document.createElement("p"), { innerHTML: "<b>Gần giống, cần xem lại:</b> " }));
    if (near.size) lists.lastChild.append([...near].map(([s, like]) => `${s} (CV ghi "${like}")`).join("; "));
    if (missing.length) lists.append(Object.assign(document.createElement("p"), { innerHTML: "<b>Chưa thấy trong CV:</b>" }));
    if (missing.length) lists.lastChild.append(missing.join(", "));
    row.append(title, org, fit, lists);
    return row;
  }));
}

// ---------- Xử lý theo lô: nhiều CV một lần, chạy lần lượt, không dừng kiểm tra hồ sơ ----------
async function submitBatch() {
  submit.disabled = true;
  submit.textContent = "Đang gửi CV…";
  const body = new FormData();
  [...fileInput.files].forEach((f) => body.append("files", f));
  for (const name of ["market", "lang", "level"]) body.append(name, form.elements[name].value);
  try {
    const res = await fetch("/api/batches", { method: "POST", body });
    const data = await res.json();
    if (!res.ok) throw new Error(detailMsg(data.detail) || "Không gửi được CV.");
    history.replaceState(null, "", `?batch=${data.batch_id}`);
    followBatch(data.batch_id);
  } catch (err) {
    $("form-error").textContent = err.message;
    $("form-error").hidden = false;
    submit.disabled = false;
    submit.textContent = "Tìm việc phù hợp";
  }
}

const STATUS_VN = { queued: "Đang chờ", running: "Đang chạy", done: "Xong", error: "Lỗi" };
function followBatch(batchId) {
  clearInterval(pollTimer);
  for (const id of ["empty", "waiting", "jobs", "tabs", "career", "chat", "agent-notes", "review", "cv", "run-error", "run-meta", "progress", "progress-total"]) $(id).hidden = true;
  $("results-title").textContent = "Kết quả theo lô";
  $("batch").hidden = false;
  const poll = async () => {
    const res = await fetch(`/api/batches/${batchId}`);
    if (!res.ok) { clearInterval(pollTimer); showError("Không tìm thấy lô này."); return; }
    const b = await res.json();
    $("batch-sum").textContent = `Đã xử lý ${b.finished}/${b.total} CV. Mỗi CV chạy lần lượt; bấm “Xem chi tiết” để mở đầy đủ kết quả của CV đó.`;
    $("batch-rows").replaceChildren(...b.runs.map((r, i) => {
      const tr = document.createElement("tr");
      const top = r.jobs[0];
      const cells = [i + 1, r.filename, [r.cv.name, r.cv.title].filter(Boolean).join(" · "),
        top ? `${top.name}${top.company ? ` (${top.company})` : ""}, đáp ứng ${top.matched}/${top.total}` : "",
        (STATUS_VN[r.status] || r.status) + (r.seconds != null ? `, ${vn(r.seconds)} giây` : "") + (r.error ? `: ${r.error_code ? (CODE_VN[r.error_code] || r.error_code) + ". " : ""}${r.error}` : "")];
      cells.forEach((c) => tr.append(Object.assign(document.createElement("td"), { textContent: c })));
      const link = document.createElement("td");
      if (r.status === "done") link.append(Object.assign(document.createElement("a"), { href: `?run=${r.id}`, textContent: "Xem chi tiết" }));
      tr.append(link);
      return tr;
    }));
    if (b.finished === b.total) {
      clearInterval(pollTimer);
      submit.disabled = !fileInput.files[0];
      submit.textContent = "Tìm việc phù hợp";
    }
  };
  poll();
  pollTimer = setInterval(poll, 2000);
}

// Mở lại kết quả cũ qua ?run=<id> / ?batch=<id>
const params = new URLSearchParams(location.search);
if (params.get("run")) follow(params.get("run"));
else if (params.get("batch")) followBatch(params.get("batch"));
