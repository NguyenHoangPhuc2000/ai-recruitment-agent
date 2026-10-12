// Web app CV -> Job: tải CV, theo dõi 5 bước thật của agent, hiển thị top-5 với dải yêu cầu.
const $ = (id) => document.getElementById(id);
const form = $("upload"), fileInput = $("file"), submit = $("submit");
let pollTimer = null;

const YEARS_SOURCE = {
  statement: "theo câu trong CV",
  date_ranges: "cộng từ các mốc thời gian làm việc",
  llm: "ước lượng từ CV",
};
const vn = (x) => String(x).replace(".", ",");
const CV_SOURCE = { text_layer: "đọc chữ trong file", ocr: "nhận dạng chữ trong ảnh (OCR)", text: "văn bản" };

function setFile(file) {
  if (!file) return;
  const dt = new DataTransfer();
  dt.items.add(file);
  fileInput.files = dt.files;
  $("file-name").textContent = file.name;
  $("file-name").hidden = false;
  $("form-error").hidden = true;
  submit.disabled = false;
}

fileInput.addEventListener("change", () => setFile(fileInput.files[0]));
["dragenter", "dragover"].forEach((ev) => form.addEventListener(ev, (e) => { e.preventDefault(); form.classList.add("dragging"); }));
["dragleave", "drop"].forEach((ev) => form.addEventListener(ev, (e) => { e.preventDefault(); form.classList.remove("dragging"); }));
form.addEventListener("drop", (e) => setFile(e.dataTransfer.files[0]));

form.addEventListener("submit", async (e) => {
  e.preventDefault();
  const file = fileInput.files[0];
  if (!file) return;
  submit.disabled = true;
  submit.textContent = "Đang gửi CV…";
  const body = new FormData();
  body.append("file", file);
  try {
    const res = await fetch("/api/runs", { method: "POST", body });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Không gửi được CV.");
    history.replaceState(null, "", `?run=${data.run_id}`);
    follow(data.run_id);
  } catch (err) {
    $("form-error").textContent = err.message;
    $("form-error").hidden = false;
    submit.disabled = false;
    submit.textContent = "Tìm việc phù hợp";
  }
});

function follow(runId) {
  clearInterval(pollTimer);
  $("empty").hidden = true;
  $("jobs").hidden = true;
  $("run-error").hidden = true;
  $("run-meta").hidden = true;
  $("progress").hidden = false;
  submit.textContent = "Đang xử lý…";
  const poll = async () => {
    const res = await fetch(`/api/runs/${runId}`);
    if (!res.ok) { showError("Không tìm thấy lượt xử lý này. Hãy tải CV lại."); return; }
    const run = await res.json();
    renderProgress(run);
    if (run.status === "done") { clearInterval(pollTimer); renderResult(run); }
    if (run.status === "error") { clearInterval(pollTimer); showError(`Xử lý dừng giữa chừng: ${run.error}. Kiểm tra Postgres và Ollama đang chạy rồi thử lại.`); }
  };
  poll();
  pollTimer = setInterval(poll, 2000);
}

function renderProgress(run) {
  const list = $("progress");
  list.replaceChildren(...run.steps.map((s) => {
    const li = document.createElement("li");
    li.className = s.status;
    const label = document.createElement("span");
    label.textContent = s.label;
    const t = document.createElement("span");
    t.className = "t";
    t.textContent = s.seconds != null ? `${vn(s.seconds)} giây` : (s.status === "running" ? "đang chạy" : "");
    li.append(label, t);
    return li;
  }));
  if (run.status === "running" || run.status === "queued") {
    let note = list.nextElementSibling;
    if (!note || !note.classList.contains("progress-note")) {
      note = document.createElement("p");
      note.className = "progress-note";
      list.after(note);
    }
    note.textContent = "Lần đầu mất vài phút vì phải nạp các mô hình. Có thể để trang mở và quay lại sau, kết quả giữ theo đường dẫn trên thanh địa chỉ.";
  }
}

function showError(msg) {
  $("progress").hidden = true;
  document.querySelector(".progress-note")?.remove();
  $("run-error").textContent = msg;
  $("run-error").hidden = false;
  submit.disabled = !fileInput.files[0];
  submit.textContent = "Tìm việc phù hợp";
}

function renderResult(run) {
  const r = run.result;
  $("progress").hidden = true;
  document.querySelector(".progress-note")?.remove();
  submit.disabled = !fileInput.files[0];
  submit.textContent = "Tìm việc phù hợp";

  // Hồ sơ
  $("cv").hidden = false;
  $("cv-name").textContent = r.cv.name || "Chưa đọc được tên";
  $("cv-title").textContent = r.cv.title || "";
  $("cv-years").textContent = r.cv.years_experience != null
    ? `${r.cv.years_experience} năm, ${YEARS_SOURCE[r.cv_meta.years_source] || "ước lượng"}`
    : "Chưa xác định được";
  $("cv-edu").textContent = r.cv.education || "Chưa thấy trong CV";
  $("cv-source").textContent = CV_SOURCE[r.cv_meta.source] || r.cv_meta.source || "";
  const lvl = r.integrity.level;
  $("cv-guard").textContent = !lvl || lvl === "clean"
    ? "Không thấy chữ ẩn hay câu lệnh chèn vào CV"
    : `Có dấu hiệu bất thường (${(r.integrity.findings || []).join(", ")}). Kết quả cần người duyệt.`;
  $("cv-skills").replaceChildren(...(r.cv.skills || []).map((s) => Object.assign(document.createElement("li"), { textContent: s })));

  // Việc làm
  const tpl = $("job-tpl"), list = $("jobs");
  list.replaceChildren(...r.jobs.map((job, i) => {
    const node = tpl.content.firstElementChild.cloneNode(true);
    node.querySelector(".rank").textContent = i + 1;
    node.querySelector(".job-title").textContent = job.name;
    node.querySelector(".company").textContent = job.company || "";
    node.querySelector(".level").textContent = job.experience_level ? `Cấp độ: ${job.experience_level}` : "";
    const met = job.matched_skills || [], missing = job.missing_skills || [], total = met.length + missing.length;
    const strip = node.querySelector(".strip");
    strip.setAttribute("aria-label", `Đáp ứng ${met.length} trên ${total} yêu cầu`);
    [...met.map((s) => [s, true]), ...missing.map((s) => [s, false])].forEach(([s, ok], j) => {
      const c = document.createElement("i");
      c.className = ok ? "cell met" : "cell";
      c.title = ok ? `Có: ${s}` : `Thiếu: ${s}`;
      c.style.setProperty("--i", j);
      c.style.setProperty("--j", i);
      strip.append(c);
    });
    node.querySelector(".fit-text").textContent = total ? `Đáp ứng ${met.length}/${total} yêu cầu` : "Chưa trích được yêu cầu của tin này";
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
    node.querySelector(".ev-missing").replaceChildren(...(missing.length ? missing : ["Không thiếu yêu cầu nào"]).map((s) => Object.assign(document.createElement("li"), { textContent: s })));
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
    });
    return node;
  }));
  list.hidden = false;
  list.classList.remove("reveal");
  void list.offsetWidth;
  list.classList.add("reveal");

  const tok = r.token_usage || {};
  const nTok = (tok.prompt_tokens || 0) + (tok.completion_tokens || 0);
  $("run-meta").textContent = `Xử lý trong ${vn(run.seconds)} giây, mô hình ngôn ngữ dùng ${nTok.toLocaleString("vi-VN")} token. `
    + "Mọi mô hình chạy trên máy này, CV không được gửi ra ngoài và file tải lên đã xoá sau khi đọc.";
  $("run-meta").hidden = false;
  $("results").focus();
}

// Mở lại kết quả cũ qua ?run=<id>
const existing = new URLSearchParams(location.search).get("run");
if (existing) follow(existing);
