"""Sinh notebook Colab bản làm lại: src/finetune/colab_core_llm_v2.ipynb (chạy lại script này sau khi sửa)."""
import json
from pathlib import Path

CELLS = []
md = lambda s: CELLS.append(("markdown", s))
code = lambda s: CELLS.append(("code", s))

md(r'''# LLM lõi — bản làm lại (3 nhiệm vụ, benchmark công khai tiếng Anh, train / valid / test)

| Nhiệm vụ | Benchmark (nhãn người) | Train | Valid | Test |
|---|---|---|---|---|
| fit CV–JD | cnamuangtoun/resume-job-description-fit | 5.558 cặp, cân bằng nhãn -> 8.433 | 683 (28 JD tách riêng) | 1.759 (71 JD, chính thức) |
| kỹ năng trong tin tuyển dụng | jjzha/skillspan | 493 đoạn / 140 tin | 212 / 58 (dev) | 223 / 65 (chính thức) |
| đọc CV | DataTurks resume NER (219 CV sau bỏ trùng) | 153 | 22 | 44 |

Model: Qwen2.5-3B-Instruct + QLoRA, MỘT model cho cả 3 nhiệm vụ. Loss chỉ trên câu trả lời. Checkpoint và dừng sớm theo
**val loss của fit** (nhiệm vụ chính, dùng để xếp hạng lô CV). Test chấm **một lần**, sau khi đã chốt mọi thứ trên valid.
So sánh trên test: Qwen2.5-3B gốc (zero-shot), qwen3:8b (zero-shot, model lớn hơn), mốc tầm thường; khoảng tin cậy bootstrap.

**Chuẩn bị:** `python -m finetune.build_data_v2` trong repo -> 9 file `data/sft_v2/*.jsonl` (cell 1 hỏi tải lên lần đầu).
**Lưu notebook vào Drive** (File -> Save a copy in Drive). Colab ngắt: Run all — kết quả đã có trên Drive được đọc lại, train tiếp từ checkpoint.''')

code(r'''!nvidia-smi --query-gpu=name,memory.total --format=csv
%pip install -q -U "transformers>=4.46" "trl>=0.19" "peft>=0.13" "bitsandbytes>=0.44" accelerate datasets''')

md("## 1. Cấu hình, dữ liệu")
code(r'''MODEL = "Qwen/Qwen2.5-3B-Instruct"
BASELINE_8B = "qwen3:8b"            # chỉ là mốc so sánh zero-shot
TAG = "core_v2"
EPOCHS, LR, LORA_R = 2, 1e-4, 16
MAX_LEN = 3072                      # dài nhất đo được: fit ~2,52k token, cv ~2,56k
EVAL_STEPS = 200
TASK_REPEAT = {"fit": 1, "skills": 2, "cv": 3}   # skills / cv ít mẫu hơn fit nhiều -> lặp lại trong train cho khỏi bị lấn át
SYSTEM = "You are an information extraction model for a recruitment assistant. Answer with JSON only."
MAX_NEW = {"fit": 20, "skills": 384, "cv": 384}

import os, json, re, time, random, shutil, hashlib
import numpy as np
from google.colab import drive
drive.mount("/content/drive")
SAVE_DIR = f"/content/drive/MyDrive/FA26AI45/{TAG}"
DATA_DIR = f"{SAVE_DIR}/data"
os.makedirs(DATA_DIR, exist_ok=True)
TASKS, SPLITS = ("fit", "skills", "cv"), ("train", "val", "test")
FILES = [f"{t}_{s}.jsonl" for t in TASKS for s in SPLITS]
need = [f for f in FILES if not os.path.exists(f"{DATA_DIR}/{f}")]
if need:
    from google.colab import files
    print("Chọn các file trong data/sft_v2/ của repo:", need)
    for name in files.upload():
        clean = re.sub(r" \(\d+\)", "", name)
        shutil.move(name, f"{DATA_DIR}/{clean}") if clean in FILES else os.remove(name)
    assert not [f for f in FILES if not os.path.exists(f"{DATA_DIR}/{f}")], "còn thiếu file, chạy lại cell"
load = lambda p: [json.loads(l) for l in open(p, encoding="utf-8")]
D = {t: {s: load(f"{DATA_DIR}/{t}_{s}.jsonl") for s in SPLITS} for t in TASKS}
for t in TASKS:
    print(t, {s: len(D[t][s]) for s in SPLITS})
# chống rò rỉ: valid / test không chung JD với train (fit), không chung tin (skills), không chung CV (cv) — so theo NỘI DUNG
# (mã tin SkillSpan "source:idx" đánh lại từ 1 trong mỗi file nên trùng giữa các split dù là tin khác nhau)
def units(t, rows):
    if t == "fit": return {d["messages"][1]["content"].split("Candidate CV:")[0] for d in rows}
    if t == "cv": return {d["messages"][1]["content"] for d in rows}
    post = {}
    for d in rows: post.setdefault(d["post"], []).append(d["messages"][1]["content"])
    return {"\n".join(v) for v in post.values()}
for t in TASKS:
    tr = units(t, D[t]["train"])
    for s in ("val", "test"):
        assert not tr & units(t, D[t][s]), f"{t}: {s} lẫn vào train"
print("không rò rỉ train -> val / test")''')

code(r'''# Theo GPU: giữ batch hiệu dụng 16, chỉ đổi chia batch / độ chính xác
import torch
assert torch.cuda.is_available(), "Runtime chưa có GPU: Runtime -> Change runtime type"
_g = torch.cuda.get_device_properties(0); VRAM = _g.total_memory / 2**30
BF16 = torch.cuda.is_bf16_supported()
if VRAM >= 70:   BATCH, GRAD_ACCUM, GEN_BATCH = 8, 2, 32
elif VRAM >= 35: BATCH, GRAD_ACCUM, GEN_BATCH = 4, 4, 16
elif VRAM >= 20: BATCH, GRAD_ACCUM, GEN_BATCH = 2, 8, 8
else:            BATCH, GRAD_ACCUM, GEN_BATCH = 1, 16, 4
print(f"{_g.name} {VRAM:.0f} GB | bf16={BF16} | batch {BATCH} x {GRAD_ACCUM} | gen batch {GEN_BATCH}")''')

md(r'''## 2. Hàm chấm
- **fit:** accuracy, macro-F1, recall từng nhãn, ma trận nhầm lẫn, tỉ lệ trả lời hỏng (tính là sai); nDCG@10 khi xếp CV của mỗi JD theo nhãn dự đoán (hoà: trung bình 20 thứ tự ngẫu nhiên).
- **skills:** gộp các đoạn của một tin; P / R / F1 micro — *exact* (trùng sau chuẩn hoá chữ thường, khoảng trắng, dấu câu) và *soft* (exact hoặc cosine BGE-M3 ≥ 0,72), khớp 1-1 tham lam.
- **cv:** name / title / education: đúng nguyên cụm sau chuẩn hoá, và F1 token trung bình; skills: P / R / F1 micro exact.
- **Bootstrap 95 %** (2.000 lần, seed 42) lấy mẫu theo **cụm**: JD (fit), tin (skills), CV (cv) — các mẫu trong một cụm không độc lập.''')
code(r'''def parse_json(text):
    m = re.search(r"\{.*\}", text or "", re.S)
    try:
        v = json.loads(m.group()) if m else None
    except json.JSONDecodeError:
        return None
    return v if isinstance(v, dict) else None
def norm(s): return " ".join(re.sub(r"[^\w+#/]", " ", str(s or "").lower()).split())
def prf(tp, npred, ngold):
    p, r = tp / max(npred, 1), tp / max(ngold, 1); return p, r, (2 * p * r / (p + r) if p + r else 0.0)

# ---- fit ----
FIT_LABELS = ("No Fit", "Potential Fit", "Good Fit")
def fit_label(o):
    s = str((o or {}).get("fit", "")).strip().lower()
    return next((i for i, l in enumerate(FIT_LABELS) if l.lower() == s), -1)
def ndcg10(pred, gold, seeds=20):
    ideal = sum((2 ** g - 1) / np.log2(r + 2) for r, g in enumerate(sorted(gold, reverse=True)[:10]))
    if not ideal: return None
    out = []
    for s in range(seeds):
        rnd = random.Random(s); tie = [rnd.random() for _ in pred]
        order = sorted(range(len(pred)), key=lambda i: (-pred[i], tie[i]))[:10]
        out.append(sum((2 ** gold[i] - 1) / np.log2(r + 2) for r, i in enumerate(order)) / ideal)
    return float(np.mean(out))
def fit_rows(outs, items):   # một dòng / mẫu, nhóm theo JD
    return [{"g": x["jd_id"], "y": FIT_LABELS.index(x["label"]), "p": fit_label(o)} for o, x in zip(outs, items)]
def fit_metrics(rows):
    y, p = [r["y"] for r in rows], [r["p"] for r in rows]
    f1 = [prf(sum(a == c == b for a, b in zip(y, p)), p.count(c), y.count(c))[2] for c in range(3)]
    m = {"fit_acc": np.mean([a == b for a, b in zip(y, p)]), "fit_macro_f1": np.mean(f1), "fit_invalid": np.mean([b < 0 for b in p])}
    for c, l in enumerate(("no", "pot", "good")):
        m[f"fit_recall_{l}"] = np.mean([b == c for a, b in zip(y, p) if a == c]) if c in y else float("nan")
    by = {}
    for r in rows: by.setdefault(r["g"], []).append(r)
    nd = [v for v in (ndcg10([max(r["p"], -1) for r in g], [r["y"] for r in g]) for g in by.values()) if v is not None]
    m["fit_ndcg10"] = float(np.mean(nd)) if nd else float("nan")
    return m
def fit_confusion(rows):   # dòng = nhãn thật No/Pot/Good; cột = hỏng/No/Pot/Good
    return [[sum(r["y"] == a and r["p"] == b for r in rows) for b in (-1, 0, 1, 2)] for a in range(3)]

# ---- skills ----
def dedupe(items):
    seen, out = set(), []
    for s in items:
        s = " ".join(str(s).split()).strip(" .,;:-•")
        if s and s.lower() not in seen: seen.add(s.lower()); out.append(s)
    return out
def chunk_skills(o): return dedupe([s for s in ((o or {}).get("skills") or []) if isinstance(s, str)])
ENC = None   # hàm encode BGE-M3 (nạp ở cell chấm); None -> chỉ chấm exact
def match11(pred, gold, thr=0.72):
    """số cặp khớp 1-1 (exact, soft); soft = exact hoặc cosine >= thr, tham lam cặp giống nhất trước."""
    pn, gn = [norm(x) for x in pred], [norm(x) for x in gold]
    ex = np.array([[float(a == b) for b in gn] for a in pn]) if pred and gold else np.zeros((len(pred), len(gold)))
    sims = ENC(pred) @ ENC(gold).T if (ENC and pred and gold) else np.zeros_like(ex)
    out = []
    for S in (ex, np.maximum(ex * 2, np.where(sims >= thr, sims, 0))):
        S, m = S.copy(), 0
        while S.size and S.max() > 0:
            i, j = np.unravel_index(S.argmax(), S.shape); S[i, :], S[:, j], m = 0, 0, m + 1
        out.append(m)
    return out
def skills_rows(outs, items):   # gộp đoạn -> một dòng / tin
    post = {}
    for o, x in zip(outs, items):
        p = post.setdefault(x["post"], {"g": x["post"], "pred": [], "gold": []})
        p["pred"] += chunk_skills(o); p["gold"] += json.loads(x["messages"][2]["content"])["skills"]
    rows = []
    for p in post.values():
        pred, gold = dedupe(p["pred"]), dedupe(p["gold"])
        ex, soft = match11(pred, gold)
        rows.append({"g": p["g"], "np": len(pred), "ng": len(gold), "ex": ex, "soft": soft})
    return rows
def skills_metrics(rows):
    m = {}
    for k in ("ex", "soft"):
        P, R, F = prf(sum(r[k] for r in rows), sum(r["np"] for r in rows), sum(r["ng"] for r in rows))
        m.update({f"skills_{k}_p": P, f"skills_{k}_r": R, f"skills_{k}_f1": F})
    return m

# ---- cv ----
def tok_f1(a, b):
    a, b = norm(a).split(), norm(b).split()
    if not a and not b: return 1.0
    common = sum(min(a.count(w), b.count(w)) for w in set(a))
    return prf(common, len(a), len(b))[2]
def cv_rows(outs, items):
    rows = []
    for o, x in zip(outs, items):
        g, p = json.loads(x["messages"][2]["content"]), o or {}
        r = {"g": x["id"], "valid": o is not None}
        for f in ("name", "title", "education"):
            r[f"{f}_ex"] = float(norm(p.get(f)) == norm(g[f])); r[f"{f}_tf1"] = tok_f1(p.get(f), g[f])
        ps = {norm(s) for s in (p.get("skills") or []) if isinstance(s, str)} - {""}
        gs = {norm(s) for s in g["skills"]} - {""}
        r.update(sk_tp=len(ps & gs), sk_np=len(ps), sk_ng=len(gs))
        rows.append(r)
    return rows
def cv_metrics(rows):
    m = {"cv_json_valid": np.mean([r["valid"] for r in rows])}
    for f in ("name", "title", "education"):
        m[f"cv_{f}_exact"] = np.mean([r[f"{f}_ex"] for r in rows]); m[f"cv_{f}_tokf1"] = np.mean([r[f"{f}_tf1"] for r in rows])
    P, R, F = prf(sum(r["sk_tp"] for r in rows), sum(r["sk_np"] for r in rows), sum(r["sk_ng"] for r in rows))
    m.update(cv_skills_p=P, cv_skills_r=R, cv_skills_f1=F)
    return m

ROWS = {"fit": fit_rows, "skills": skills_rows, "cv": cv_rows}
METRICS = {"fit": fit_metrics, "skills": skills_metrics, "cv": cv_metrics}
def bootstrap(rows_a, rows_b, task, n=2000, seed=42):
    """{metric: [Δ, lo, hi]} của (a - b), lấy mẫu lại CỤM (JD / tin / CV), cặp đôi giữa hai hệ."""
    groups = sorted({r["g"] for r in rows_a}, key=str)
    ga, gb = ({g: [r for r in rows if r["g"] == g] for g in groups} for rows in (rows_a, rows_b))
    rng, boot = np.random.default_rng(seed), []
    for _ in range(n):
        pick = rng.choice(len(groups), len(groups))
        ra = [r for i in pick for r in ga[groups[i]]]; rb = [r for i in pick for r in gb[groups[i]]]
        ma, mb = METRICS[task](ra), METRICS[task](rb); boot.append({k: ma[k] - mb[k] for k in ma})
    full_a, full_b = METRICS[task](rows_a), METRICS[task](rows_b)
    return {k: [round(full_a[k] - full_b[k], 4), *[round(float(x), 4) for x in np.nanpercentile([b[k] for b in boot], [2.5, 97.5])]]
            for k in full_a}''')

md("## 3. Model gốc (zero-shot) trên test")
code(r'''import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
DTYPE = torch.bfloat16 if BF16 else torch.float16
dtype_kw = "dtype" if tuple(int(x) for x in transformers.__version__.split(".")[:2]) >= (4, 56) else "torch_dtype"
tok = AutoTokenizer.from_pretrained(MODEL)
bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=DTYPE)
def load_base():
    return AutoModelForCausalLM.from_pretrained(MODEL, quantization_config=bnb, device_map="auto", **{dtype_kw: DTYPE})
model = load_base()

def generate(model, msgs, max_new):
    model.eval(); tok.padding_side = "left"; outs = []
    order = sorted(range(len(msgs)), key=lambda i: -len(msgs[i][-1]["content"]))   # gom độ dài gần nhau: ít padding
    for k in range(0, len(order), GEN_BATCH):
        idx = order[k:k + GEN_BATCH]
        enc = tok([tok.apply_chat_template(msgs[i], tokenize=False, add_generation_prompt=True) for i in idx],
                  return_tensors="pt", padding=True).to(model.device)
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.pad_token_id)
        outs += list(zip(idx, tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)))
        if (k // GEN_BATCH) % 25 == 0: print(f"  {k + len(idx)}/{len(msgs)}", flush=True)
    return [t for _, t in sorted(outs)]

def predict(model, name, split):
    """Câu trả lời thô cho mọi nhiệm vụ của split; lưu Drive, có rồi thì đọc lại."""
    path = f"{SAVE_DIR}/pred_{name}_{split}.json"
    if os.path.exists(path): return json.load(open(path))
    raw = {t: generate(model, [d["messages"][:2] for d in D[t][split]], MAX_NEW[t]) for t in TASKS}
    json.dump(raw, open(path, "w"), ensure_ascii=False)
    return raw
t0 = time.time(); RAW = {"base": predict(model, "base", "test")}
print(f"model gốc xong ({(time.time() - t0) / 60:.0f} phút)")''')

md("## 4. qwen3:8b (zero-shot) trên test — mốc model lớn hơn, qua Ollama")
code(r'''import subprocess, requests
from concurrent.futures import ThreadPoolExecutor
path_8b = f"{SAVE_DIR}/pred_{BASELINE_8B.replace(':', '-')}_test.json"
if os.path.exists(path_8b):
    RAW["8b"] = json.load(open(path_8b))
else:
    def up():
        try: return requests.get("http://localhost:11434/api/tags", timeout=3).ok
        except Exception: return False
    if not up():
        if subprocess.run(["which", "ollama"], capture_output=True).returncode:
            !apt-get -qq update > /dev/null && apt-get -qq install -y zstd > /dev/null
            !curl -fsSL https://ollama.com/install.sh | sh > /dev/null
        _log = open("/content/ollama.log", "w")
        ollama_proc = subprocess.Popen(["ollama", "serve"], env=dict(os.environ, OLLAMA_NUM_PARALLEL="8", OLLAMA_KEEP_ALIVE="60m"),
                                       stdout=_log, stderr=_log)
        for _ in range(60):
            if up(): break
            time.sleep(1)
        else:
            print(open("/content/ollama.log").read()[-2000:]); raise RuntimeError("Ollama không lên")
    !ollama pull {BASELINE_8B} 2>&1 | tail -1
    def ask(d, t):
        payload = {"model": BASELINE_8B, "system": SYSTEM, "prompt": d["messages"][1]["content"], "stream": False,
                   "format": "json", "think": False, "options": {"temperature": 0, "num_ctx": 4096, "num_predict": MAX_NEW[t]}}
        for _ in range(3):
            try:
                r = requests.post("http://localhost:11434/api/generate", json=payload, timeout=300); r.raise_for_status()
                return r.json().get("response", "")
            except Exception as e:
                err = e; time.sleep(3)
        raise RuntimeError(f"Ollama lỗi: {err}")   # lỗi kết nối không phải câu trả lời -> dừng, chạy lại cell
    RAW["8b"] = {}
    for t in TASKS:
        with ThreadPoolExecutor(8) as ex:
            RAW["8b"][t] = list(ex.map(lambda d: ask(d, t), D[t]["test"]))
        print(t, "xong")
    json.dump(RAW["8b"], open(path_8b, "w"), ensure_ascii=False)
!pkill -x ollama || true''')

md("## 5. Train QLoRA (valid: val loss từng nhiệm vụ; chọn checkpoint theo `eval_fit_loss`)")
code(r'''import inspect, glob
from datasets import Dataset
from peft import LoraConfig, PeftModel
from transformers import EarlyStoppingCallback
from trl import SFTConfig, SFTTrainer
pc = lambda d: {"prompt": d["messages"][:2], "completion": d["messages"][2:]}   # loss chỉ trên câu trả lời
train_rows = [pc(d) for t in TASKS for d in D[t]["train"] for _ in range(TASK_REPEAT[t])]
random.Random(7).shuffle(train_rows)
val_sets = {t: Dataset.from_list([pc(d) for d in D[t]["val"]]) for t in TASKS}
print("train", len(train_rows), {t: len(D[t]["train"]) * TASK_REPEAT[t] for t in TASKS}, "| valid", {t: len(v) for t, v in val_sets.items()})
CKPT, ADAPTER = f"{SAVE_DIR}/checkpoints", f"{SAVE_DIR}/adapter"
if os.path.exists(f"{ADAPTER}/train_info.json"):
    train_info = json.load(open(f"{ADAPTER}/train_info.json")); print("đã train xong -> bỏ qua")
else:
    if getattr(model, "peft_config", None):
        del model; torch.cuda.empty_cache(); model = load_base()
    kw = dict(output_dir=CKPT, num_train_epochs=EPOCHS, learning_rate=LR, lr_scheduler_type="cosine", warmup_steps=40,   # ~3% của ~1.236 bước (warmup_ratio bị bỏ ở transformers mới)
              per_device_train_batch_size=BATCH, per_device_eval_batch_size=BATCH, gradient_accumulation_steps=GRAD_ACCUM,
              logging_steps=10, eval_strategy="steps", eval_steps=EVAL_STEPS, save_strategy="steps", save_steps=EVAL_STEPS,
              save_total_limit=2, load_best_model_at_end=True, metric_for_best_model="eval_fit_loss", greater_is_better=False,
              completion_only_loss=True, bf16=BF16, fp16=not BF16, gradient_checkpointing=True, report_to="none", seed=7)
    kw["max_length" if "max_length" in inspect.signature(SFTConfig.__init__).parameters else "max_seq_length"] = MAX_LEN
    lora = LoraConfig(r=LORA_R, lora_alpha=2 * LORA_R, lora_dropout=0.05, task_type="CAUSAL_LM",
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    tok.padding_side = "right"
    trainer = SFTTrainer(model=model, args=SFTConfig(**kw), peft_config=lora, processing_class=tok,
                         train_dataset=Dataset.from_list(train_rows), eval_dataset=val_sets,
                         callbacks=[EarlyStoppingCallback(early_stopping_patience=3)])
    for n, p in trainer.model.named_parameters():   # LoRA giữ fp32
        if p.requires_grad and p.dtype != torch.float32: p.data = p.data.float()
    ckpts = glob.glob(f"{CKPT}/checkpoint-*")
    t0 = time.time(); trainer.train(resume_from_checkpoint=bool(ckpts))
    trainer.save_model(ADAPTER); tok.save_pretrained(ADAPTER)   # = checkpoint tốt nhất theo eval_fit_loss
    train_info = {"best_checkpoint": trainer.state.best_model_checkpoint, "best_eval_fit_loss": trainer.state.best_metric,
                  "steps": trainer.state.global_step, "max_steps": trainer.state.max_steps,
                  "minutes": round((time.time() - t0) / 60, 1), "log_history": trainer.state.log_history}
    json.dump(train_info, open(f"{ADAPTER}/train_info.json", "w"), indent=1)
print("checkpoint chọn:", train_info["best_checkpoint"], "| val loss fit", round(train_info["best_eval_fit_loss"], 4))

import matplotlib.pyplot as plt
H = train_info["log_history"]
plt.figure(figsize=(7, 3.2))
plt.plot([h["step"] for h in H if "loss" in h], [h["loss"] for h in H if "loss" in h], lw=.8, label="train")
for t, st in (("fit", "o-"), ("skills", ".--"), ("cv", ".--")):
    e = [h for h in H if f"eval_{t}_loss" in h]
    plt.plot([h["step"] for h in e], [h[f"eval_{t}_loss"] for h in e], st, label=f"val {t}")
if train_info["best_checkpoint"]:
    plt.axvline(int(train_info["best_checkpoint"].rsplit("-", 1)[1]), ls="--", c="gray", label="checkpoint chọn")
plt.xlabel("step"); plt.ylabel("loss (câu trả lời)"); plt.legend(fontsize=8); plt.grid(alpha=.3)
plt.savefig(f"{SAVE_DIR}/loss.png", dpi=150, bbox_inches="tight"); plt.show()''')

md("## 6. Model đã train: valid (để xem) rồi test (một lần)")
code(r'''if not getattr(model, "peft_config", None):
    model = PeftModel.from_pretrained(model, ADAPTER)
model.config.use_cache = True
RAW_VAL = predict(model, "ft", "val")
RAW["ft"] = predict(model, "ft", "test")''')

md("## 7. Bảng kết quả trên test + khoảng tin cậy")
code(r'''import pandas as pd
from transformers import XLMRobertaModel, XLMRobertaTokenizerFast   # bge-m3 = XLM-RoBERTa (tránh bảng Auto* lệch phiên bản)
_et = XLMRobertaTokenizerFast.from_pretrained("BAAI/bge-m3"); _em = XLMRobertaModel.from_pretrained("BAAI/bge-m3").cuda().eval()
_vec = {}
def ENC(ph):   # dense BGE-M3 = CLS lớp cuối, chuẩn hoá L2
    miss = [p for p in dict.fromkeys(ph) if p not in _vec]
    for i in range(0, len(miss), 64):
        b = _et(miss[i:i + 64], padding=True, truncation=True, max_length=128, return_tensors="pt").to("cuda")
        with torch.no_grad():
            v = torch.nn.functional.normalize(_em(**b).last_hidden_state[:, 0].float(), dim=-1).cpu().numpy()
        _vec.update(zip(miss[i:i + 64], v))
    return np.array([_vec[p] for p in ph], dtype=np.float32)

rows = {n: {t: ROWS[t]([parse_json(o) for o in RAW[n][t]], D[t]["test"]) for t in TASKS} for n in ("base", "8b", "ft")}
val_rows = {t: ROWS[t]([parse_json(o) for o in RAW_VAL[t]], D[t]["val"]) for t in TASKS}
table = {}
for t in TASKS:
    for n, col in (("base", "Qwen2.5-3B gốc"), ("8b", "qwen3:8b zero-shot"), ("ft", "3B + QLoRA")):
        for k, v in METRICS[t](rows[n][t]).items(): table.setdefault(k, {})[col] = round(float(v), 4)
    for k, v in METRICS[t](val_rows[t]).items(): table[k]["3B + QLoRA (valid)"] = round(float(v), 4)
# mốc tầm thường cho fit: luôn đoán No Fit
triv = [{**r, "p": 0} for r in rows["ft"]["fit"]]
for k, v in fit_metrics(triv).items(): table[k]["luôn No Fit"] = round(float(v), 4)
ci = {f"{t}: ft - {b}": bootstrap(rows["ft"][t], rows[b][t], t) for t in TASKS for b in ("base", "8b")}
summary = {"train": {k: v for k, v in train_info.items() if k != "log_history"}, "test": table, "ci": ci,
           "fit_confusion": {n: fit_confusion(rows[n]["fit"]) for n in ("base", "8b", "ft")},
           "sizes": {t: {s: len(D[t][s]) for s in SPLITS} for t in TASKS}}
json.dump(summary, open(f"{SAVE_DIR}/summary.json", "w"), indent=1, ensure_ascii=False)
display(pd.DataFrame(table).T)
print("Ma trận nhầm lẫn fit (dòng: No/Pot/Good thật; cột: hỏng/No/Pot/Good):", summary["fit_confusion"])
display(pd.DataFrame({k: {m: f"{v[0]:+.3f} [{v[1]:+.3f}; {v[2]:+.3f}]" for m, v in d.items()} for k, d in ci.items()}))''')

md(r'''## 8. Xuất GGUF Q4_K_M (dùng ở runtime qua Ollama)
Merge adapter vào model gốc fp16 trên CPU, chép tokenizer gốc, convert rồi quantize. Hết RAM: Restart session -> chạy cell 1 -> chạy riêng cell này.''')
code(r'''import gc
from peft import PeftModel
from huggingface_hub import snapshot_download
for v in ("trainer", "model"): globals().pop(v, None)
gc.collect(); torch.cuda.empty_cache()
base = AutoModelForCausalLM.from_pretrained(MODEL, device_map="cpu", **{dtype_kw: torch.float16})
PeftModel.from_pretrained(base, f"{SAVE_DIR}/adapter").merge_and_unload().save_pretrained("/content/merged", safe_serialization=True)
snapshot_download(MODEL, local_dir="/content/merged", allow_patterns=["tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt"])
if not os.path.exists("/content/llama.cpp"):
    !git clone -q --depth 1 https://github.com/ggml-org/llama.cpp /content/llama.cpp
%pip install -q -r /content/llama.cpp/requirements/requirements-convert_hf_to_gguf.txt
!python /content/llama.cpp/convert_hf_to_gguf.py /content/merged --outfile /content/model-f16.gguf --outtype f16
!cd /content/llama.cpp && cmake -B build -DGGML_CUDA=OFF > /dev/null && cmake --build build --target llama-quantize -j 4 > /dev/null
# đủ 3 bản để đo trước / sau quantization (ms/token, VRAM, điểm)
shutil.copy("/content/model-f16.gguf", f"{SAVE_DIR}/qwen2.5-3b-{TAG}-f16.gguf")
for q in ("Q8_0", "Q4_K_M"):
    out = f"{SAVE_DIR}/qwen2.5-3b-{TAG}-{q.lower()}.gguf"
    !/content/llama.cpp/build/bin/llama-quantize /content/model-f16.gguf "{out}" {q}
!ls -lh {SAVE_DIR}/*.gguf''')

md("## 9. Mang kết quả về (nhỏ: summary, loss, câu trả lời thô, train_info)")
code(r'''pack = "/content/result_small"; os.makedirs(pack, exist_ok=True)
for f in ("summary.json", "loss.png", "adapter/train_info.json") + tuple(os.path.basename(p) for p in glob.glob(f"{SAVE_DIR}/pred_*.json")):
    if os.path.exists(f"{SAVE_DIR}/{f}"): shutil.copy(f"{SAVE_DIR}/{f}", pack)
shutil.make_archive(f"/content/{TAG}_results", "zip", pack)
from google.colab import files
files.download(f"/content/{TAG}_results.zip")''')


def cell(kind, src):
    c = {"cell_type": kind, "metadata": {}, "source": src.strip("\n").splitlines(keepends=True)}
    if kind == "code":
        c.update(execution_count=None, outputs=[])
    return c


nb = {"cells": [cell(k, s) for k, s in CELLS], "metadata": {"accelerator": "GPU", "colab": {"gpuType": "L4"},
      "kernelspec": {"display_name": "Python 3", "name": "python3"}, "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 0}
out = Path(__file__).with_name("colab_core_llm_v2.ipynb")
out.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
print("->", out, len(CELLS), "cells")
