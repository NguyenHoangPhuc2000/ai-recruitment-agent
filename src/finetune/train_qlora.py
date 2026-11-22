"""
train_qlora.py
---------------
QLoRA fine-tune Qwen (mặc định Qwen2.5-7B-Instruct theo đề bài) trên dữ liệu từ build_sft_data.py.
Chạy trên GPU >= 16 GB (Colab T4 16 GB / Kaggle P100/T4x2). Máy nhóm (RTX 3050 4 GB) không đủ cho 7B;
muốn thử tại chỗ thì dùng --model Qwen/Qwen2.5-1.5B-Instruct --max-len 1536.

Cài (Colab):
  pip install -U "transformers>=4.44" "trl>=0.10" "peft>=0.12" bitsandbytes accelerate datasets

CHẠY (từ src/, sau khi copy data/sft/ lên):
  python -m finetune.train_qlora --task cv_parse --model Qwen/Qwen2.5-7B-Instruct --out runs/cvparse-7b
  python -m finetune.train_qlora --task job_skills --model Qwen/Qwen2.5-3B-Instruct --out runs/jobskills-3b
  python -m finetune.train_qlora --task cv_parse --eval-only --out runs/cvparse-7b     # chấm lại trên val

Đánh giá sau train (tự chạy cuối script, trên tập val):
  cv_parse  : JSON hợp lệ, độ chính xác từng trường + Skill F1 (cùng hàm chấm với parsers/cv_ocr/eval_cv_extraction.py)
  job_skills: Skill P/R/F1 so với nhãn teacher đã lọc
Đưa vào Ollama: merge adapter -> chuyển GGUF bằng llama.cpp (convert_hf_to_gguf.py, quantize Q4_K_M)
  -> `ollama create cv-parser -f Modelfile`, rồi đặt LOCAL_LLM_MODEL / CV2JOB_LLM trỏ tới model mới.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Dict, List

_SRC = Path(__file__).resolve().parents[1]
DATA_DIR = _SRC.parent / "data" / "sft"


def load_jsonl(path: Path) -> List[Dict]:
    return [json.loads(l) for l in path.open(encoding="utf-8")]


def parse_json(text: str) -> Dict:
    m = re.search(r"\{.*\}", text, re.S)
    try:
        return json.loads(m.group()) if m else {}
    except json.JSONDecodeError:
        return {}


def _skill_key(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(s).lower())


def score(task: str, preds: List[Dict], golds: List[Dict]) -> Dict:
    from parsers.cv_ocr.eval_cv_extraction import degree_level, score_cv

    tp = npred = ntrue = valid = 0
    field_ok: Dict[str, int] = {}
    for p, g in zip(preds, golds):
        valid += bool(p)
        key = "skills" if task == "cv_parse" else "required_skills"
        ps, gs = {_skill_key(s) for s in p.get(key) or []} - {""}, {_skill_key(s) for s in g.get(key) or []}
        tp, npred, ntrue = tp + len(ps & gs), npred + len(ps), ntrue + len(gs)
        if task == "cv_parse":
            truth = dict(g, education_text=g["education"], education_level=degree_level(g["education"]))
            pred = {k: p.get(k) or ("" if k != "skills" else []) for k in g}
            pred["years_experience"] = p.get("years_experience")
            for k, v in score_cv(pred, truth).items():
                if k.startswith("acc_"):
                    field_ok[k] = field_ok.get(k, 0) + v
    prec, rec = (tp / npred if npred else 0.0), (tp / ntrue if ntrue else 0.0)
    out = {"n": len(golds), "json_valid": valid / max(1, len(golds)), "skill_p": prec, "skill_r": rec,
           "skill_f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0}
    out.update({k: v / len(golds) for k, v in field_ok.items()})
    return out


def main():
    ap = argparse.ArgumentParser(description="QLoRA fine-tune Qwen cho cv_parse / job_skills")
    ap.add_argument("--task", choices=["cv_parse", "job_skills"], required=True)
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=float, default=2)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--max-len", type=int, default=2048)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--eval-n", type=int, default=100)
    a = ap.parse_args()

    import torch
    from datasets import Dataset
    from peft import LoraConfig, PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from trl import SFTConfig, SFTTrainer

    train = load_jsonl(DATA_DIR / f"{a.task}_train.jsonl")
    val = load_jsonl(DATA_DIR / f"{a.task}_val.jsonl")
    tok = AutoTokenizer.from_pretrained(a.model)
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                             bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16)
    model = AutoModelForCausalLM.from_pretrained(a.model, quantization_config=bnb, device_map="auto")

    if not a.eval_only:
        import inspect

        kw = dict(output_dir=a.out, num_train_epochs=a.epochs, learning_rate=a.lr,
                  per_device_train_batch_size=a.batch, gradient_accumulation_steps=a.grad_accum,
                  lr_scheduler_type="cosine", warmup_ratio=0.03, logging_steps=10, save_strategy="epoch",
                  bf16=torch.cuda.is_bf16_supported(), fp16=not torch.cuda.is_bf16_supported(),
                  gradient_checkpointing=True, report_to="none")
        params = inspect.signature(SFTConfig.__init__).parameters  # trl đổi tên max_seq_length -> max_length
        kw["max_length" if "max_length" in params else "max_seq_length"] = a.max_len
        cfg = SFTConfig(**kw)
        lora = LoraConfig(r=a.lora_r, lora_alpha=2 * a.lora_r, lora_dropout=0.05, task_type="CAUSAL_LM",
                          target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
        trainer = SFTTrainer(model=model, args=cfg, train_dataset=Dataset.from_list([{"messages": d["messages"]} for d in train]),
                             peft_config=lora, processing_class=tok)
        trainer.train()
        trainer.save_model(a.out)
        model = trainer.model
    else:
        model = PeftModel.from_pretrained(model, a.out)

    model.eval()
    preds, golds = [], []
    for d in val[: a.eval_n]:
        prompt = tok.apply_chat_template(d["messages"][:-1], tokenize=False, add_generation_prompt=True)
        ids = tok(prompt, return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(**ids, max_new_tokens=384, do_sample=False)
        preds.append(parse_json(tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True)))
        golds.append(json.loads(d["messages"][-1]["content"]))
    res = score(a.task, preds, golds)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "val_metrics.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    from eval_tracking import log_eval

    log_eval(f"train_qlora_{a.task}", res, vars(a), [Path(a.out) / "val_metrics.json"])
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
