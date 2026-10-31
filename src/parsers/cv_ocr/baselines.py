"""
baselines.py
-------------
Hai baseline trích xuất thông tin CV từ ẢNH (zero-shot, dạng Document VQA: hỏi từng trường):

  B1  OCR -> LayoutLMv3  (Huang et al. 2022, arXiv:2204.08387)
      RapidOCR (PP-OCR, ONNX) đọc chữ + toạ độ -> LayoutLMv3 (text + layout + ảnh) chọn span trả lời.
      Checkpoint: rubentito/layoutlmv3-base-mpdocvqa (fine-tune MP-DocVQA, license CC BY-NC-SA 4.0).
  B2  OCR-free Donut     (Kim et al. 2022, arXiv:2111.15664)
      Swin encoder đọc thẳng ảnh -> BART decoder sinh câu trả lời, không qua OCR.
      Checkpoint: naver-clova-ix/donut-base-finetuned-docvqa (MIT).

Cả hai CHƯA fine-tune trên CV: đây là mốc zero-shot. Output chung (CV_FIELDS):
  name, email, phone, title, years_experience (int|None), education, skills (list[str])

Dùng:
    from parsers.cv_ocr.baselines import LayoutLMv3OCR, DonutOCRFree, load_image
    ext = DonutOCRFree(); fields = ext.extract(load_image("cv.pdf"))
"""

from __future__ import annotations

import re
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

QUESTIONS: Dict[str, str] = {
    "name": "What is the name of the person?",
    "email": "What is the email address?",
    "phone": "What is the phone number?",
    "title": "What is the job title?",
    "years_experience": "How many years of experience?",
    "education": "What is the degree?",
    "skills": "What are the skills?",
}
CV_FIELDS = list(QUESTIONS)


def load_image(path: str | Path, dpi: int = 150) -> Image.Image:
    """Ảnh (png/jpg) hoặc trang 1 của PDF -> PIL RGB."""
    path = Path(path)
    if path.suffix.lower() == ".pdf":
        import pypdfium2 as pdfium

        pdf = pdfium.PdfDocument(str(path))
        img = pdf[0].render(scale=dpi / 72).to_pil()
        pdf.close()
        return img.convert("RGB")
    return Image.open(path).convert("RGB")


def split_skills(answer: str) -> List[str]:
    parts = re.split(r"[,;|•·\n]|\band\b", answer or "")
    return [p.strip(" .:-") for p in parts if p.strip(" .:-")]


def first_int(answer: str) -> Optional[int]:
    m = re.search(r"\d+", answer or "")
    return int(m.group()) if m else None


_LABEL_PREFIX = re.compile(r"^\s*(?:e-?mail|phone|tel|mobile|name|title)\s*:\s*", re.IGNORECASE)
_EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
_PHONE = re.compile(r"\+?\(?\d[\d\s().-]{7,}\d")


def _pick(pattern: re.Pattern, answer: str) -> str:
    """Span hay dính cả dòng "email | phone | city": giữ phần khớp mẫu nếu có."""
    m = pattern.search(answer)
    return m.group().strip() if m else answer


def to_fields(answers: Dict[str, str]) -> Dict:
    """Câu trả lời thô theo câu hỏi -> schema CV chung (bỏ nhãn "Email:", "Phone:" dính vào span)."""
    out = {k: _LABEL_PREFIX.sub("", answers.get(k) or "").strip() for k in CV_FIELDS}
    out["email"] = _pick(_EMAIL, out["email"].replace(" ", ""))
    out["phone"] = _pick(_PHONE, out["phone"])
    out["years_experience"] = first_int(answers.get("years_experience", ""))
    out["skills"] = split_skills(answers.get("skills", ""))
    return out


def _device() -> str:
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


# --------------------------------------------------------------------------
# OCR (dùng chung cho B1 và cho cv_parser sau này)
# --------------------------------------------------------------------------
# Từ mục CV tiếng Việt khi model en đã làm mất dấu; cần >= 2 từ khác nhau mới coi là CV Việt
_VI_MARKERS = re.compile(r"kinh nghiem|hoc van|ky nang|dai hoc|cao dang|cu nhan|cong ty|quan ly|ky su|nhan vien|"
                         r"lam viec|muc tieu|so dien thoai|dia chi|chuyen vien|thuc tap|truong phong")


class RapidOCREngine:
    """PP-OCR (det v4) + model nhận dạng TIẾNG ANH v3: model mặc định ch_PP-OCRv4 nuốt dấu cách trong
    tiếng Anh ("WilliamJohnson"), bản en giữ đúng khoảng trắng và nhanh hơn ~30%."""

    EN_REC = ("SWHL/RapidOCR", "PP-OCRv3/en_PP-OCRv3_rec_infer.onnx")

    def __init__(self):
        from huggingface_hub import hf_hub_download
        from rapidocr_onnxruntime import RapidOCR

        self.engine = RapidOCR(rec_model_path=hf_hub_download(*self.EN_REC))
        self.vi_reader = None

    def lines(self, image: Image.Image) -> List[Tuple[str, Tuple[float, float, float, float], float]]:
        """[(text, (x0,y0,x1,y1), score)] theo thứ tự đọc (trên->dưới, trái->phải)."""
        result, _ = self.engine(np.asarray(image), use_cls=False)  # CV thẳng: bỏ bộ phân loại góc, nhanh ~30%
        out = []
        for pts, text, score in result or []:
            xs, ys = [p[0] for p in pts], [p[1] for p in pts]
            out.append((text, (min(xs), min(ys), max(xs), max(ys)), float(score)))
        return sorted(out, key=lambda l: (round(l[1][1] / 10), l[1][0]))

    def words(self, image: Image.Image) -> Tuple[List[str], List[List[int]]]:
        """Tách dòng OCR thành từ; box mỗi từ chia theo tỉ lệ số ký tự, chuẩn hoá 0..1000 (LayoutLM)."""
        W, H = image.size
        words, boxes = [], []
        for text, (x0, y0, x1, y1), _ in self.lines(image):
            toks = text.split()
            total = sum(len(t) for t in toks) + max(0, len(toks) - 1)
            cx = x0
            for t in toks:
                w = (x1 - x0) * len(t) / max(total, 1)
                words.append(t)
                boxes.append([int(1000 * cx / W), int(1000 * y0 / H), int(1000 * min(cx + w, x1) / W), int(1000 * y1 / H)])
                cx += w + (x1 - x0) / max(total, 1)
        return words, [[max(0, min(1000, v)) for v in b] for b in boxes]

    def _vietnamese(self, image: Image.Image, lines: List) -> List:
        """Đọc lại các dòng bằng EasyOCR "vi" (model en mất dấu, latin_PP-OCRv5 thiếu hầu hết chữ Việt).
        Chỉ thay phần nhận dạng, box giữ của PP-OCR. Lỗi / chưa cài -> giữ bản không dấu, LLM vẫn đọc được."""
        try:
            if self.vi_reader is None:
                import easyocr

                self.vi_reader = easyocr.Reader(["vi"], gpu=False, detector=False, verbose=False)
            W, H = image.size
            pad = lambda v, hi: int(min(max(v, 0), hi))  # noqa: E731
            boxes = [[pad(b[0] - 3, W), pad(b[2] + 3, W), pad(b[1] - 3, H), pad(b[3] + 3, H)] for _, b, _ in lines]
            res = self.vi_reader.recognize(np.asarray(image), horizontal_list=boxes, free_list=[])
            return [(t, (p[0][0], p[0][1], p[2][0], p[2][1]), float(s)) for p, t, s in res if t.strip()] or lines
        except Exception as e:
            print(f"[ocr][FALLBACK] EasyOCR lỗi ({type(e).__name__}: {e}) — giữ text không dấu")
            return lines

    def text(self, image: Image.Image) -> str:
        """Text theo thứ tự đọc: tách cột trước (ghép theo y sẽ xen dòng 2 cột), CV Việt thì đọc lại có dấu."""
        from security.cv_guard import column_regions, in_region

        lines = self.lines(image)
        if len(set(_VI_MARKERS.findall(" ".join(t.lower() for t, _, _ in lines)))) >= 2:
            lines = self._vietnamese(image, lines)
        out = []
        for r in column_regions([b for _, b, _ in lines], (0, 0, *image.size)):
            part = [l for l in lines if in_region(*l[1], r)]
            out += [t for t, _, _ in sorted(part, key=lambda l: (round(l[1][1] / 10), l[1][0]))]
        return "\n".join(out)


# --------------------------------------------------------------------------
# B1: OCR -> LayoutLMv3
# --------------------------------------------------------------------------
class LayoutLMv3OCR:
    name = "B1_ocr_layoutlmv3"
    CKPT = "rubentito/layoutlmv3-base-mpdocvqa"

    def __init__(self, window_words: int = 220, stride_words: int = 160, max_answer_tokens: int = 48):
        import torch
        from transformers import LayoutLMv3ForQuestionAnswering, LayoutLMv3Processor

        self.torch = torch
        self.device = _device()
        self.processor = LayoutLMv3Processor.from_pretrained(self.CKPT, apply_ocr=False)
        self.model = LayoutLMv3ForQuestionAnswering.from_pretrained(self.CKPT).to(self.device).eval()
        self.ocr = RapidOCREngine()
        self.window, self.stride, self.max_ans = window_words, stride_words, max_answer_tokens
        self.last_timing: Dict[str, float] = {}

    def _answer(self, image, question: str, words: List[str], boxes: List[List[int]]) -> str:
        """Câu trả lời tốt nhất qua các cửa sổ từ (LayoutLMv3 giới hạn 512 token)."""
        best, best_score = "", -1e9
        starts = range(0, max(1, len(words) - self.window + self.stride), self.stride) if words else [0]
        for s in starts:
            w, b = words[s:s + self.window] or ["empty"], boxes[s:s + self.window] or [[0, 0, 0, 0]]
            enc = self.processor(image, question, w, boxes=b, truncation="only_second", max_length=512,
                                 return_tensors="pt")
            word_ids = enc.word_ids(0)
            seq_ids = enc.sequence_ids(0)
            with self.torch.no_grad():
                out = self.model(**{k: v.to(self.device) for k, v in enc.items()})
            st, en = out.start_logits[0].cpu().numpy(), out.end_logits[0].cpu().numpy()
            ctx = [i for i, sid in enumerate(seq_ids) if sid == 1]
            if not ctx:
                continue
            top_s = sorted(ctx, key=lambda i: -st[i])[:20]
            top_e = sorted(ctx, key=lambda i: -en[i])[:20]
            for i in top_s:
                for j in top_e:
                    if i <= j < i + self.max_ans and st[i] + en[j] > best_score:
                        best_score = st[i] + en[j]
                        wi, wj = word_ids[i], word_ids[j]
                        best = " ".join(w[wi:wj + 1])
        return best

    def extract(self, image: Image.Image) -> Dict:
        t0 = time.perf_counter()
        words, boxes = self.ocr.words(image)
        t1 = time.perf_counter()
        answers = {f: self._answer(image, q, words, boxes) for f, q in QUESTIONS.items()}
        t2 = time.perf_counter()
        self.last_timing = {"ocr_s": t1 - t0, "model_s": t2 - t1}
        return to_fields(answers)


# --------------------------------------------------------------------------
# B2: Donut (OCR-free)
# --------------------------------------------------------------------------
class DonutOCRFree:
    name = "B2_donut_ocr_free"
    CKPT = "naver-clova-ix/donut-base-finetuned-docvqa"

    def __init__(self, max_new_tokens: int = 64):
        import torch
        from transformers import DonutProcessor, VisionEncoderDecoderModel

        self.torch = torch
        self.device = _device()
        self.dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.processor = DonutProcessor.from_pretrained(self.CKPT)
        self.model = VisionEncoderDecoderModel.from_pretrained(self.CKPT, torch_dtype=self.dtype).to(self.device).eval()
        self.model.generation_config.max_length = None  # chỉ dùng max_new_tokens
        self.max_new = max_new_tokens
        self.last_timing: Dict[str, float] = {}

    def _generate(self, encoder_outputs, question: str) -> str:
        tok = self.processor.tokenizer
        prompt = f"<s_docvqa><s_question>{question}</s_question><s_answer>"
        ids = tok(prompt, add_special_tokens=False, return_tensors="pt").input_ids.to(self.device)
        with self.torch.no_grad():
            seq = self.model.generate(encoder_outputs=encoder_outputs, decoder_input_ids=ids,
                                      max_new_tokens=self.max_new, pad_token_id=tok.pad_token_id,
                                      eos_token_id=tok.eos_token_id, use_cache=True, num_beams=1,
                                      bad_words_ids=[[tok.unk_token_id]])
        text = tok.batch_decode(seq)[0].replace(tok.eos_token, "").replace(tok.pad_token, "")
        m = re.search(r"<s_answer>(.*?)(?:</s_answer>|$)", text)
        return re.sub(r"<.*?>", "", m.group(1) if m else "").strip()

    def extract(self, image: Image.Image) -> Dict:
        t0 = time.perf_counter()
        pix = self.processor(image, return_tensors="pt").pixel_values.to(self.device, self.dtype)
        with self.torch.no_grad():
            enc = self.model.encoder(pixel_values=pix)  # mã hoá ảnh 1 lần, dùng cho mọi câu hỏi
        answers = {f: self._generate(enc, q) for f, q in QUESTIONS.items()}
        self.last_timing = {"ocr_s": 0.0, "model_s": time.perf_counter() - t0}
        return to_fields(answers)
