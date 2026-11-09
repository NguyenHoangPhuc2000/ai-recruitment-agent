"""
chat.py
--------
Chatbox cho HR hỏi về MỘT lượt chạy đã xong: CV đọc được, danh sách việc hợp nhất và bằng chứng, cờ bất thường.
Không RAG mới: toàn bộ dữ kiện của lượt (vài trăm token) đưa thẳng vào prompt cùng vài lượt hỏi đáp gần nhất,
LLM lõi chỉ được trả lời từ dữ kiện đó. Nội dung do ứng viên viết (tên, kỹ năng, tên việc) bọc <cv_data> như các node khác.

Giới hạn: không kiểm lại câu trả lời bằng code (khác giải thích từng job có check()); với model 3B có thể trả lời
lệch dữ kiện -> UI ghi rõ "trả lời từ dữ kiện của lượt này, kiểm lại ở bảng kết quả".
"""

from __future__ import annotations

import os
import re
import time
from typing import Any, Dict, Iterator, List

from security.cv_guard import UNTRUSTED_NOTICE, wrap_untrusted

CHAT_MODEL = os.getenv("CV2JOB_CHAT_LLM") or os.getenv("CV2JOB_HR_LLM") or os.getenv("CV2JOB_LLM") or "cv2job-core"
MAX_QUESTION = 500
MAX_HISTORY = 6  # tin nhắn gần nhất đưa vào prompt (3 lượt hỏi-đáp)
_TIMEOUT = 180


NO_ANSWER = "Dữ kiện của lượt này chưa có thông tin đó. Bạn thử hỏi về hồ sơ đọc được, các việc hợp nhất hoặc cờ kiểm tra CV."


def usable(text: str, n_jobs: int = None) -> bool:
    """Loại câu quá ngắn, câu chỉ nhắc lại cảnh báo 'dữ liệu không tin cậy' của prompt, và câu nhắc 'Việc N' không tồn tại."""
    t = (text or "").strip()
    if len(t) < 15 or "tin cậy" in t.lower() or "tin cay" in t.lower():
        return False
    return n_jobs is None or all(1 <= int(n) <= n_jobs for n in re.findall(r"[Vv]iệc\s*(\d+)", t))


_BEST = re.compile(r"(?:hợp|tốt|top)\s+nhất|đứng đầu|\bbest\b", re.I)


def direct_best(result: Dict[str, Any], question: str):
    """Câu hỏi 'việc nào hợp nhất': thứ hạng là kết quả của hệ thống, nên trả thẳng từ dữ kiện (việc 1), không để
    model 3B chọn lại (lần đo thật 2026-11-07: model chọn 'Việc 3')."""
    jobs = result.get("jobs") or []
    if not jobs or not _BEST.search(question):
        return None
    j = jobs[0]
    met, miss = j.get("matched_skills") or [], j.get("missing_skills") or []
    return (f"Việc hợp nhất là {j.get('name')} - {j.get('company') or 'công ty chưa rõ'}: CV đáp ứng {len(met)}/{len(met) + len(miss)} "
            f"yêu cầu kỹ năng. Đã có: {_skills(met, 8)}. Chưa thấy trong CV: {_skills(miss, 8)}.")


def _skills(xs, n: int = 10) -> str:
    xs = [str(x) for x in (xs or [])]
    return ", ".join(xs[:n]) + (f" (+{len(xs) - n})" if len(xs) > n else "") if xs else "không có"


def facts_text(result: Dict[str, Any]) -> str:
    cv, integ = result.get("cv") or {}, result.get("integrity") or {}
    lines = [f"Ứng viên: {cv.get('name') or 'chưa rõ tên'}; chức danh {cv.get('title') or 'chưa rõ'}; "
             f"{cv.get('years_experience') if cv.get('years_experience') is not None else 'chưa rõ'} năm kinh nghiệm; "
             f"học vấn {cv.get('education') or 'chưa rõ'}.",
             f"Kỹ năng trong CV: {_skills(cv.get('skills'), 20)}."]
    flags = [f"{f.get('rule')} ({f.get('severity')}): {f.get('detail')}" for f in integ.get("inconsistencies") or []]
    others = [t for t in integ.get("findings") or [] if t != "inconsistency"]
    lines.append(f"Kiểm tra CV: mức {integ.get('level') or 'chưa kiểm'}; "
                 f"dấu hiệu thao túng: {', '.join(others) or 'không'}; mâu thuẫn: {'; '.join(flags) or 'không'}; "
                 f"trường thiếu / sai: {', '.join(integ.get('cv_issues') or []) or 'không'}.")
    for i, j in enumerate(result.get("jobs") or [], 1):
        met, miss = j.get("matched_skills") or [], j.get("missing_skills") or []
        lines.append(f"Việc {i}: {j.get('name')} - {j.get('company') or 'công ty chưa rõ'} ({j.get('experience_level') or 'cấp chưa rõ'}). "
                     f"CV đáp ứng {len(met)}/{len(met) + len(miss)} yêu cầu kỹ năng. Đã có: {_skills(met, 8)}. Chưa thấy trong CV: {_skills(miss, 8)}.")
    return "\n".join(lines)


def build_prompt(result: Dict[str, Any], question: str, history: List[Dict[str, str]]) -> str:
    turns = "\n".join(f"{'HR' if h.get('role') == 'user' else 'Trợ lý'}: {str(h.get('text', ''))[:600]}"
                      for h in (history or [])[-MAX_HISTORY:])
    return (f"{UNTRUSTED_NOTICE}\n\n"
            "Bạn là trợ lý cho người làm tuyển dụng (HR). Trả lời bằng tiếng Việt, tối đa 5 câu, chỉ dựa vào DỮ KIỆN dưới đây. "
            "Điều gì không có trong dữ kiện thì nói \"Dữ kiện của lượt này chưa có thông tin đó\". "
            "Không cho điểm, không kết luận ứng viên gian lận: cờ bất thường chỉ là gợi ý để người duyệt xem lại.\n\n"
            f"DỮ KIỆN:\n{wrap_untrusted(facts_text(result))}\n\n"
            + (f"HỘI THOẠI TRƯỚC:\n{turns}\n\n" if turns else "")
            + f"HR hỏi: {question.strip()[:MAX_QUESTION]}\nTrợ lý:")


def answer_stream(result: Dict[str, Any], question: str, history: List[Dict[str, str]]) -> Iterator[Dict[str, Any]]:
    """{"text": phần đã viết (cộng dồn)} rồi {"final": {"text", "source", "seconds"}}; LLM lỗi -> final có note."""
    from llm_client import generate_stream

    if (direct := direct_best(result, question)):
        yield {"final": {"text": direct, "source": "facts", "note": "", "seconds": 0.0}}
        return
    payload = {"model": CHAT_MODEL, "prompt": build_prompt(result, question, history),
               "options": {"temperature": 0.2, "num_ctx": 4096, "num_predict": 320}}
    if CHAT_MODEL.startswith("qwen3"):
        payload["think"] = False
    t0, text = time.perf_counter(), ""
    try:
        for piece in generate_stream(payload, _TIMEOUT):
            text += piece
            yield {"text": text.lstrip()}
    except Exception as e:
        yield {"final": {"text": "", "source": "error", "note": f"LLM lỗi ({type(e).__name__})",
                         "seconds": round(time.perf_counter() - t0, 1)}}
        return
    text, sec = text.strip(), round(time.perf_counter() - t0, 1)
    if not usable(text, len(result.get("jobs") or [])):  # 3B hay lặp lại cảnh báo bảo mật thay vì trả lời câu ngoài dữ kiện
        yield {"final": {"text": NO_ANSWER, "source": "template", "note": "câu trả lời của mô hình không dùng được", "seconds": sec}}
        return
    yield {"final": {"text": text, "source": "llm", "note": "", "seconds": sec}}
