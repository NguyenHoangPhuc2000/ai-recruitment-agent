"""
text_cleaning.py
==================
Ham tien xu ly (lam sach) van ban CV truoc khi tokenize.
Tach rieng ra file nay de de test / thay doi logic lam sach
ma khong dung cham den phan tokenizer hay thong ke.
"""

import re

import pandas as pd

# Ky tu rac thuong gap do loi OCR / font bi loi khi export tu PDF/Word.
# Giu lai: chu (bao gom tieng Viet co dau), so, va cac dau cau can thiet
# cho ngu nghia CV: . , ; : - – — • ( ) / & % $ # @ + * ' " ! ?
_JUNK_CHAR_PATTERN = re.compile(r"[^\x09\x0A\x0D\x20-\x7EÀ-ỹ.,;:\-–—•()/&%$#@+*'\"!?\n]")
_MULTI_WHITESPACE_PATTERN = re.compile(r"[ \t]+")
_MULTI_NEWLINE_PATTERN = re.compile(r"\n{2,}")


def clean_text(text: str) -> str:
    """
    Lam sach mot chuoi van ban CV:
      - Xu ly an toan gia tri None/NaN -> tra ve chuoi rong
      - Loai bo ky tu dac biet/nhi phan/rac
      - Chuan hoa khoang trang: nhieu dau cach/tab lien tiep -> 1 dau cach;
        nhieu dong trong lien tiep (\\n\\n+) -> 1 dong trong
      - Xoa khoang trang o dau/cuoi chuoi (ca tung dong)

    An toan voi gia tri NaN/None trong cot van ban (tra ve "" thay vi loi).
    """
    if text is None or (isinstance(text, float) and pd.isna(text)):
        return ""

    text = str(text)

    text = _JUNK_CHAR_PATTERN.sub(" ", text)
    text = _MULTI_NEWLINE_PATTERN.sub("\n\n", text)
    text = _MULTI_WHITESPACE_PATTERN.sub(" ", text)

    lines = [line.strip() for line in text.split("\n")]
    text = "\n".join(lines).strip()

    return text
