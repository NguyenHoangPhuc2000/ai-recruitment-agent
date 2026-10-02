"""
tokenizer_utils.py
====================
Khoi tao tokenizer cua mo hinh embedding BAAI/bge-m3.
Tach rieng ra file nay vi day la phan phu thuoc mang/HuggingFace Hub,
de neu can thay doi model sau nay (vi du sang mot bien the bge khac)
thi chi can sua 1 file duy nhat.
"""

from config import MODEL_NAME


def load_bge_m3_tokenizer():
    """
    Tai tokenizer chinh xac cua BAAI/bge-m3 tu thu vien transformers.
    Dung AutoTokenizer.from_pretrained de dam bao anh xa 1:1 voi mo hinh
    embedding HuggingFaceEmbeddings(model_name="BAAI/bge-m3") duoc dung
    o buoc chunking/embedding phia sau.

    Tokenizer nay dung tu dien XLM-RoBERTa da ngon ngu (multilingual),
    ho tro do dai ngu canh toi da 8192 token.
    """
    try:
        from transformers import AutoTokenizer
    except ImportError as exc:
        raise ImportError(
            "Chua cai transformers. Chay: pip install transformers torch"
        ) from exc

    print(f"[INFO] Dang tai tokenizer cho model '{MODEL_NAME}' ...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    print("[INFO] Tai tokenizer thanh cong.")
    return tokenizer
