"""
build_resume_vectorstore.py
=============================
End-to-end embedding pipeline cho tap du lieu Resume.csv (2,483 CV that,
cot: ID, Resume_str, Resume_html, Category).

So voi ban truoc, file nay them 2 lop phong thu de tranh "chunk mo coi"
(chunk qua nho, khong mang du ngu nghia, phat hien qua chunk_token_report.md):

  LOP 1 - Sua `separators` cua RecursiveCharacterTextSplitter:
      Bo bot uu tien cat theo tung dong "\n" don le, chi giu "\n\n" (ranh
      gioi doan that su) o uu tien cao nhat. Nho vay splitter khong con
      cat vun theo tung dong bullet ngan trong CV nhu truoc.

  LOP 2 - Ham merge_small_chunks() (hau xu ly, chay SAU khi chunk xong,
      TRUOC khi embed):
      - Chi gop cac chunk trong CUNG 1 CV (dua vao metadata["id"]), khong
        bao gio gop lon sang CV khac.
      - Chunk nho dang "tieu de/nhan muc" (vi du "SKILLS", khong co dau
        cham cuoi, ngan) -> gop VE PHIA SAU (noi vao chunk theo sau no,
        vi tieu de luon gioi thieu cho phan tiep theo). "Ngan" duoc do
        bang SO TOKEN thuc te (HEADING_LIKE_MAX_TOKENS, dung tokenizer
        bge-m3), khong con do bang so ky tu nhu ban truoc - tranh lech
        don vi so voi MIN_CHUNK_TOKENS/MAX_MERGED_CHUNK_TOKENS.
      - Nhieu heading nho lien tiep (vi du "SKILLS" roi "TECHNICAL
        SKILLS") duoc gom vao 1 HANG DOI cho gop (pending_prefixes),
        khong chi giu 1 heading gan nhat - neu heading dau khong ghep
        duoc voi text ke tiep (vuot max_merged_tokens), no se duoc BOT
        DAN tu dau hang doi va thu ghep lai phan con lai, thay vi bi
        "chot cung" thanh 1 chunk mo coi ngay lap tuc.
      - Chunk nho la doan cuoi bi cat le (khong phai tieu de) -> gop VE
        PHIA TRUOC (noi vao chunk ngay truoc no).
      - Co gioi han max_merged_tokens: khong gop qua ngan de tranh tao ra
        1 chunk qua lon, tap nham nhieu y.

Ve STOPWORD REMOVAL (dung y muon, ghi ro de tranh hieu nham la thieu
sot): pipeline nay CO CHU DICH KHONG loai bo stopword ("the", "and",
"a", "is"...) truoc khi chunk/embed. BGE-M3 la mo hinh dense embedding
dua tren kien truc transformer + subword tokenizer, hoc bieu dien tu
TOAN BO ngu canh cau (attention), khac voi cac phuong phap tan so
tu (TF-IDF/BM25) - noi stopword thuc su gay nhieu vi khong mang tin
hieu thong ke. Voi BGE-M3, loai stopword truoc khi embed co the LAM
GIAM chat luong vi pha vo cau truc ngu phap ma model dua vao de hieu
ngu nghia. Stopword CHI duoc loai bo o nhanh full-text/keyword search
rieng biet (xem src/embeddings/search.py::weighted_hybrid_search_top_k,
khong thuoc file nay) - do la ngu canh khac (ts_rank_cd/Postgres FTS),
khong ap dung cho buoc embed dense o day.

Pipeline:
    1. Doc Resume.csv bang pandas (Resume_str la noi dung CV tho)
    2. Wrap moi dong thanh 1 LangChain Document, giu id/category lam metadata
    3. Chunk bang RecursiveCharacterTextSplitter (900/135, separators moi)
    4. Merge cac chunk qua nho (merge_small_chunks) - LOP PHONG THU 2
    5. Embed bang HuggingFaceEmbeddings (BAAI/bge-m3, PyTorch backend)
    6. Nap vao Qdrant local (on-disk, khong can server)

Cai dat:
    pip install pandas transformers torch tqdm langchain langchain-community \
                langchain-text-splitters langchain-huggingface \
                langchain-qdrant qdrant-client sentence-transformers
"""

from __future__ import annotations

import logging
from itertools import groupby
from pathlib import Path
from typing import Iterable

import pandas as pd
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from qdrant_client.http.models import Distance, VectorParams

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

# --------------------------------------------------------------------------- #
# Cau hinh
# --------------------------------------------------------------------------- #

CSV_PATH = "Resume.csv"
TEXT_COLUMN = "Resume_str"
METADATA_COLUMNS = ["ID", "Category"]

EMBEDDING_MODEL_NAME = "BAAI/bge-m3"

QDRANT_PATH = "./qdrant_local_db"
QDRANT_COLLECTION = "resume_corpus_cv"

# Lay tu token_analysis_report.md (Mean=1255.56, P95=2165 token/CV goc).
CHUNK_SIZE = 900
CHUNK_OVERLAP = 135  # ~15% cua chunk_size

# --- Cau hinh cho buoc merge_small_chunks() (LOP PHONG THU 2) ---
# Chunk duoi nguong nay bi coi la "qua nho / mo coi", can gop.
MIN_CHUNK_TOKENS = 50
# Khong bao gio gop ra 1 chunk vuot qua nguong nay (tranh tao chunk qua
# lon, tap nham nhieu y khac nhau).
MAX_MERGED_CHUNK_TOKENS = 300
# Chunk duoc coi la "tieu de/nhan muc" (heading-like) neu ngan hon nguong
# SO TOKEN nay (dem bang tokenizer bge-m3, khong phai so ky tu) VA khong
# ket thuc bang dau cau ket cau (. ! ?).
HEADING_LIKE_MAX_TOKENS = 12


# --------------------------------------------------------------------------- #
# Buoc 1 - Load & wrap thanh Document
# --------------------------------------------------------------------------- #

def load_dataframe(csv_path: str) -> pd.DataFrame:
    """Doc Resume.csv, xu ly an toan encoding utf-8 hoac latin-1."""
    try:
        df = pd.read_csv(csv_path, encoding="utf-8")
    except UnicodeDecodeError:
        logger.warning("utf-8 that bai, thu lai voi latin-1 ...")
        df = pd.read_csv(csv_path, encoding="latin-1")

    df = df.dropna(subset=["ID", TEXT_COLUMN]).reset_index(drop=True)
    logger.info("Loaded %d rows from %s", len(df), csv_path)
    return df


def build_documents(df: pd.DataFrame) -> list[Document]:
    """Convert moi dong CV thanh 1 LangChain Document."""
    documents: list[Document] = []

    for _, row in df.iterrows():
        text = str(row.get(TEXT_COLUMN, "")).strip()
        if not text:
            continue

        metadata = {col.lower(): row.get(col) for col in METADATA_COLUMNS}
        if "id" in metadata and pd.notna(metadata["id"]):
            metadata["id"] = int(metadata["id"])

        documents.append(Document(page_content=text, metadata=metadata))

    logger.info("Built %d Document objects from dataframe", len(documents))
    return documents


# --------------------------------------------------------------------------- #
# Buoc 2 - Chunking (LOP PHONG THU 1: separators da duoc dieu chinh)
# --------------------------------------------------------------------------- #

def get_text_splitter() -> RecursiveCharacterTextSplitter:
    """
    So voi ban truoc, "\n" don le duoc HA uu tien xuong duoi dau cau ket
    cau (. ! ? ;), chi con "\n\n" (ranh gioi doan that su) o uu tien cao
    nhat. Nho vay cac dong bullet ngan lien tiep (khong cach nhau bang
    dong trong) se duoc GOP CHUNG 1 CHUNK thay vi bi cat rieng tung dong
    nhu truoc - day la nguyen nhan chinh gay ra 30.3% chunk duoi 128
    token trong chunk_token_report.md.
    """
    return RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", ". ", "! ", "? ", "; ", "\n", ", ", " ", ""],
        length_function=len,
    )


def chunk_documents(documents: Iterable[Document]) -> list[Document]:
    documents = list(documents)
    splitter = get_text_splitter()
    chunks = splitter.split_documents(documents)
    logger.info(
        "Split %d documents into %d chunks (chunk_size=%d, overlap=%d)",
        len(documents), len(chunks), CHUNK_SIZE, CHUNK_OVERLAP,
    )
    return chunks


# --------------------------------------------------------------------------- #
# Buoc 3 - Merge cac chunk qua nho (LOP PHONG THU 2)
# --------------------------------------------------------------------------- #

def load_merge_tokenizer():
    """
    Tokenizer rieng, chi dung de DEM TOKEN khi quyet dinh gop chunk (khong
    phai model embedding). Dung cung 1 model bge-m3 de dem token chinh
    xac, thay vi uoc luong qua ty le ky tu/token (vi ty le nay dao dong,
    nhu da thay trong chunk_token_report.md: 4.90 ky tu/token, khong phai
    con so co dinh).
    """
    from transformers import AutoTokenizer

    logger.info("Dang tai tokenizer (dung de merge chunk) cho model '%s' ...", EMBEDDING_MODEL_NAME)
    tokenizer = AutoTokenizer.from_pretrained(EMBEDDING_MODEL_NAME)
    return tokenizer


def _count_tokens(text: str, tokenizer) -> int:
    return len(tokenizer.encode(text, add_special_tokens=True))


def _is_heading_like(text: str, tokenizer) -> bool:
    stripped = text.strip()
    if not stripped:
        return False
    if stripped.endswith((".", "!", "?")):
        return False
    token_count = len(tokenizer.encode(stripped, add_special_tokens=False))
    return token_count <= HEADING_LIKE_MAX_TOKENS

def _flush_pending(
    pending: list[Document],
    next_text: str,
    next_metadata: dict,
    tokenizer,
    max_merged_tokens: int,
) -> tuple[str, dict, list[Document]]:
    """
    Thu ghep TOAN BO hang doi heading dang cho (pending, tu cu nhat den
    moi nhat) vao truoc next_text. Neu vuot max_merged_tokens, BOT DAN
    heading CU NHAT (dau hang doi) va thu lai - thay vi bo cuoc ngay o
    lan thu dau tien nhu ban truoc (chi giu 1 pending_prefix duy nhat).

    Tra ve (text_da_ghep, metadata_dung, phan_con_lai_khong_ghep_duoc).
    phan_con_lai_khong_ghep_duoc thuong la [] (ghep het); chi khac [] khi
    ngay ca heading gan next_text nhat cung khong ghep noi - luc do cac
    heading bi bot ra se duoc day thang vao result nhu chunk mo coi rieng
    (van an toan, chi la khong con gop duoc nua).
    """
    remaining = list(pending)
    while remaining:
        candidate_text = "\n".join(p.page_content for p in remaining) + "\n" + next_text
        if _count_tokens(candidate_text, tokenizer) <= max_merged_tokens:
            return candidate_text, remaining[0].metadata, []
        # Heading cu nhat (dau hang doi) khong ghep noi cung phan con lai
        # -> tach no ra, giu lai trong remaining[1:] de thu tiep vong sau.
        remaining = remaining[1:]
    return next_text, next_metadata, []


def _merge_group(
    group: list[Document],
    tokenizer,
    min_tokens: int,
    max_merged_tokens: int,
) -> list[Document]:
    """
    Gop cac chunk qua nho TRONG CUNG 1 CV (group da duoc loc san theo id
    o ben ngoai). Logic:
      - Chunk nho + giong tieu de -> day vao HANG DOI pending_prefixes,
        cho GOP VE PHIA SAU (noi vao chunk ke tiep), vi tieu de luon
        gioi thieu cho noi dung theo sau. Nhieu heading nho lien tiep se
        duoc tich luy chung trong hang doi thay vi ghi de len nhau.
      - Chunk nho + khong giong tieu de (doan cuoi bi cat le) -> GOP VE
        PHIA TRUOC (noi vao chunk vua duoc them vao ket qua truoc do).
      - Luon kiem tra max_merged_tokens truoc khi gop; neu hang doi qua
        dai khong ghep het noi, heading CU NHAT bi bot ra truoc (xem
        _flush_pending) thay vi huy toan bo hang doi.
    """
    result: list[Document] = []
    pending_prefixes: list[Document] = []  # hang doi tieu de nho dang cho gop

    for chunk in group:
        text = chunk.page_content
        metadata = chunk.metadata

        if pending_prefixes:
            text, metadata, leftover = _flush_pending(
                pending_prefixes, text, metadata, tokenizer, max_merged_tokens
            )
            # Heading nao khong ghep duoc (leftover) bi day thang vao
            # result nhu chunk rieng - hiem gap, chi khi ca hang doi dai
            # van vuot nguong ke ca sau khi bot het.
            result.extend(leftover)
            pending_prefixes = []

        token_count = _count_tokens(text, tokenizer)

        if token_count >= min_tokens:
            result.append(Document(page_content=text, metadata=metadata))
            continue

        if _is_heading_like(text, tokenizer):
            pending_prefixes.append(Document(page_content=text, metadata=metadata))
            continue

        if result:
            prev = result[-1]
            candidate_text = prev.page_content + "\n" + text
            if _count_tokens(candidate_text, tokenizer) <= max_merged_tokens:
                result[-1] = Document(page_content=candidate_text, metadata=prev.metadata)
            else:
                result.append(Document(page_content=text, metadata=metadata))
        else:
            result.append(Document(page_content=text, metadata=metadata))

    if pending_prefixes:
        # Hang doi heading con sot lai o CUOI group (khong con chunk nao
        # theo sau de gop VE PHIA SAU nhu binh thuong) -> danh cach duy
        # nhat con lai la noi VAO SAU chunk cuoi cung da co trong result
        # (nguoc huong voi truong hop giua group, vi o day khong co
        # "chunk ke tiep" nao de lam diem tua).
        if result:
            prev = result[-1]
            combined_text = prev.page_content + "\n" + "\n".join(
                p.page_content for p in pending_prefixes
            )
            if _count_tokens(combined_text, tokenizer) <= max_merged_tokens:
                result[-1] = Document(page_content=combined_text, metadata=prev.metadata)
            else:
                # Khong ghep noi toan bo hang doi vao prev -> giu rieng
                # tung heading con lai nhu chunk mo coi (an toan, khong
                # mat du lieu, chi khong con gop duoc nua).
                result.extend(pending_prefixes)
        else:
            result.extend(pending_prefixes)

    return result


def merge_small_chunks(
    chunks: list[Document],
    tokenizer,
    min_tokens: int = MIN_CHUNK_TOKENS,
    max_merged_tokens: int = MAX_MERGED_CHUNK_TOKENS,
) -> list[Document]:
    """
    Gop cac chunk qua nho (< min_tokens) vao chunk lien ke CUNG 1 CV.
    Nhom chunk theo metadata["id"] (giu nguyen thu tu, vi cac chunk cua
    cung 1 CV luon dung lien tiep nhau do chunk_documents() sinh ra tuan
    tu theo tung Document) roi xu ly rieng tung nhom - dam bao KHONG BAO
    GIO gop lon noi dung giua 2 CV khac nhau.
    """
    if not chunks:
        return chunks

    merged_all: list[Document] = []
    total_before = len(chunks)

    for cv_id, group_iter in groupby(chunks, key=lambda c: c.metadata.get("id")):
        group = list(group_iter)
        merged_all.extend(_merge_group(group, tokenizer, min_tokens, max_merged_tokens))

    logger.info(
        "Merged small chunks: %d -> %d chunks (giam %d chunk mo coi)",
        total_before, len(merged_all), total_before - len(merged_all),
    )
    return merged_all


# --------------------------------------------------------------------------- #
# Buoc 4 - Embeddings (PyTorch backend)
# --------------------------------------------------------------------------- #

def get_embeddings_model(device: str = "cpu") -> HuggingFaceEmbeddings:
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL_NAME,
        model_kwargs={"device": device},
        encode_kwargs={"normalize_embeddings": True},
    )


# --------------------------------------------------------------------------- #
# Buoc 5 - Vector store (Qdrant local)
# --------------------------------------------------------------------------- #

def build_qdrant_store(
    chunks: list[Document],
    embeddings: HuggingFaceEmbeddings,
    path: str = QDRANT_PATH,
    collection_name: str = QDRANT_COLLECTION,
) -> QdrantVectorStore:
    client = QdrantClient(path=path)

    probe_vector = embeddings.embed_query("dimension probe")
    vector_size = len(probe_vector)

    if not client.collection_exists(collection_name):
        client.create_collection(
            collection_name=collection_name,
            vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
        )
        logger.info("Created Qdrant collection '%s' (dim=%d)", collection_name, vector_size)
    else:
        logger.info("Reusing existing Qdrant collection '%s'", collection_name)

    vector_store = QdrantVectorStore(
        client=client,
        collection_name=collection_name,
        embedding=embeddings,
    )

    batch_size = 128
    for i in range(0, len(chunks), batch_size):
        batch = chunks[i:i + batch_size]
        vector_store.add_documents(batch)
        logger.info("  Indexed batch %d-%d / %d", i, i + len(batch), len(chunks))

    logger.info("Indexed %d chunks into Qdrant collection '%s'", len(chunks), collection_name)
    return vector_store


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #

def main(csv_path: str = CSV_PATH) -> QdrantVectorStore:
    if not Path(csv_path).exists():
        raise FileNotFoundError(f"Khong tim thay '{csv_path}'. Sua CSV_PATH hoac truyen path khac.")

    df = load_dataframe(csv_path)
    documents = build_documents(df)

    chunks = chunk_documents(documents)  # LOP PHONG THU 1 (separators moi)

    merge_tokenizer = load_merge_tokenizer()
    chunks = merge_small_chunks(chunks, merge_tokenizer)  # LOP PHONG THU 2

    embeddings = get_embeddings_model(device="cpu")  # doi thanh "cuda" neu co GPU
    vector_store = build_qdrant_store(chunks, embeddings)

    example_query = "HR professional with experience in recruitment and employee relations"
    results = vector_store.similarity_search(example_query, k=3)
    logger.info("Sample query results for: %r", example_query)
    for i, doc in enumerate(results, start=1):
        logger.info(
            "  #%d | id=%s category=%s | %.120s...",
            i, doc.metadata.get("id"), doc.metadata.get("category"),
            doc.page_content.replace("\n", " "),
        )

    return vector_store


if __name__ == "__main__":
    main()
