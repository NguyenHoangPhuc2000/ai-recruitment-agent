"""
check_cv_length.py
--------------------
Kiem tra do dai thuc te (so ky tu + so token uoc luong qua tokenizer cua
BGE-M3) cua cac CV that, so sanh voi SEMANTIC_MAX_SEQ_LENGTH dang dung
(real_config.py). Neu nhieu CV bi vuot qua max_seq_length, nghia la BGE-M3
dang CAT (truncate) mat phan cuoi CV khi encode -> anh huong chat luong
Semantic baseline.

Cach dung:
    python check_cv_length.py --cv-sample-size 100
"""

from __future__ import annotations

import argparse

import real_config as rconfig
from real_data_loader import load_real_cvs


def main():
    parser = argparse.ArgumentParser(description="Kiem tra do dai CV that so voi max_seq_length")
    parser.add_argument("--cv-sample-size", type=int, default=100)
    parser.add_argument("--seed", type=int, default=rconfig.RANDOM_SEED)
    args = parser.parse_args()

    cvs = load_real_cvs(sample_size=args.cv_sample_size, seed=args.seed)

    print(f"\nSEMANTIC_MAX_SEQ_LENGTH dang dung (real_config.py): {rconfig.SEMANTIC_MAX_SEQ_LENGTH} token\n")

    # Dung tokenizer that cua BGE-M3 de dem token chinh xac (khong phai uoc
    # luong theo ky tu/4 - se sai lech dang ke voi text tieng Anh + ky hieu).
    try:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(rconfig.SEMANTIC_MODEL_NAME)
        use_real_tokenizer = True
    except Exception as e:
        print(f"[Canh bao] Khong tai duoc tokenizer that ({e}). "
              f"Dung uoc luong tho: 1 token ~ 4 ky tu.\n")
        tokenizer = None
        use_real_tokenizer = False

    results = []
    for cv in cvs:
        char_len = len(cv.text)
        if use_real_tokenizer:
            token_len = len(tokenizer.encode(cv.text, add_special_tokens=True))
        else:
            token_len = char_len // 4
        results.append((cv.pdf_path.name, cv.category, char_len, token_len))

    results.sort(key=lambda r: -r[3])

    max_len = rconfig.SEMANTIC_MAX_SEQ_LENGTH
    over_limit = [r for r in results if r[3] > max_len]

    print(f"{'='*90}")
    print(f"TOP 15 CV DAI NHAT (token uoc tinh {'(that, qua tokenizer BGE-M3)' if use_real_tokenizer else '(uoc luong tho)'})")
    print(f"{'='*90}")
    print(f"{'File':<45} {'Nganh':<25} {'Ky tu':>8} {'Token':>8} {'Vuot?':>8}")
    for name, cat, char_len, token_len in results[:15]:
        flag = "VUOT!" if token_len > max_len else ""
        print(f"{name:<45} {cat:<25} {char_len:>8} {token_len:>8} {flag:>8}")

    print(f"\n{'='*90}")
    print(f"THONG KE TONG QUAT ({len(results)} CV)")
    print(f"{'='*90}")
    all_tokens = [r[3] for r in results]
    print(f"  Token min / max / trung binh: {min(all_tokens)} / {max(all_tokens)} / {sum(all_tokens)/len(all_tokens):.0f}")
    print(f"  So CV VUOT max_seq_length={max_len}: {len(over_limit)}/{len(results)} "
          f"({100*len(over_limit)/len(results):.0f}%)")
    if over_limit:
        avg_cut = sum(r[3] - max_len for r in over_limit) / len(over_limit)
        print(f"  Trung binh so token bi CAT MAT o cac CV nay: ~{avg_cut:.0f} token/CV")
        print(f"\n  => Neu ty le nay cao, day CHINH LA nguyen nhan Semantic baseline")
        print(f"     bi mat thong tin (phan ky nang/kinh nghiem thuong nam CUOI CV,")
        print(f"     bi cat truoc khi model kip 'doc' toi).")


if __name__ == "__main__":
    main()
