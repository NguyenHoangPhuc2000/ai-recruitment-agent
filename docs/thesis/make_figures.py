"""
make_figures.py
----------------
Vẽ lại các hình kết quả của Task 3 cho khoá luận, đọc thẳng từ file kết quả trong repo.
CHẠY (từ thư mục gốc repo):  python docs/thesis/make_figures.py
ĐẦU RA: docs/thesis/images/fig_quant.png, fig_load.png, fig_notseen.png

Màu: hai ô đầu của bảng màu tham chiếu (xanh #2a78d6, cam #eb6834), đã qua kiểm CVD / tương phản cho nền sáng.
Hình in tĩnh: không có tooltip; mọi số liệu còn nằm trong bảng của chương VI.
"""

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "src" / "agent" / "Eval" / "results"
OUT = Path(__file__).resolve().parent / "images"
BLUE, ORANGE = "#2a78d6", "#eb6834"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"

plt.rcParams.update({
    "font.family": "Arial", "font.size": 8.5, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "savefig.dpi": 300, "savefig.bbox": "tight",
})


def fig_quant():
    q = {r["model"]: r for r in json.loads((RES / "quantization" / "quantization.json").read_text(encoding="utf-8"))}
    q8, q4 = q["cv2job-core-q8"], q["cv2job-core"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.3, 2.3), gridspec_kw={"width_ratios": [1, 1.25]})
    tasks = [("Job skills", "jd"), ("CV reading", "cv")]
    y = range(len(tasks))
    h = 0.36
    for off, r, col, lab in ((-h / 2, q8, ORANGE, "Q8_0"), (h / 2, q4, BLUE, "Q4_K_M (deployed)")):
        vals = [r["tasks"][k]["ms_per_token"] for _, k in tasks]
        a.barh([i + off for i in y], vals, height=h - 0.04, color=col, label=lab)
        for i, v in zip(y, vals):
            a.text(v + 4, i + off, f"{v:.0f}", va="center", color=INK, fontsize=7.5)
    a.set_yticks(list(y), [t for t, _ in tasks])
    a.invert_yaxis()
    a.set_xlabel("ms per generated token (lower is faster)")
    a.set_xlim(0, 240)
    a.legend(loc="lower right", fontsize=7.5)
    a.set_title("(a) Generation speed", loc="left", color=INK, fontsize=9)

    mems = [("File", "file_gb", 1), ("Loaded", "loaded_gb", 1), ("Peak VRAM*", "vram_peak_delta_mb", 1 / 1024)]
    y2 = range(len(mems))
    for off, r, col in ((-h / 2, q8, ORANGE), (h / 2, q4, BLUE)):
        vals = [r[k] * f for _, k, f in mems]
        b.barh([i + off for i in y2], vals, height=h - 0.04, color=col)
        for i, v in zip(y2, vals):
            b.text(v + 0.06, i + off, f"{v:.2f}", va="center", color=INK, fontsize=7.5)
    b.set_yticks(list(y2), [m for m, _, _ in mems])
    b.invert_yaxis()
    b.set_xlabel("GB")
    b.set_xlim(0, 5.4)
    b.set_title("(b) Memory", loc="left", color=INK, fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "fig_quant.png")


def agg(users):
    row = next(r for r in csv.DictReader(open(RES / "load" / f"u{users}_stats.csv", encoding="utf-8")) if r["Name"] == "Aggregated")
    return float(row["50%"]) / 1000, float(row["95%"]) / 1000, float(row["Requests/s"])


def fig_load():
    users = [25, 50, 100, 200, 400]
    data = [agg(u) for u in users]
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.3, 2.4), gridspec_kw={"width_ratios": [1.3, 1]})
    a.plot(users, [d[1] for d in data], color=ORANGE, lw=2, marker="o", ms=4, label="p95")
    a.plot(users, [d[0] for d in data], color=BLUE, lw=2, marker="o", ms=4, label="p50")
    a.axhline(10, color=INK2, lw=0.8)
    a.text(26, 11.5, "10 s", color=INK2, fontsize=7.5)
    a.set_xscale("log")
    a.set_xticks(users, [str(u) for u in users])
    a.minorticks_off()
    a.set_xlabel("Concurrent users")
    a.set_ylabel("Response time (s)")
    a.legend(loc="upper left", fontsize=7.5)
    a.set_title("(a) Latency, all requests", loc="left", color=INK, fontsize=9)

    b.plot(users, [d[2] for d in data], color=BLUE, lw=2, marker="o", ms=4)
    b.set_xscale("log")
    b.set_xticks(users, [str(u) for u in users])
    b.minorticks_off()
    b.set_ylim(0, 40)
    b.set_xlabel("Concurrent users")
    b.set_ylabel("Requests per second")
    b.set_title("(b) Throughput", loc="left", color=INK, fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "fig_load.png")


def fig_notseen():
    k = json.loads((RES / "false_missing" / "false_missing.json").read_text(encoding="utf-8"))["by_kind"]
    merge = {"verbatim": ["verbatim", "vi_verbatim"]}
    names = {"verbatim": "Verbatim", "inflect": "Same word, other form", "abbrev": "Abbreviation",
             "tool": "Tool implies the skill", "crosslang": "English JD, Vietnamese CV",
             "paraphrase": "Concrete task, English", "vi_paraphrase": "Concrete task, Vietnamese"}
    rows = []
    for key, label in names.items():
        parts = merge.get(key, [key])
        n = sum(k[p]["n"] for p in parts)
        miss = sum(k[p]["false_missing"] for p in parts)
        rows.append((label, n - miss, miss))
    assert sum(r[1] + r[2] for r in rows) == 96 and sum(r[2] for r in rows) == 55, rows
    fig, ax = plt.subplots(figsize=(6.3, 2.5))
    y = range(len(rows))
    ax.barh(list(y), [r[1] for r in rows], height=0.6, color=BLUE, label="Found or similar")
    ax.barh(list(y), [r[2] for r in rows], left=[r[1] + (0.25 if r[1] else 0) for r in rows], height=0.6, color=ORANGE,
            label="Reported as not seen")
    for i, r in zip(y, rows):
        ax.text(r[1] + r[2] + 0.6, i, f"{r[2]}/{r[1] + r[2]}", va="center", color=INK, fontsize=7.5)
    ax.set_yticks(list(y), [r[0] for r in rows])
    ax.invert_yaxis()
    ax.set_xlabel("Requirement-sentence pairs (the CV meets the requirement in every pair)")
    ax.set_xlim(0, 28)
    ax.grid(axis="y", visible=False)
    ax.legend(loc="upper right", fontsize=7.5)
    fig.tight_layout()
    fig.savefig(OUT / "fig_notseen.png")


if __name__ == "__main__":
    fig_quant()
    fig_load()
    fig_notseen()
    print("ok")
