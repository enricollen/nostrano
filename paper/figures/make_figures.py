"""Figures of the Nostrano preprint.

Run from the repository root:

    uv run --no-project --with matplotlib python paper/figures/make_figures.py

Writes paper/figures/pipeline.pdf and paper/figures/rerankers.pdf. The reranker numbers are read
from results/reranker/rapporto.md, the report that also produces the tables of the paper.
"""

from __future__ import annotations

import re
from pathlib import Path

import matplotlib

matplotlib.use("pdf")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 7.5,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "pdf.fonttype": 42,
})

INK = "#1b2c25"
MUTED = "#6b7a70"
FOREST = "#244538"
COPPER = "#a44025"
DATA_FILL = "#f4f1e6"
LLM_FILL = "#f6e2d8"
RANK_FILL = "#dde8e0"


# --------------------------------------------------------------------------- pipeline

def box(ax, x, y, w, h, title, body, fill):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                linewidth=0.6, edgecolor=INK, facecolor=fill))
    ax.text(x + w / 2, y + h - 0.13, title, ha="center", va="top", fontsize=7.2, fontweight="bold", color=INK)
    ax.text(x + w / 2, y + h - 0.40, body, ha="center", va="top", fontsize=6.0, color=INK, linespacing=1.25)


def arrow(ax, points):
    xs, ys = zip(*points)
    ax.plot(xs[:-1], ys[:-1], color=INK, linewidth=0.7, solid_capstyle="butt")
    ax.annotate("", xy=points[-1], xytext=points[-2],
                arrowprops=dict(arrowstyle="-|>", color=INK, linewidth=0.7, mutation_scale=7, shrinkA=0, shrinkB=0))


def pipeline():
    fig, ax = plt.subplots(figsize=(6.3, 3.55))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 5.65)
    ax.axis("off")

    w, h, gap = 2.3, 1.12, 0.25
    xs = [0.02 + i * (w + gap) for i in range(4)]
    y1, y2, y3 = 4.45, 2.6, 0.15

    row1 = [
        ("Sources", "Italian Wikipedia\nNormattiva (legislation)\nnative Italian text", DATA_FILL),
        ("Corpus", "33,617 passages\n120–350 words each\nno benchmark documents", DATA_FILL),
        ("Generation", "Qwen 3.8 27B, local\nA and B per passage\nC per passage pair", LLM_FILL),
        ("Filters", "faithfulness (LLM judge)\nretrievability, copying\nduplicates: 72,231 kept", LLM_FILL),
    ]
    row2 = [
        ("Hybrid search", "BM25 and\nQwen3-Embedding-8B\nfused, top 100", RANK_FILL),
        ("First stage", "bge-reranker-v2-m3\norders the positive\nand the top 50", RANK_FILL),
        ("Teacher", "Nemotron-3.5-Rerank-8B\nscores the positive\nand the top 15", RANK_FILL),
        ("Negatives", "drop if logit ≥ pos. − 0.5\nkeep the 10 hardest\nLLM relabel if < 5 left", LLM_FILL),
    ]
    for x, (title, body, fill) in zip(xs, row1):
        box(ax, x, y1, w, h, title, body, fill)
    for x, (title, body, fill) in zip(xs, row2):
        box(ax, x, y2, w, h, title, body, fill)
    for i in range(3):
        arrow(ax, [(xs[i] + w, y1 + h / 2), (xs[i + 1], y1 + h / 2)])
        arrow(ax, [(xs[i] + w, y2 + h / 2), (xs[i + 1], y2 + h / 2)])
    # from the filters down to the hybrid search
    mid = (y1 + y2 + h) / 2
    arrow(ax, [(xs[3] + w / 2, y1), (xs[3] + w / 2, mid), (xs[0] + w / 2, mid), (xs[0] + w / 2, y2 + h)])

    # outputs
    ow, oh, ogap = 1.88, 1.42, 0.15
    outs = [
        ("A  retrieval", "59,815 queries\n10 negatives each\nteacher logits"),
        ("B  reasoning", "12,371 queries\none logical step\nexplanation, answer"),
        ("C  conversations", "7,571 dialogues\n3 turns, full rewrites\nper-turn signals"),
        ("D  decisions", "9,996 queries\nrelevance 0–3\n“contains the answer”"),
        ("Splits", "by document\nLLM-reviewed test\n(another family)"),
    ]
    oxs = [0.02 + i * (ow + ogap) for i in range(5)]
    for i, (x, (title, body)) in enumerate(zip(oxs, outs)):
        fill = DATA_FILL if i < 4 else "#ffffff"
        ax.add_patch(FancyBboxPatch((x, y3), ow, oh, boxstyle="round,pad=0.02,rounding_size=0.08",
                                    linewidth=0.6 if i < 4 else 0.6, edgecolor=FOREST if i < 4 else INK,
                                    facecolor=fill, linestyle="-" if i < 4 else (0, (3, 2))))
        ax.text(x + ow / 2, y3 + oh - 0.15, title, ha="center", va="top", fontsize=7.2, fontweight="bold",
                color=FOREST if i < 4 else INK)
        ax.text(x + ow / 2, y3 + oh - 0.46, body, ha="center", va="top", fontsize=6.0, color=INK, linespacing=1.25)
    mid2 = (y2 + y3 + oh) / 2
    ax.plot([xs[3] + w / 2, xs[3] + w / 2], [y2, mid2], color=INK, linewidth=0.7)
    ax.plot([oxs[0] + ow / 2, xs[3] + w / 2], [mid2, mid2], color=INK, linewidth=0.7)
    for x in oxs[:4]:
        ax.annotate("", xy=(x + ow / 2, y3 + oh + 0.02), xytext=(x + ow / 2, mid2),
                    arrowprops=dict(arrowstyle="-|>", color=INK, linewidth=0.7, mutation_scale=7,
                                    shrinkA=0, shrinkB=0))
    ax.annotate("", xy=(oxs[4], y3 + oh / 2), xytext=(oxs[3] + ow, y3 + oh / 2),
                arrowprops=dict(arrowstyle="-|>", color=INK, linewidth=0.7, mutation_scale=7, shrinkA=0, shrinkB=0))

    fig.savefig(OUT / "pipeline.pdf", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


# --------------------------------------------------------------------------- rerankers

NAMES = {
    "setaccio-v2": "Setaccio (ours)",
    "horizon-multilingual-base": "Horizon base",
    "horizon-multilingual-small": "Horizon small",
    "bge-reranker-v2-m3": "bge-reranker-v2-m3",
    "bge-reranker-v2-m3-italian": None,  # same position as bge-reranker-v2-m3
    "jina-reranker-v3": "jina-reranker-v3",
    "qwen3-reranker-0.6b": "Qwen3-Reranker-0.6B",
    "mxbai-rerank-base-v2": "mxbai-base-v2",
    "bge-reranker-large": "bge-reranker-large",
    "bert-multilingual-msmarco": "mBERT-msmarco",
    "gte-multilingual-reranker": "gte-multilingual",
    "jina-reranker-v2-multilingual": "jina-v2",
    "mmarco-mMiniLMv2-L12": "mMiniLM / osiria",
    "osiria-minilm-l12-italian": None,
    "vincolle-bert-italian": "vincolle BERT-it",
    "modernbert-it-lighton": "control (LightOn data)",
    "nemotron-3.5-rerank-1b": "Nemotron-3.5-Rerank-1B",
    "llama-nemotron-rerank-1b-v2": "llama-nemotron-1b-v2",
    "zerank-1-small": "zerank-1-small",
    "mxbai-rerank-large-v2": "mxbai-large-v2",
    "kalm-reranker-nano-r2": "KaLM-Nano-R2",
}
# label offsets in points (dx, dy) and horizontal alignment, to keep labels apart
OFFSETS = {
    "setaccio-v2": (-6, 6, "right"),
    "horizon-multilingual-base": (6, 6, "left"),
    "horizon-multilingual-small": (-5, -6, "right"),
    "bge-reranker-v2-m3": (-6, 6, "right"),
    "jina-reranker-v3": (0, -9, "center"),
    "qwen3-reranker-0.6b": (5, -2, "left"),
    "mxbai-rerank-base-v2": (5, -6, "left"),
    "bge-reranker-large": (5, -2, "left"),
    "bert-multilingual-msmarco": (-5, 3, "right"),
    "gte-multilingual-reranker": (4, -8, "left"),
    "jina-reranker-v2-multilingual": (-5, -7, "right"),
    "mmarco-mMiniLMv2-L12": (4, 7, "left"),
    "vincolle-bert-italian": (5, -2, "left"),
    "modernbert-it-lighton": (5, -4, "left"),
}


def marker(params):
    """Marker area grows with the square root of the parameter count."""
    return min(55.0, max(9.0, params ** 0.5 * 1.5))


def reranker_rows():
    rows = {}
    for line in (ROOT / "results/reranker/rapporto.md").read_text(encoding="utf-8").splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) != 14 or not re.fullmatch(r"\d+", cells[3] or ""):
            continue
        name = cells[0].strip("*")
        rows[name] = {"params": int(cells[3]), "cpu": float(cells[5]) if cells[5] else None,
                      "public": float(cells[12])}
    return rows


def rerankers():
    rows = reranker_rows()
    cpu = {k: v for k, v in rows.items() if v["cpu"] is not None and k in NAMES and k != "setaccio-v1"}
    large = {k: v for k, v in rows.items() if v["cpu"] is None and k in NAMES}

    fig, (ax, side) = plt.subplots(1, 2, figsize=(6.3, 3.0), sharey=True,
                                   gridspec_kw={"width_ratios": [4.6, 1.0], "wspace": 0.05})
    ax.set_xscale("log")
    ax.set_xlim(1.2, 140)
    ax.set_ylim(0.55, 0.745)
    ax.set_xticks([2, 5, 10, 20, 50, 100])
    ax.set_xticklabels(["2", "5", "10", "20", "50", "100"])
    ax.minorticks_off()
    ax.set_xlabel("CPU seconds to rerank 50 candidates (log scale, lower is better)")
    ax.set_ylabel("Mean nDCG@10, four public Italian benchmarks")
    ax.grid(True, color="#e3e1d6", linewidth=0.5)
    ax.set_axisbelow(True)

    # frontier: best quality reachable at each CPU budget
    pts = sorted((v["cpu"], v["public"]) for v in cpu.values())
    frontier, best = [], -1.0
    for x, y in pts:
        if y > best:
            frontier.append((x, y))
            best = y
    fx, fy = [], []
    for i, (x, y) in enumerate(frontier):
        if i:
            fx.append(x)
            fy.append(frontier[i - 1][1])
        fx.append(x)
        fy.append(y)
    fx.append(ax.get_xlim()[1])
    fy.append(fy[-1])
    ax.plot(fx, fy, color=MUTED, linewidth=0.7, linestyle=(0, (3, 2)), zorder=1)

    for key, v in cpu.items():
        ours, control = key == "setaccio-v2", key == "modernbert-it-lighton"
        size = marker(v["params"])
        ax.scatter(v["cpu"], v["public"], s=size * (1.4 if ours else 1.0), zorder=4 if ours else 3,
                   color=COPPER if ours else ("white" if control else FOREST),
                   edgecolor=COPPER if ours else FOREST, linewidth=0.7)
        if NAMES.get(key):
            dx, dy, ha = OFFSETS.get(key, (5, 0, "left"))
            ax.annotate(NAMES[key], (v["cpu"], v["public"]), xytext=(dx, dy), textcoords="offset points",
                        ha=ha, va="center", fontsize=6.6 if not ours else 7.4,
                        color=COPPER if ours else INK, fontweight="bold" if ours else "normal")

    side.set_xlim(0, 1)
    side.set_xticks([])
    side.set_xlabel("> 650M parameters,\nnot timed on CPU", fontsize=6.6)
    side.grid(True, axis="y", color="#e3e1d6", linewidth=0.5)
    side.set_axisbelow(True)
    side.tick_params(axis="y", length=0)
    for key, v in sorted(large.items(), key=lambda kv: -kv[1]["public"]):
        side.scatter(0.12, v["public"], s=marker(v["params"]), color=FOREST,
                     edgecolor=FOREST, linewidth=0.7, zorder=3)
        dy = {"nemotron-3.5-rerank-1b": 2.0, "llama-nemotron-rerank-1b-v2": 1.5, "zerank-1-small": -2.5}.get(key, 0)
        side.annotate(f"{NAMES[key]}", (0.12, v["public"]), xytext=(6, dy), textcoords="offset points",
                      ha="left", va="center", fontsize=5.9, color=INK)

    fig.savefig(OUT / "rerankers.pdf", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


if __name__ == "__main__":
    pipeline()
    rerankers()
