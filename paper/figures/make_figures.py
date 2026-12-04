"""Figures of the Nostrano preprint.

Run from the repository root:

    uv run --no-project --with matplotlib python paper/figures/make_figures.py

Writes paper/figures/pipeline.pdf and paper/figures/rerankers.pdf. The reranker numbers are read
from results/reranker/rapporto.md, the report that also produces the tables of the paper.
With --png DIR, PNG copies for the web (blog posts, model and dataset cards) are written to DIR.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import matplotlib

matplotlib.use("pdf")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
PNG_DIR = None


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02, metadata={"CreationDate": None})
    if PNG_DIR is not None:
        fig.savefig(PNG_DIR / f"{name}.png", bbox_inches="tight", pad_inches=0.06, dpi=220, facecolor="white")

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

def panel(ax, x, y, w, h, fill, title, body, edge=INK, title_color=INK, dashed=False, size=6.4):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.015,rounding_size=0.07",
                                linewidth=0.6, edgecolor=edge, facecolor=fill,
                                linestyle=(0, (3, 2)) if dashed else "-"))
    ax.text(x + w / 2, y + h - 0.1, title, ha="center", va="top", fontsize=7.4, fontweight="bold",
            color=title_color)
    ax.text(x + w / 2, y + h - 0.36, body, ha="center", va="top", fontsize=size, color=INK, linespacing=1.22)


def link(ax, start, end, label=None, label_side="above"):
    ax.annotate("", xy=end, xytext=start,
                arrowprops=dict(arrowstyle="-|>", color=INK, linewidth=0.7, mutation_scale=7, shrinkA=0, shrinkB=0))
    if label:
        mx, my = (start[0] + end[0]) / 2, (start[1] + end[1]) / 2
        ax.text(mx, my + (0.07 if label_side == "above" else -0.07), label, ha="center",
                va="bottom" if label_side == "above" else "top", fontsize=5.6, color=MUTED)


def pipeline():
    fig = plt.figure(figsize=(6.3, 3.25))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 10)
    ax.set_ylim(-0.42, 4.75)
    ax.axis("off")

    # lanes: A and B on top, D in the middle, C at the bottom
    yab, yd, yc, lh = 3.0, 1.55, 0.1, 1.2
    lanes = [(yab, "A, B"), (yd, "D"), (yc, "C")]
    for y, name in lanes:
        ax.add_patch(FancyBboxPatch((1.72, y - 0.08), 8.26, lh + 0.16, boxstyle="round,pad=0,rounding_size=0.06",
                                    linewidth=0, facecolor="#f8f6ef", zorder=0))

    # stage headers
    cols = {"gen": (1.85, 1.65), "filt": (3.75, 1.65), "mine": (5.65, 2.15), "out": (8.15, 1.75)}
    for key, label in [("gen", "generate"), ("filt", "filter"), ("mine", "mine and score negatives"),
                       ("out", "release")]:
        x, w = cols[key]
        ax.text(x + w / 2, 4.5, label, ha="center", va="center", fontsize=7.0, color=MUTED, style="italic")

    # corpus spans all lanes
    panel(ax, 0.02, yc, 1.5, yab + lh - yc, DATA_FILL, "Corpus",
          "33,617\npassages\n\nWikipedia\n18,002\n\nNormattiva\n15,615\n\n120–350\nwords each\n\nbenchmark\ndocuments\nremoved")

    gx, gw = cols["gen"]; fx, fw = cols["filt"]; mx, mw = cols["mine"]; ox, ow = cols["out"]
    # A, B lane
    panel(ax, gx, yab, gw, lh, LLM_FILL, "Qwen 3.8 27B", "2 A + 1 B questions\nper passage\n100,699 queries")
    panel(ax, fx, yab, fw, lh, LLM_FILL, "Filters", "faithfulness (LLM)\ncopying, language\nretrievability\n72,231 kept")
    panel(ax, mx, yab, mw, lh, RANK_FILL, "Cascade",
          "hybrid search: top 100\nbge-reranker-v2-m3: top 15\nNemotron-Rerank-8B: logits\nmargin −0.5, 10 hardest")
    panel(ax, ox, yab, ow, lh, DATA_FILL, "A and B",
          "59,815 retrieval\n12,371 reasoning\n10 negatives each\nteacher logits", edge=FOREST, title_color=FOREST)
    # D lane: the generator judges ten mined candidates per question
    panel(ax, mx, yd, mw, lh, LLM_FILL, "Qwen 3.8 27B judges",
          "10,000 questions\npositive + 9 negatives\nrelevance 0–3\n“contains the answer”")
    panel(ax, ox, yd, ow, lh, DATA_FILL, "D", "9,996 queries\n10 candidates each\nsoft labels",
          edge=FOREST, title_color=FOREST)
    # C lane: conversations skip the negative mining
    panel(ax, gx, yc, gw, lh, LLM_FILL, "Qwen 3.8 27B", "3-turn dialogue\nper passage pair\n15,383 dialogues")
    panel(ax, fx, yc, fw, lh, RANK_FILL, "Filters", "rewrite finds its\npassage; question\nalone does not\n7,571 kept")
    panel(ax, ox, yc, ow, lh, DATA_FILL, "C", "7,571 dialogues\nfull rewrites\nper-turn signals",
          edge=FOREST, title_color=FOREST)

    mid = lambda y: y + lh / 2  # noqa: E731
    link(ax, (1.52, mid(yab)), (gx, mid(yab)))
    link(ax, (1.52, mid(yc)), (gx, mid(yc)))
    link(ax, (gx + gw, mid(yab)), (fx, mid(yab)))
    link(ax, (fx + fw, mid(yab)), (mx, mid(yab)))
    link(ax, (mx + mw, mid(yab)), (ox, mid(yab)))
    link(ax, (mx + mw / 2, yab), (mx + mw / 2, yd + lh))
    link(ax, (mx + mw, mid(yd)), (ox, mid(yd)))
    link(ax, (gx + gw, mid(yc)), (fx, mid(yc)))
    link(ax, (fx + fw, mid(yc)), (ox, mid(yc)), "no negative mining", "above")

    # legend
    for x, fill, label in [(1.85, LLM_FILL, "the generator (Qwen) writes or judges"),
                           (5.25, RANK_FILL, "retrieval and reranking models"),
                           (8.2, DATA_FILL, "data")]:
        ax.add_patch(FancyBboxPatch((x, -0.36), 0.22, 0.14, boxstyle="round,pad=0,rounding_size=0.03",
                                    linewidth=0.5, edgecolor=INK, facecolor=fill))
        ax.text(x + 0.3, -0.29, label, ha="left", va="center", fontsize=6.4, color=INK)

    save(fig, "pipeline")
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
    "horizon-multilingual-small": (4, -7, "left"),
    "bge-reranker-v2-m3": (-6, 6, "right"),
    "jina-reranker-v3": (0, -9, "center"),
    "qwen3-reranker-0.6b": (5, -2, "left"),
    "mxbai-rerank-base-v2": (5, -6, "left"),
    "bge-reranker-large": (5, -2, "left"),
    "bert-multilingual-msmarco": (-5, 3, "right"),
    "gte-multilingual-reranker": (4, -8, "left"),
    "jina-reranker-v2-multilingual": (5, -6, "left"),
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
                                   gridspec_kw={"width_ratios": [4.4, 1.6], "wspace": 0.04})
    ax.set_xscale("log")
    ax.set_xlim(1.2, 260)
    ax.set_ylim(0.55, 0.745)
    ax.set_xticks([2, 5, 10, 20, 50, 100, 200])
    ax.set_xticklabels(["2", "5", "10", "20", "50", "100", "200"])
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
        side.scatter(0.09, v["public"], s=marker(v["params"]), color=FOREST,
                     edgecolor=FOREST, linewidth=0.7, zorder=3)
        dy = {"nemotron-3.5-rerank-1b": 2.0, "llama-nemotron-rerank-1b-v2": 1.5, "zerank-1-small": -2.5}.get(key, 0)
        side.annotate(f"{NAMES[key]}", (0.09, v["public"]), xytext=(5, dy), textcoords="offset points",
                      ha="left", va="center", fontsize=6.0, color=INK)

    renderer = fig._get_renderer()
    for axis in (ax, side):
        frame = axis.get_window_extent(renderer)
        for text in axis.texts:
            box = text.get_window_extent(renderer)
            if box.x0 < frame.x0 + 1 or box.x1 > frame.x1 - 1 or box.y0 < frame.y0 + 1 or box.y1 > frame.y1 - 1:
                print("label outside its panel:", text.get_text())

    save(fig, "rerankers")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--png", type=Path, help="also write PNG copies to this directory")
    PNG_DIR = parser.parse_args().png
    if PNG_DIR is not None:
        PNG_DIR.mkdir(parents=True, exist_ok=True)
    pipeline()
    rerankers()
