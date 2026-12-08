# Nostrano preprint

Paper describing the Nostrano dataset, the controlled comparison with machine-translated
training data, and the Setaccio reranker. Single-column LaTeX with an inline
bibliography, like the ItColBERT preprint. Published as
[arXiv:2612.08384](https://arxiv.org/abs/2612.08384).

## Build

```bash
export PATH="$HOME/.TinyTeX/bin/x86_64-linux:$PATH"   # if you use TinyTeX
make            # -> nostrano.pdf (two pdflatex passes)
make clean
make arxiv      # -> nostrano-arxiv.tar.gz, ready to upload
make figures    # regenerate figures/*.pdf with matplotlib (via uv)
```

The two figures are vector PDFs produced by `figures/make_figures.py`; the reranker
plot reads `results/reranker/rapporto.md`.

Packages: `article`, `natbib`, `booktabs`, `tabularx`, `caption`, `microtype`,
`hyperref`, `geometry`, `lmodern`, `hyphenat`, `babel`, `graphicx`.

Suggested arXiv categories: `cs.IR` primary, `cs.CL` cross-list.

## Where the numbers come from

| Paper content | Source |
|---|---|
| Corpus, filters, teacher statistics, D, C signals | `results/m3/rapporto.md` |
| Teacher and embedder selection | `results/compare/rapporto.md`, `results/compare/metriche.json` |
| Split sizes | dataset card, `pubblicazione.json` of the release |
| Dataset comparison (e5-small) | `results/m5/confronto_dataset_completo.json`, `results/m5/confronto_dataset.json`, `results/m5/bootstrap.json` |
| Dataset comparison (ItColBERT) | `results/m4/confronto_v2.json` |
| Reranker table, bootstrap, speed | `results/reranker/rapporto.md`, `bootstrap.json`, `velocita.json` |
| Robustness to the first stage | `results/reranker/robustezza/` |
| Contamination | `results/contaminazione.json` |
| Test review and human check of objections | `results/m3/revisione_test/`, `results/m3/revisione_umana/` |
| Cheaper reviewers | `results/m3/revisione_*_test/`, `scripts/review/calibrate_reviewer.py` |
| Conversational rewriter | `results/m5/rewriter.json`, `scripts/m5/rewriter_*.py` |
