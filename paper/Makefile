# Build the Nostrano preprint.
#   make          -> nostrano.pdf (two passes, for citations/refs)
#   make clean    -> remove build artifacts
#   make arxiv    -> nostrano-arxiv.tar.gz, ready to upload to arXiv
#   make figures  -> regenerate the figures (needs uv and network access for matplotlib)
#
# Needs pdflatex on PATH. If you installed TinyTeX:
#   export PATH="$$HOME/.TinyTeX/bin/x86_64-linux:$$PATH"

TEX  := nostrano.tex
FIGS := figures/pipeline.pdf figures/rerankers.pdf
PDF  := $(TEX:.tex=.pdf)
AUX  := $(TEX:.tex=.aux) $(TEX:.tex=.log) $(TEX:.tex=.out) $(TEX:.tex=.toc)

.PHONY: all clean arxiv figures
all: $(PDF)

$(PDF): $(TEX) $(FIGS)
	pdflatex -interaction=nonstopmode -halt-on-error $(TEX)
	pdflatex -interaction=nonstopmode -halt-on-error $(TEX)

arxiv: $(PDF)
	tar -czf nostrano-arxiv.tar.gz $(TEX) $(FIGS)
	@echo "upload nostrano-arxiv.tar.gz to arxiv.org (bibliography is inline, no .bbl needed)"

figures:
	cd .. && uv run --no-project --with matplotlib python paper/figures/make_figures.py

clean:
	rm -f $(AUX) $(PDF) nostrano-arxiv.tar.gz
