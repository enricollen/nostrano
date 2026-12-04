# Build the Nostrano preprint.
#   make          -> nostrano.pdf (two passes, for citations/refs)
#   make clean    -> remove build artifacts
#   make arxiv    -> nostrano-arxiv.tar.gz, ready to upload to arXiv
#
# Needs pdflatex on PATH. If you installed TinyTeX:
#   export PATH="$$HOME/.TinyTeX/bin/x86_64-linux:$$PATH"

TEX  := nostrano.tex
PDF  := $(TEX:.tex=.pdf)
AUX  := $(TEX:.tex=.aux) $(TEX:.tex=.log) $(TEX:.tex=.out) $(TEX:.tex=.toc)

.PHONY: all clean arxiv
all: $(PDF)

$(PDF): $(TEX)
	pdflatex -interaction=nonstopmode -halt-on-error $(TEX)
	pdflatex -interaction=nonstopmode -halt-on-error $(TEX)

arxiv: $(PDF)
	tar -czf nostrano-arxiv.tar.gz $(TEX)
	@echo "upload nostrano-arxiv.tar.gz to arxiv.org (bibliography is inline, no .bbl needed)"

clean:
	rm -f $(AUX) $(PDF) nostrano-arxiv.tar.gz
