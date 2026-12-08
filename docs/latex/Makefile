# Build with a full TeX Live / MacTeX installation.
LATEXMK ?= latexmk
PDF = build/DRTtools_manual.pdf
OUTPUT = ../DRTtools_2.2.1_User_Manual.pdf

.PHONY: all clean
all:
	$(LATEXMK) -pdf -interaction=nonstopmode -halt-on-error -outdir=build DRTtools_manual.tex
	cp $(PDF) $(OUTPUT)

clean:
	$(LATEXMK) -C -outdir=build DRTtools_manual.tex
