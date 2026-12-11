# ==============================================================================
# Configuration Parameters
# ==============================================================================
ASSIGNMENT    := maman14
THEORY_DOC    := $(ASSIGNMENT)
CODE_NOTEBOOK := $(ASSIGNMENT)_q4
MERGED_PDF    := merged.pdf

.PHONY: all latex notebook quarto merge clean

all: latex notebook quarto merge zip

latex:
	pdflatex -interaction=nonstopmode ./$(THEORY_DOC).tex

notebook:
	jupyter nbconvert --to notebook --execute ./$(CODE_NOTEBOOK).ipynb --inplace

quarto:
	quarto render $(CODE_NOTEBOOK).ipynb --metadata-file pdf-style.yml --to pdf

merge:
	python3 -c "\
	from pypdf import PdfWriter; \
	merger = PdfWriter(); \
	merger.append('./$(THEORY_DOC).pdf'); \
	merger.append('./$(CODE_NOTEBOOK).pdf'); \
	merger.write('$(MERGED_PDF)'); \
	merger.close()"

zip:
	zip $(ASSIGNMENT).zip $(CODE_NOTEBOOK).ipynb ./$(MERGED_PDF)

clean:
	jupyter nbconvert --clear-output --inplace $(CODE_NOTEBOOK).ipynb
	rm -f $(MERGED_PDF) $(THEORY_DOC).pdf $(CODE_NOTEBOOK).pdf
	rm -f *.aux *.log *.out *.toc *.fls *.fdb_latexmk *.synctex.gz
	rm -f *.zip