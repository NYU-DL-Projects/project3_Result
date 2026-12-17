PYTHON ?= python3
export MPLBACKEND = Agg
export PYTHONDONTWRITEBYTECODE = 1
export SOURCE_DATE_EPOCH = 1797472235

.PHONY: verify protocol tables figures paper reproduce assets

verify:
	$(PYTHON) report/verify_results.py

protocol:
	$(PYTHON) notebooks/verify.py

tables:
	$(PYTHON) report/make_tables.py

figures:
	$(PYTHON) report/make_figures.py

paper:
	cd report && latexmk -pdf -outdir=build -halt-on-error -interaction=nonstopmode report.tex

# Preserve the distributed PDF. A rebuild goes to report/build/report.pdf.
reproduce: tables figures
	$(MAKE) verify
	$(MAKE) paper

# Optional GitHub previews, rendered from the same figures and example as the paper.
assets:
	mkdir -p assets
	pdftoppm -singlefile -scale-to 1404 -png report/figures/design.pdf assets/experiment_design
	pdftoppm -singlefile -scale-to 1404 -png report/figures/diversity.pdf assets/main_results
	pdftoppm -f 5 -l 5 -singlefile -r 216 -x 216 -y 390 -W 1404 -H 188 -png report/report.pdf assets/failure_example
