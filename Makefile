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
	cp report/build/report.pdf report.pdf

# Update the root paper after the regenerated results pass verification.
reproduce: tables figures
	$(MAKE) verify
	$(MAKE) paper

# Optional GitHub previews, rendered from the same figures and example as the paper.
assets:
	mkdir -p assets
	pdftoppm -singlefile -scale-to 1404 -png report/figures/design.pdf assets/experiment_design
	pdftoppm -singlefile -scale-to 1404 -png report/figures/diversity.pdf assets/main_results
	pdftoppm -f 4 -l 4 -singlefile -r 216 -x 182 -y 133 -W 1472 -H 192 -png report.pdf assets/failure_example
