PYTHON ?= python3
PDFLATEX ?= /Library/TeX/texbin/pdflatex

.PHONY: all verify benchmark analyze report clean help

all:
	$(MAKE) -C src all

verify: all
	@echo "==> Verifying Early vs. Late Binding medical monitoring engines..."
	./src/verify_medical

benchmark: all
	@echo "==> Running Case 2 streaming monitoring benchmarks..."
	$(PYTHON) scripts/run_benchmarks.py

analyze:
	@echo "==> Processing benchmark CSVs and generating figures..."
	MPLCONFIGDIR=/tmp/matplotlib-cache $(PYTHON) scripts/analyze_and_plot.py

report:
	@echo "==> Compiling Case 2 LaTeX report..."
	cd report && $(PDFLATEX) -interaction=nonstopmode CaseStudy_Report_DennisMertens.tex
	cd report && $(PDFLATEX) -interaction=nonstopmode CaseStudy_Report_DennisMertens.tex

clean:
	$(MAKE) -C src clean
	rm -f report/*.aux report/*.log report/*.out report/*.fls report/*.fdb_latexmk report/*.synctex.gz

help:
	@echo "Voluntary Task 3 - Case Study 2: Real-Time Medical Evaluation Platform"
	@echo "  make all       - Compile C99 binaries (verify_medical, medical_bench)"
	@echo "  make verify    - Run Early vs. Late Binding correctness checks"
	@echo "  make benchmark - Run window scaling, patient RSS, rebuild & OOO sweeps"
	@echo "  make analyze   - Compute summary CSVs and generate architecture & plot figures"
	@echo "  make report    - Compile LaTeX PDF report"
	@echo "  make clean     - Remove binaries and LaTeX auxiliary files"
