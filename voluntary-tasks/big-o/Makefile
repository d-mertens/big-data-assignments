PYTHON ?= python3
JAVA ?= java
JAVA_FLAGS ?= -Xms1g -Xmx10g
PDFLATEX ?= /Library/TeX/texbin/pdflatex

.PHONY: all verify benchmark analyze report clean help

all:
	$(MAKE) -C src all

verify: all
	@echo "==> Verifying Big-O sorting implementations and op-count identities..."
	$(JAVA) -cp src/bin Verify

benchmark: all
	@echo "==> Running Big-O Variant 2 benchmark suite..."
	$(PYTHON) scripts/run_benchmarks.py

analyze:
	@echo "==> Processing benchmark data and generating figures..."
	MPLCONFIGDIR=/tmp/matplotlib-cache $(PYTHON) scripts/analyze_and_plot.py

report:
	@echo "==> Compiling Big-O LaTeX report..."
	cd report && $(PDFLATEX) -interaction=nonstopmode BigO_Report_DennisMertens.tex
	cd report && $(PDFLATEX) -interaction=nonstopmode BigO_Report_DennisMertens.tex

clean:
	$(MAKE) -C src clean
	rm -f report/*.aux report/*.log report/*.out report/*.fls report/*.fdb_latexmk report/*.synctex.gz

help:
	@echo "Voluntary Task 1 — Big-O Notation (Variant 2: Scaling Limits in Practice)"
	@echo "  make all       - Compile Java sources"
	@echo "  make verify    - Run correctness and operation-count checks"
	@echo "  make benchmark - Run scaling, case-sensitivity, JIT, and op-count benchmarks"
	@echo "  make analyze   - Compute summary CSVs and generate report figures"
	@echo "  make report    - Compile LaTeX PDF report"
	@echo "  make clean     - Remove compiled classes and LaTeX temp files"
