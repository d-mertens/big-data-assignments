PYTHON ?= python3
PDFLATEX ?= /Library/TeX/texbin/pdflatex

.PHONY: all verify benchmark analyze report clean help

all:
	$(MAKE) -C src all

verify: all
	@echo "==> Verifying DAG topological sort and cycle detection..."
	./src/verify_graphs

benchmark: all
	@echo "==> Running Graphs Variant 5 benchmark suite..."
	$(PYTHON) scripts/run_benchmarks.py

analyze:
	@echo "==> Processing benchmark CSVs and generating figures..."
	MPLCONFIGDIR=/tmp/matplotlib-cache $(PYTHON) scripts/analyze_and_plot.py

report:
	@echo "==> Compiling Graphs LaTeX report..."
	cd report && $(PDFLATEX) -interaction=nonstopmode Graphs_Report_DennisMertens.tex
	cd report && $(PDFLATEX) -interaction=nonstopmode Graphs_Report_DennisMertens.tex

clean:
	$(MAKE) -C src clean
	rm -f report/*.aux report/*.log report/*.out report/*.fls report/*.fdb_latexmk report/*.synctex.gz

help:
	@echo "Voluntary Task 2 - Graphs in Big Data (Variant 5: Task Scheduling and DAGs)"
	@echo "  make all       - Compile C99 binaries (verify_graphs, graph_bench)"
	@echo "  make verify    - Run correctness and cycle-detection tests"
	@echo "  make benchmark - Run scaling, storage (CSR vs AdjList), and cycle suites"
	@echo "  make analyze   - Compute summary CSVs and generate report figures"
	@echo "  make report    - Compile LaTeX PDF report"
	@echo "  make clean     - Remove binaries and LaTeX auxiliary files"
