.PHONY: all src verify benchmark analyze report clean

all: src

src:
	$(MAKE) -C src all

verify: src
	@echo "=== Running Assignment 3 Verification ==="
	./src/verify_parallel

benchmark: src
	python3 scripts/run_benchmarks.py

analyze:
	python3 scripts/analyze_and_plot.py

report:
	@echo "=== Compiling Assignment 3 Report ==="
	cd report && pdflatex -interaction=nonstopmode Assignment03_Report.tex
	cd report && pdflatex -interaction=nonstopmode Assignment03_Report.tex
	cp report/Assignment03_Report.pdf ../Assignment03_Report_DennisMertens.pdf
	@echo "[✓] Generated deliverable: ../Assignment03_Report_DennisMertens.pdf"

clean:
	$(MAKE) -C src clean
	rm -f report/*.aux report/*.log report/*.out
