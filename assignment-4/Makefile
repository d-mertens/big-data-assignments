.PHONY: all baselines mpi verify benchmark analyze report clean

HAS_MPICC := $(shell command -v mpicc 2>/dev/null)

ifeq ($(HAS_MPICC),)
all: baselines
else
all: baselines mpi
endif

baselines:
	$(MAKE) -C src baselines

mpi:
	$(MAKE) -C src mpi

verify: baselines
	@echo "=== Verifying Node-0 Baselines & SIMD ==="
	./src/baselines_node0_simd verify
ifneq ($(HAS_MPICC),)
	@echo "=== Verifying MPI Distributed Execution (local P=2) ==="
	mpirun -np 2 ./src/verify_mpi
endif

benchmark: all
	python3 scripts/run_benchmarks.py

analyze:
	python3 scripts/analyze_and_plot.py

report:
	@echo "=== Compiling Assignment 4 Report ==="
	cd report && pdflatex -interaction=nonstopmode Assignment04_Report.tex
	cd report && pdflatex -interaction=nonstopmode Assignment04_Report.tex
	cp report/Assignment04_Report.pdf ../Assignment04_Report_DennisMertens.pdf
	@echo "[✓] Generated deliverable: ../Assignment04_Report_DennisMertens.pdf"

clean:
	$(MAKE) -C src clean
	rm -f report/*.aux report/*.log report/*.out
