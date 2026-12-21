.PHONY: all a1 a2 a3 a4 v-bigo v-graphs v-case-study verify-a1 verify-a2 verify-a3 verify-a4 verify-v-bigo verify-v-graphs verify-v-case-study clean-a1 clean-a2 clean-a3 clean-a4 clean-v-bigo clean-v-graphs clean-v-case-study clean help

all: a1 a2 a3 a4

a1:
	$(MAKE) -C assignment-1 all

a2:
	$(MAKE) -C assignment-2 all

a3:
	$(MAKE) -C assignment-3 all

a4:
	$(MAKE) -C assignment-4 all

v-bigo:
	$(MAKE) -C voluntary-tasks/big-o all

v-graphs:
	$(MAKE) -C voluntary-tasks/graphs all

v-case-study:
	$(MAKE) -C voluntary-tasks/case-study all

verify-a1:
	$(MAKE) -C assignment-1 verify

verify-a2:
	$(MAKE) -C assignment-2 verify

verify-a3:
	$(MAKE) -C assignment-3 verify

verify-a4:
	$(MAKE) -C assignment-4 verify

verify-v-bigo:
	$(MAKE) -C voluntary-tasks/big-o verify

verify-v-graphs:
	$(MAKE) -C voluntary-tasks/graphs verify

verify-v-case-study:
	$(MAKE) -C voluntary-tasks/case-study verify

clean-a1:
	$(MAKE) -C assignment-1 clean

clean-a2:
	$(MAKE) -C assignment-2 clean

clean-a3:
	$(MAKE) -C assignment-3 clean

clean-a4:
	$(MAKE) -C assignment-4 clean

clean-v-bigo:
	$(MAKE) -C voluntary-tasks/big-o clean

clean-v-graphs:
	$(MAKE) -C voluntary-tasks/graphs clean

clean-v-case-study:
	$(MAKE) -C voluntary-tasks/case-study clean

clean: clean-a1 clean-a2 clean-a3 clean-a4 clean-v-bigo clean-v-graphs clean-v-case-study

help:
	@echo "Big Data Individual Assignments"
	@echo "Available targets:"
	@echo "  make a1        - Build Assignment 1 (C & Java)"
	@echo "  make a2        - Build Assignment 2 (Dense & Sparse C)"
	@echo "  make a3        - Build Assignment 3 (Parallel C & Vectorization)"
	@echo "  make a4        - Build Assignment 4 (Distributed MPI C & Baselines)"
	@echo "  make verify-a1 - Run correctness tests for Assignment 1"
	@echo "  make verify-a2 - Run correctness tests for Assignment 2"
	@echo "  make verify-a3 - Run correctness tests for Assignment 3"
	@echo "  make verify-a4     - Run correctness tests for Assignment 4"
	@echo "  make v-bigo          - Build Voluntary Task 1 (Big-O Notation, Java)"
	@echo "  make verify-v-bigo   - Run correctness & op-count tests for Big-O task"
	@echo "  make v-graphs        - Build Voluntary Task 2 (Graphs in Big Data, C99)"
	@echo "  make verify-v-graphs     - Run correctness & cycle-detection tests for Graphs task"
	@echo "  make v-case-study        - Build Voluntary Task 3 (Case Study 2, C99)"
	@echo "  make verify-v-case-study - Run correctness checks for Case Study 2"
	@echo "  make clean         - Remove all build artifacts across assignments"
