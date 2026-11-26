.PHONY: all a1 a2 a3 a4 verify-a1 verify-a2 verify-a3 verify-a4 clean-a1 clean-a2 clean-a3 clean-a4 clean help

all: a1 a2 a3 a4

a1:
	$(MAKE) -C assignment-1 all

a2:
	$(MAKE) -C assignment-2 all

a3:
	$(MAKE) -C assignment-3 all

a4:
	$(MAKE) -C assignment-4 all

verify-a1:
	$(MAKE) -C assignment-1 verify

verify-a2:
	$(MAKE) -C assignment-2 verify

verify-a3:
	$(MAKE) -C assignment-3 verify

verify-a4:
	$(MAKE) -C assignment-4 verify

clean-a1:
	$(MAKE) -C assignment-1 clean

clean-a2:
	$(MAKE) -C assignment-2 clean

clean-a3:
	$(MAKE) -C assignment-3 clean

clean-a4:
	$(MAKE) -C assignment-4 clean

clean: clean-a1 clean-a2 clean-a3 clean-a4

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
	@echo "  make verify-a4 - Run correctness tests for Assignment 4"
	@echo "  make clean     - Remove all build artifacts across assignments"
