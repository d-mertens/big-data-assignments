.PHONY: all a1 a2 a3 verify-a1 verify-a2 verify-a3 clean-a1 clean-a2 clean-a3 clean help

all: a1 a2 a3

a1:
	$(MAKE) -C assignment-1 all

a2:
	$(MAKE) -C assignment-2 all

a3:
	$(MAKE) -C assignment-3 all

verify-a1:
	$(MAKE) -C assignment-1 verify

verify-a2:
	$(MAKE) -C assignment-2 verify

verify-a3:
	$(MAKE) -C assignment-3 verify

clean-a1:
	$(MAKE) -C assignment-1 clean

clean-a2:
	$(MAKE) -C assignment-2 clean

clean-a3:
	$(MAKE) -C assignment-3 clean

clean: clean-a1 clean-a2 clean-a3

help:
	@echo "Big Data Individual Assignments"
	@echo "Available targets:"
	@echo "  make a1        - Build Assignment 1 (C & Java)"
	@echo "  make a2        - Build Assignment 2 (Dense & Sparse C)"
	@echo "  make a3        - Build Assignment 3 (Parallel C & Vectorization)"
	@echo "  make verify-a1 - Run correctness tests for Assignment 1"
	@echo "  make verify-a2 - Run correctness tests for Assignment 2"
	@echo "  make verify-a3 - Run correctness tests for Assignment 3"
	@echo "  make clean     - Remove all build artifacts across assignments"
