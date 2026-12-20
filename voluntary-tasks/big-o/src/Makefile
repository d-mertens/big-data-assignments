JAVAC ?= javac
BIN_DIR = bin
SOURCES = SortingAlgorithms.java Verify.java ScalingBenchmark.java

.PHONY: all clean

all:
	mkdir -p $(BIN_DIR)
	$(JAVAC) -d $(BIN_DIR) $(SOURCES)

clean:
	rm -rf $(BIN_DIR)
