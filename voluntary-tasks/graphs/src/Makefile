CC ?= clang
CFLAGS = -O3 -Wall -Wextra -std=c99
LDFLAGS = -lm

.PHONY: all clean

all: verify_graphs graph_bench

verify_graphs: verify_graphs.c graph_common.h topo_algorithms.h
	$(CC) $(CFLAGS) -o verify_graphs verify_graphs.c $(LDFLAGS)

graph_bench: graph_bench.c graph_common.h topo_algorithms.h
	$(CC) $(CFLAGS) -o graph_bench graph_bench.c $(LDFLAGS)

clean:
	rm -f verify_graphs graph_bench
