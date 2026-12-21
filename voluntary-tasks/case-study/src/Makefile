CC ?= clang
CFLAGS = -O3 -Wall -Wextra -std=c99
LDFLAGS = -lm

.PHONY: all clean

all: verify_medical medical_bench

verify_medical: verify_medical.c medical_common.h monitoring_engines.h
	$(CC) $(CFLAGS) -o verify_medical verify_medical.c $(LDFLAGS)

medical_bench: medical_bench.c medical_common.h monitoring_engines.h
	$(CC) $(CFLAGS) -o medical_bench medical_bench.c $(LDFLAGS)

clean:
	rm -f verify_medical medical_bench
