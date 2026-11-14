CC = clang
CFLAGS_COMMON = -O3 -std=c99 -Wall -Wextra -D_DARWIN_C_SOURCE
PTHREAD_FLAGS = -lpthread

# Targets
all: seq_scalar seq_vector par_scalar par_vector verify_parallel

seq_scalar: sequential.c matrix_common.h simd_neon.h
	$(CC) $(CFLAGS_COMMON) -fno-vectorize -o seq_scalar sequential.c

seq_vector: sequential.c matrix_common.h simd_neon.h
	$(CC) $(CFLAGS_COMMON) -DUSE_NEON -o seq_vector sequential.c

par_scalar: parallel_pthreads.c matrix_common.h simd_neon.h
	$(CC) $(CFLAGS_COMMON) -fno-vectorize $(PTHREAD_FLAGS) -o par_scalar parallel_pthreads.c

par_vector: parallel_pthreads.c matrix_common.h simd_neon.h
	$(CC) $(CFLAGS_COMMON) -DUSE_NEON $(PTHREAD_FLAGS) -o par_vector parallel_pthreads.c

verify_parallel: verify_parallel.c matrix_common.h simd_neon.h
	$(CC) $(CFLAGS_COMMON) $(PTHREAD_FLAGS) -o verify_parallel verify_parallel.c

verify: verify_parallel
	./verify_parallel

clean:
	rm -f seq_scalar seq_vector par_scalar par_vector verify_parallel *.o

.PHONY: all clean verify
