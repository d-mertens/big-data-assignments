import java.util.SplittableRandom;

/**
 * Canonical sorting implementations across three complexity classes:
 *   - LSD Radix Sort (base 256, 4 byte passes): O(n) time, Theta(n) auxiliary space
 *   - Top-down Merge Sort (single scratch buffer): O(n log n) time, Theta(n) auxiliary space
 *   - Insertion Sort (in-place): O(n^2) avg/worst, O(n) best, O(1) auxiliary space
 *
 * Also provides separate instrumented op-counting methods so counting overhead
 * never contaminates timed benchmark kernels.
 */
public final class SortingAlgorithms {

    private static final long SEED = 20260401L;

    private SortingAlgorithms() {}

    public static final class OpCounts {
        public final long comparisons;
        public final long arrayWrites;
        public final long loopIterations;

        public OpCounts(long comparisons, long arrayWrites, long loopIterations) {
            this.comparisons = comparisons;
            this.arrayWrites = arrayWrites;
            this.loopIterations = loopIterations;
        }
    }

    // -------------------------------------------------------------------------
    // Timed (uninstrumented) sorting kernels
    // -------------------------------------------------------------------------

    /**
     * 4-pass LSD Radix Sort (base 256) for signed 32-bit integers.
     * Alternates src/dst buffers across passes so pass 4 writes back into `a`.
     * XORs the MSB byte (shift == 24) with 0x80 to preserve signed order.
     */
    public static void radixSort(int[] a) {
        int n = a.length;
        if (n <= 1) {
            return;
        }
        int[] aux = new int[n];
        int[] counts = new int[256];
        int[] src = a;
        int[] dst = aux;

        for (int pass = 0; pass < 4; pass++) {
            int shift = pass << 3;
            int signMask = (pass == 3) ? 0x80 : 0x00;

            for (int i = 0; i < 256; i++) {
                counts[i] = 0;
            }
            for (int i = 0; i < n; i++) {
                int bucket = ((src[i] >>> shift) & 0xFF) ^ signMask;
                counts[bucket]++;
            }

            int sum = 0;
            for (int i = 0; i < 256; i++) {
                int c = counts[i];
                counts[i] = sum;
                sum += c;
            }

            for (int i = 0; i < n; i++) {
                int v = src[i];
                int bucket = ((v >>> shift) & 0xFF) ^ signMask;
                dst[counts[bucket]++] = v;
            }

            int[] tmp = src;
            src = dst;
            dst = tmp;
        }
    }

    /**
     * Pure top-down recursive Merge Sort with a single pre-allocated scratch array.
     * Deliberately omits an insertion-sort cutoff so runtime and operation counts
     * reflect the pure Theta(n log n) recurrence.
     */
    public static void mergeSort(int[] a) {
        int n = a.length;
        if (n <= 1) {
            return;
        }
        int[] aux = new int[n];
        mergeSortRec(a, aux, 0, n - 1);
    }

    private static void mergeSortRec(int[] a, int[] aux, int lo, int hi) {
        if (lo >= hi) {
            return;
        }
        int mid = lo + ((hi - lo) >>> 1);
        mergeSortRec(a, aux, lo, mid);
        mergeSortRec(a, aux, mid + 1, hi);
        merge(a, aux, lo, mid, hi);
    }

    private static void merge(int[] a, int[] aux, int lo, int mid, int hi) {
        System.arraycopy(a, lo, aux, lo, hi - lo + 1);
        int i = lo;
        int j = mid + 1;
        for (int k = lo; k <= hi; k++) {
            if (i > mid) {
                a[k] = aux[j++];
            } else if (j > hi) {
                a[k] = aux[i++];
            } else if (aux[i] <= aux[j]) {
                a[k] = aux[i++];
            } else {
                a[k] = aux[j++];
            }
        }
    }

    /**
     * Classic in-place Insertion Sort.
     * Best case (sorted): Theta(n). Average/worst case: Theta(n^2).
     */
    public static void insertionSort(int[] a) {
        int n = a.length;
        for (int i = 1; i < n; i++) {
            int key = a[i];
            int j = i - 1;
            while (j >= 0 && a[j] > key) {
                a[j + 1] = a[j];
                j--;
            }
            a[j + 1] = key;
        }
    }

    // -------------------------------------------------------------------------
    // Instrumented operation-counting sorting kernels (not used in timing)
    // -------------------------------------------------------------------------

    /**
     * Counted LSD Radix Sort:
     *   - comparisons: 0 (non-comparison sort)
     *   - arrayWrites: scatter writes into dst (4 * n)
     *   - loopIterations: element visits across counting + scatter passes (8 * n)
     */
    public static OpCounts radixSortCounted(int[] a) {
        int n = a.length;
        if (n <= 1) {
            return new OpCounts(0L, 0L, 0L);
        }
        int[] aux = new int[n];
        int[] counts = new int[256];
        int[] src = a;
        int[] dst = aux;
        long arrayWrites = 0L;
        long loopIterations = 0L;

        for (int pass = 0; pass < 4; pass++) {
            int shift = pass << 3;
            int signMask = (pass == 3) ? 0x80 : 0x00;

            for (int i = 0; i < 256; i++) {
                counts[i] = 0;
            }
            for (int i = 0; i < n; i++) {
                int bucket = ((src[i] >>> shift) & 0xFF) ^ signMask;
                counts[bucket]++;
                loopIterations++;
            }

            int sum = 0;
            for (int i = 0; i < 256; i++) {
                int c = counts[i];
                counts[i] = sum;
                sum += c;
            }

            for (int i = 0; i < n; i++) {
                int v = src[i];
                int bucket = ((v >>> shift) & 0xFF) ^ signMask;
                dst[counts[bucket]++] = v;
                arrayWrites++;
                loopIterations++;
            }

            int[] tmp = src;
            src = dst;
            dst = tmp;
        }
        return new OpCounts(0L, arrayWrites, loopIterations);
    }

    /**
     * Counted top-down Merge Sort:
     *   - comparisons: element comparisons aux[i] <= aux[j]
     *   - arrayWrites: copies into aux + merged writes into a
     *   - loopIterations: merge loop iterations
     */
    public static OpCounts mergeSortCounted(int[] a) {
        int n = a.length;
        if (n <= 1) {
            return new OpCounts(0L, 0L, 0L);
        }
        int[] aux = new int[n];
        long[] stats = new long[3]; // [comparisons, arrayWrites, loopIterations]
        mergeSortCountedRec(a, aux, 0, n - 1, stats);
        return new OpCounts(stats[0], stats[1], stats[2]);
    }

    private static void mergeSortCountedRec(int[] a, int[] aux, int lo, int hi, long[] stats) {
        if (lo >= hi) {
            return;
        }
        int mid = lo + ((hi - lo) >>> 1);
        mergeSortCountedRec(a, aux, lo, mid, stats);
        mergeSortCountedRec(a, aux, mid + 1, hi, stats);
        int len = hi - lo + 1;
        System.arraycopy(a, lo, aux, lo, len);
        stats[1] += len; // writes into aux

        int i = lo;
        int j = mid + 1;
        for (int k = lo; k <= hi; k++) {
            stats[2]++; // merge loop iteration
            if (i > mid) {
                a[k] = aux[j++];
            } else if (j > hi) {
                a[k] = aux[i++];
            } else {
                stats[0]++; // element comparison
                if (aux[i] <= aux[j]) {
                    a[k] = aux[i++];
                } else {
                    a[k] = aux[j++];
                }
            }
            stats[1]++; // write into a
        }
    }

    /**
     * Counted Insertion Sort:
     *   - comparisons: element comparisons a[j] > key
     *   - arrayWrites: element shifts + final key insertion
     *   - loopIterations: inner while-loop iterations (number of shifts)
     */
    public static OpCounts insertionSortCounted(int[] a) {
        int n = a.length;
        long comparisons = 0L;
        long arrayWrites = 0L;
        long loopIterations = 0L;

        for (int i = 1; i < n; i++) {
            int key = a[i];
            int j = i - 1;
            while (j >= 0) {
                comparisons++;
                if (a[j] > key) {
                    a[j + 1] = a[j];
                    arrayWrites++;
                    loopIterations++;
                    j--;
                } else {
                    break;
                }
            }
            a[j + 1] = key;
            arrayWrites++;
        }
        return new OpCounts(comparisons, arrayWrites, loopIterations);
    }

    // -------------------------------------------------------------------------
    // Dispatch, deterministic generators, verification & anti-DCE helpers
    // -------------------------------------------------------------------------

    public static void sortByName(String algorithm, int[] a) {
        switch (algorithm) {
            case "radix":
                radixSort(a);
                break;
            case "merge":
                mergeSort(a);
                break;
            case "insertion":
                insertionSort(a);
                break;
            default:
                throw new IllegalArgumentException("Unknown algorithm: " + algorithm);
        }
    }

    public static OpCounts sortCountedByName(String algorithm, int[] a) {
        switch (algorithm) {
            case "radix":
                return radixSortCounted(a);
            case "merge":
                return mergeSortCounted(a);
            case "insertion":
                return insertionSortCounted(a);
            default:
                throw new IllegalArgumentException("Unknown algorithm: " + algorithm);
        }
    }

    public static int[] generateInput(int n, String distribution) {
        int[] a = new int[n];
        switch (distribution) {
            case "random": {
                SplittableRandom rng = new SplittableRandom(SEED);
                for (int i = 0; i < n; i++) {
                    a[i] = rng.nextInt();
                }
                break;
            }
            case "sorted": {
                for (int i = 0; i < n; i++) {
                    a[i] = i;
                }
                break;
            }
            case "reversed": {
                for (int i = 0; i < n; i++) {
                    a[i] = n - 1 - i;
                }
                break;
            }
            default:
                throw new IllegalArgumentException("Unknown distribution: " + distribution);
        }
        return a;
    }

    public static boolean isSorted(int[] a) {
        for (int i = 1; i < a.length; i++) {
            if (a[i - 1] > a[i]) {
                return false;
            }
        }
        return true;
    }

    /**
     * Fast linear XOR + weighted-sum checksum used outside the timed window
     * to prevent HotSpot C2 dead-code elimination.
     */
    public static long checksum(int[] a) {
        long h = 0x9E3779B97F4A7C15L;
        int n = a.length;
        int step = Math.max(1, n / 4096);
        for (int i = 0; i < n; i += step) {
            h ^= (a[i] * 31L + i);
            h = Long.rotateLeft(h, 5);
        }
        if (n > 0) {
            h ^= a[0] * 17L + a[n - 1] * 29L;
        }
        return h;
    }
}
