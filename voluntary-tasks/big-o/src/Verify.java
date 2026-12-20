import java.util.Arrays;

/**
 * Automated correctness and theoretical operation-count verifier
 * for LSD Radix Sort, Merge Sort, and Insertion Sort.
 */
public final class Verify {

    private static final String[] ALGORITHMS = {"radix", "merge", "insertion"};
    private static final String[] DISTRIBUTIONS = {"random", "sorted", "reversed"};
    private static final int[] SIZES = {0, 1, 2, 7, 16, 100, 1000, 5000};

    private Verify() {}

    public static void main(String[] args) {
        int checks = 0;

        // 1. Standard sizes and distributions for both timed and counted variants
        for (String dist : DISTRIBUTIONS) {
            for (int n : SIZES) {
                int[] base = SortingAlgorithms.generateInput(n, dist);
                int[] expected = Arrays.copyOf(base, base.length);
                Arrays.sort(expected);

                for (String alg : ALGORITHMS) {
                    int[] timedCopy = Arrays.copyOf(base, base.length);
                    SortingAlgorithms.sortByName(alg, timedCopy);
                    assertArraysEqual(expected, timedCopy, alg + " (timed)", dist, n);
                    checks++;

                    int[] countedCopy = Arrays.copyOf(base, base.length);
                    SortingAlgorithms.OpCounts ops = SortingAlgorithms.sortCountedByName(alg, countedCopy);
                    assertArraysEqual(expected, countedCopy, alg + " (counted)", dist, n);
                    checks++;

                    // Theoretical operation-count identities
                    if (n >= 2) {
                        verifyOpIdentities(alg, dist, n, ops);
                        checks++;
                    }
                }
            }
        }

        // 2. Signed 32-bit boundary and duplicate edge cases
        int[] edge = {
            Integer.MAX_VALUE, Integer.MIN_VALUE, 0, -1, 1,
            Integer.MIN_VALUE, Integer.MAX_VALUE, -42, -42, 42,
            0x7FFF_FFFF, 0x8000_0000, -128, -129, 127, 128, 255, 256, -256
        };
        int[] edgeExpected = Arrays.copyOf(edge, edge.length);
        Arrays.sort(edgeExpected);

        for (String alg : ALGORITHMS) {
            int[] timedCopy = Arrays.copyOf(edge, edge.length);
            SortingAlgorithms.sortByName(alg, timedCopy);
            assertArraysEqual(edgeExpected, timedCopy, alg + " (edge timed)", "edge", edge.length);
            checks++;

            int[] countedCopy = Arrays.copyOf(edge, edge.length);
            SortingAlgorithms.sortCountedByName(alg, countedCopy);
            assertArraysEqual(edgeExpected, countedCopy, alg + " (edge counted)", "edge", edge.length);
            checks++;
        }

        System.out.println("VERIFICATION PASSED: " + checks + " checks succeeded.");
    }

    private static void verifyOpIdentities(String alg, String dist, int n, SortingAlgorithms.OpCounts ops) {
        if ("insertion".equals(alg)) {
            if ("sorted".equals(dist)) {
                long expectedCmp = n - 1L;
                if (ops.comparisons != expectedCmp || ops.loopIterations != 0L) {
                    fail("Insertion sort sorted identity mismatch at n=" + n
                            + ": cmp=" + ops.comparisons + " (expected " + expectedCmp
                            + "), shifts=" + ops.loopIterations);
                }
            } else if ("reversed".equals(dist)) {
                long expectedCmp = (long) n * (n - 1L) / 2L;
                if (ops.comparisons != expectedCmp || ops.loopIterations != expectedCmp) {
                    fail("Insertion sort reversed identity mismatch at n=" + n
                            + ": cmp=" + ops.comparisons + ", shifts=" + ops.loopIterations
                            + " (expected " + expectedCmp + ")");
                }
            }
        } else if ("radix".equals(alg)) {
            long expectedWrites = 4L * n;
            long expectedIters = 8L * n;
            if (ops.comparisons != 0L || ops.arrayWrites != expectedWrites || ops.loopIterations != expectedIters) {
                fail("Radix sort identity mismatch at n=" + n + " (" + dist
                        + "): cmp=" + ops.comparisons + ", writes=" + ops.arrayWrites
                        + ", iters=" + ops.loopIterations);
            }
        } else if ("merge".equals(alg)) {
            if (ops.comparisons <= 0L || ops.arrayWrites <= 0L) {
                fail("Merge sort zero op counts at n=" + n);
            }
        }
    }

    private static void assertArraysEqual(int[] expected, int[] actual, String label, String dist, int n) {
        if (!Arrays.equals(expected, actual)) {
            fail(label + " mismatch for dist=" + dist + ", n=" + n);
        }
    }

    private static void fail(String message) {
        System.err.println("VERIFICATION FAILED: " + message);
        System.exit(1);
    }
}
