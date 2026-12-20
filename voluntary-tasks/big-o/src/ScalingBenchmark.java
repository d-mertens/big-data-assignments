import java.io.BufferedWriter;
import java.io.File;
import java.io.FileWriter;
import java.io.IOException;
import java.lang.management.GarbageCollectorMXBean;
import java.lang.management.ManagementFactory;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Locale;

/**
 * Disciplined System.nanoTime() benchmark harness for Big-O Variant 2
 * (Scaling Limits in Practice).
 *
 * Modes:
 *   scaling <out_sweep_csv> <out_nmax_csv>
 *   cases <out_cases_csv>
 *   cases_single <algorithm> <distribution> <out_cases_csv>
 *   jit <algorithm> <n> <out_jit_csv>
 *   opcounts <out_ops_csv>
 */
public final class ScalingBenchmark {

    private static final String[] ALGORITHMS = {"radix", "merge", "insertion"};
    private static final double[] BUDGETS_SEC = {0.1, 1.0, 5.0};
    private static final int MAX_N = 450_000_000;
    private static final int BINARY_SEARCH_STEPS = 6;
    private static final int[] CASE_SHARED_SIZES = {10_000, 25_000, 50_000, 100_000};
    private static final int[] OPCOUNT_SIZES = {1_000, 2_000, 4_000, 8_000, 16_000, 32_000};

    private static final List<GarbageCollectorMXBean> GC_BEANS =
            ManagementFactory.getGarbageCollectorMXBeans();

    // Sink field to ensure HotSpot cannot eliminate computed checksums.
    private static volatile long CHECKSUM_SINK = 0L;

    private ScalingBenchmark() {}

    private static final class GcSnapshot {
        final long count;
        final long timeMs;

        GcSnapshot(long count, long timeMs) {
            this.count = count;
            this.timeMs = timeMs;
        }
    }

    private static final class PointResult {
        final String algorithm;
        final String distribution;
        final String phase;
        final int n;
        final int reps;
        final double medianSec;
        final double iqrSec;
        final double minSec;
        final double maxSec;
        final long totalGcCount;
        final long totalGcTimeMs;
        final double heapUsedMb;
        final long checksum;

        PointResult(String algorithm, String distribution, String phase, int n, int reps,
                    double medianSec, double iqrSec, double minSec, double maxSec,
                    long totalGcCount, long totalGcTimeMs, double heapUsedMb, long checksum) {
            this.algorithm = algorithm;
            this.distribution = distribution;
            this.phase = phase;
            this.n = n;
            this.reps = reps;
            this.medianSec = medianSec;
            this.iqrSec = iqrSec;
            this.minSec = minSec;
            this.maxSec = maxSec;
            this.totalGcCount = totalGcCount;
            this.totalGcTimeMs = totalGcTimeMs;
            this.heapUsedMb = heapUsedMb;
            this.checksum = checksum;
        }
    }

    public static void main(String[] args) throws IOException {
        Locale.setDefault(Locale.US);
        if (args.length < 1) {
            System.err.println("Usage: ScalingBenchmark <scaling|cases|jit|opcounts> ...");
            System.exit(1);
        }
        String mode = args[0];
        switch (mode) {
            case "scaling":
                if (args.length != 3) {
                    System.err.println("Usage: ScalingBenchmark scaling <sweep_csv> <nmax_csv>");
                    System.exit(1);
                }
                runScalingMode(args[1], args[2]);
                break;
            case "cases":
                if (args.length != 2) {
                    System.err.println("Usage: ScalingBenchmark cases <cases_csv>");
                    System.exit(1);
                }
                runCasesMode(args[1]);
                break;
            case "cases_single":
                if (args.length != 4) {
                    System.err.println("Usage: ScalingBenchmark cases_single <alg> <dist> <cases_csv>");
                    System.exit(1);
                }
                runCasesSingleMode(args[1], args[2], args[3]);
                break;
            case "jit":
                if (args.length != 4) {
                    System.err.println("Usage: ScalingBenchmark jit <alg> <n> <jit_csv>");
                    System.exit(1);
                }
                runJitMode(args[1], Integer.parseInt(args[2]), args[3]);
                break;
            case "opcounts":
                if (args.length != 2) {
                    System.err.println("Usage: ScalingBenchmark opcounts <ops_csv>");
                    System.exit(1);
                }
                runOpCountsMode(args[1]);
                break;
            default:
                System.err.println("Unknown mode: " + mode);
                System.exit(1);
        }
    }

    // -------------------------------------------------------------------------
    // Mode 1: Scaling sweep + multi-budget binary search for n_max
    // -------------------------------------------------------------------------

    private static void runScalingMode(String sweepPath, String nmaxPath) throws IOException {
        ensureParentDir(sweepPath);
        ensureParentDir(nmaxPath);

        try (BufferedWriter sweepOut = new BufferedWriter(new FileWriter(sweepPath));
             BufferedWriter nmaxOut = new BufferedWriter(new FileWriter(nmaxPath))) {

            sweepOut.write("algorithm,distribution,phase,n,reps,median_sec,iqr_sec,min_sec,max_sec,"
                    + "gc_count_total,gc_time_ms_total,heap_used_mb,checksum\n");
            nmaxOut.write("algorithm,distribution,budget_sec,n_max,median_sec,iqr_sec,"
                    + "bracket_lo,bracket_hi,bracket_hi_sec,capped,gc_count_total,heap_used_mb\n");

            for (String alg : ALGORITHMS) {
                System.out.printf("=== Scaling: %s (random) ===%n", alg);
                warmupAlgorithm(alg, "random");

                List<PointResult> sweepPoints = new ArrayList<>();
                double maxBudget = BUDGETS_SEC[BUDGETS_SEC.length - 1];
                int n = 1024;
                boolean hitCap = false;

                while (true) {
                    PointResult r = measurePoint(alg, "random", "sweep", n, 0);
                    sweepPoints.add(r);
                    writePoint(sweepOut, r);
                    System.out.printf("  [sweep] %-9s n=%11d  median=%8.5fs  iqr=%8.5fs  reps=%d  gc=%d  heap=%.0fMB%n",
                            alg, r.n, r.medianSec, r.iqrSec, r.reps, r.totalGcCount, r.heapUsedMb);

                    if (r.medianSec > maxBudget) {
                        break;
                    }
                    if (n >= MAX_N) {
                        hitCap = true;
                        break;
                    }
                    long nextN = (long) n * 2L;
                    n = (nextN > MAX_N) ? MAX_N : (int) nextN;
                }

                // Refine n_max for each budget via binary search
                for (double budget : BUDGETS_SEC) {
                    PointResult bestFeasible = null;
                    PointResult firstOver = null;

                    for (PointResult p : sweepPoints) {
                        if (p.medianSec <= budget) {
                            if (bestFeasible == null || p.n > bestFeasible.n) {
                                bestFeasible = p;
                            }
                        } else {
                            if (firstOver == null || p.n < firstOver.n) {
                                firstOver = p;
                            }
                        }
                    }

                    if (firstOver == null) {
                        // Budget never exceeded before MAX_N cap
                        nmaxOut.write(String.format("%s,random,%.3f,%d,%.9f,%.9f,%d,%d,%.9f,%d,%d,%.2f%n",
                                alg, budget, bestFeasible.n, bestFeasible.medianSec, bestFeasible.iqrSec,
                                bestFeasible.n, MAX_N, bestFeasible.medianSec, hitCap ? 1 : 0,
                                bestFeasible.totalGcCount, bestFeasible.heapUsedMb));
                        nmaxOut.flush();
                        System.out.printf("  [nmax ] %-9s budget=%4.1fs  n_max=%11d (CAPPED at MAX_N)%n",
                                alg, budget, bestFeasible.n);
                        continue;
                    }

                    if (bestFeasible == null) {
                        // Even smallest sweep size exceeded budget
                        bestFeasible = sweepPoints.get(0);
                        nmaxOut.write(String.format("%s,random,%.3f,%d,%.9f,%.9f,%d,%d,%.9f,0,%d,%.2f%n",
                                alg, budget, 0, bestFeasible.medianSec, bestFeasible.iqrSec,
                                0, firstOver.n, firstOver.medianSec,
                                firstOver.totalGcCount, firstOver.heapUsedMb));
                        nmaxOut.flush();
                        continue;
                    }

                    int lo = bestFeasible.n;
                    int hi = firstOver.n;
                    double hiSec = firstOver.medianSec;
                    PointResult bestResult = bestFeasible;
                    String phaseLabel = String.format("bsearch_%.1fs", budget);

                    for (int step = 0; step < BINARY_SEARCH_STEPS; step++) {
                        if (hi - lo <= 1) {
                            break;
                        }
                        int mid = lo + ((hi - lo) >>> 1);
                        PointResult r = measurePoint(alg, "random", phaseLabel, mid, 0);
                        writePoint(sweepOut, r);
                        System.out.printf("  [bs %.1f] %-9s n=%11d  median=%8.5fs  iqr=%8.5fs  reps=%d  gc=%d%n",
                                budget, alg, r.n, r.medianSec, r.iqrSec, r.reps, r.totalGcCount);

                        if (r.medianSec <= budget) {
                            lo = mid;
                            bestResult = r;
                        } else {
                            hi = mid;
                            hiSec = r.medianSec;
                        }
                    }

                    nmaxOut.write(String.format("%s,random,%.3f,%d,%.9f,%.9f,%d,%d,%.9f,0,%d,%.2f%n",
                            alg, budget, bestResult.n, bestResult.medianSec, bestResult.iqrSec,
                            lo, hi, hiSec, bestResult.totalGcCount, bestResult.heapUsedMb));
                    nmaxOut.flush();
                    System.out.printf("  [nmax ] %-9s budget=%4.1fs  n_max=%11d  median=%8.5fs  bracket=[%d, %d]%n",
                            alg, budget, bestResult.n, bestResult.medianSec, lo, hi);
                }
            }
        }
    }

    // -------------------------------------------------------------------------
    // Mode 2: Best / Average / Worst case sensitivity + n_max at 0.1 s budget
    // -------------------------------------------------------------------------

    private static void runCasesMode(String outPath) throws IOException {
        ensureParentDir(outPath);
        File file = new File(outPath);
        if (file.exists()) {
            file.delete();
        }
        String[] distributions = {"sorted", "random", "reversed"};
        for (String alg : ALGORITHMS) {
            for (String dist : distributions) {
                runCasesSingleMode(alg, dist, outPath);
            }
        }
    }

    private static void runCasesSingleMode(String alg, String dist, String outPath) throws IOException {
        ensureParentDir(outPath);
        File file = new File(outPath);
        boolean writeHeader = !file.exists() || file.length() == 0;

        try (BufferedWriter out = new BufferedWriter(new FileWriter(file, true))) {
            if (writeHeader) {
                out.write("algorithm,distribution,mode,n,reps,median_sec,iqr_sec,min_sec,max_sec,gc_count_total,heap_used_mb\n");
            }

            System.out.printf("=== Case Sensitivity (isolated): %s / %s ===%n", alg, dist);
            warmupAlgorithm(alg, dist);

            for (int n : CASE_SHARED_SIZES) {
                PointResult r = measurePoint(alg, dist, "fixed", n, 5);
                out.write(String.format("%s,%s,fixed,%d,%d,%.9f,%.9f,%.9f,%.9f,%d,%.2f%n",
                        r.algorithm, r.distribution, r.n, r.reps,
                        r.medianSec, r.iqrSec, r.minSec, r.maxSec,
                        r.totalGcCount, r.heapUsedMb));
                out.flush();
                System.out.printf("  [fixed] %-9s %-8s n=%7d  median=%8.5fs%n",
                        alg, dist, n, r.medianSec);
            }

            // Estimate n_max at a 0.1 s budget for this (algorithm, distribution) pair
            double budget = 0.1;
            int n = 4096;
            PointResult lastOk = null;
            PointResult firstOver = null;
            boolean hitCap = false;
            int distMaxN = ("insertion".equals(alg) && "sorted".equals(dist)) ? 50_000_000 : MAX_N;

            while (true) {
                PointResult r = measurePoint(alg, dist, "nmax_0.1s", n, 0);
                if (r.medianSec <= budget) {
                    lastOk = r;
                    if (n >= distMaxN) {
                        hitCap = true;
                        break;
                    }
                    long nextN = (long) n * 2L;
                    n = (nextN > distMaxN) ? distMaxN : (int) nextN;
                } else {
                    firstOver = r;
                    break;
                }
            }

            if (lastOk != null && firstOver != null && !hitCap) {
                int lo = lastOk.n;
                int hi = firstOver.n;
                for (int step = 0; step < BINARY_SEARCH_STEPS; step++) {
                    if (hi - lo <= 1) {
                        break;
                    }
                    int mid = lo + ((hi - lo) >>> 1);
                    PointResult r = measurePoint(alg, dist, "nmax_0.1s", mid, 0);
                    if (r.medianSec <= budget) {
                        lo = mid;
                        lastOk = r;
                    } else {
                        hi = mid;
                    }
                }
            }

            if (lastOk != null) {
                String tag = hitCap ? "nmax_0.1s_capped" : "nmax_0.1s";
                out.write(String.format("%s,%s,%s,%d,%d,%.9f,%.9f,%.9f,%.9f,%d,%.2f%n",
                        lastOk.algorithm, lastOk.distribution, tag, lastOk.n, lastOk.reps,
                        lastOk.medianSec, lastOk.iqrSec, lastOk.minSec, lastOk.maxSec,
                        lastOk.totalGcCount, lastOk.heapUsedMb));
                out.flush();
                System.out.printf("  [%s] %-9s %-8s n_max=%10d  median=%8.5fs%n",
                        tag, alg, dist, lastOk.n, lastOk.medianSec);
            }
        }
    }

    // -------------------------------------------------------------------------
    // Mode 3: Cold-vs-Warm JIT (must be run in a fresh JVM per algorithm)
    // -------------------------------------------------------------------------

    private static void runJitMode(String alg, int n, String outPath) throws IOException {
        ensureParentDir(outPath);
        File file = new File(outPath);
        boolean writeHeader = !file.exists() || file.length() == 0;

        int[] template = SortingAlgorithms.generateInput(n, "random");
        int[] work = new int[n];
        int invocations = 30;

        try (BufferedWriter out = new BufferedWriter(new FileWriter(file, true))) {
            if (writeHeader) {
                out.write("algorithm,n,invocation,runtime_ms,gc_count_delta,gc_time_ms_delta,checksum\n");
            }
            for (int inv = 1; inv <= invocations; inv++) {
                System.arraycopy(template, 0, work, 0, n);
                GcSnapshot gcBefore = readGc();
                long t0 = System.nanoTime();
                SortingAlgorithms.sortByName(alg, work);
                long t1 = System.nanoTime();
                GcSnapshot gcAfter = readGc();

                if (!SortingAlgorithms.isSorted(work)) {
                    throw new IllegalStateException("Unsorted result in JIT mode: " + alg);
                }
                long cs = SortingAlgorithms.checksum(work);
                CHECKSUM_SINK ^= cs;
                double ms = (t1 - t0) / 1_000_000.0;
                out.write(String.format("%s,%d,%d,%.6f,%d,%d,%d%n",
                        alg, n, inv, ms,
                        gcAfter.count - gcBefore.count,
                        gcAfter.timeMs - gcBefore.timeMs,
                        cs));
                out.flush();
            }
        }
        System.out.printf("=== JIT Cold-vs-Warm complete: %s (n=%d, %d invocations) ===%n",
                alg, n, invocations);
    }

    // -------------------------------------------------------------------------
    // Mode 4: Operation counting (separate from timed runs)
    // -------------------------------------------------------------------------

    private static void runOpCountsMode(String outPath) throws IOException {
        ensureParentDir(outPath);
        String[] distributions = {"random", "sorted", "reversed"};

        try (BufferedWriter out = new BufferedWriter(new FileWriter(outPath))) {
            out.write("algorithm,distribution,n,comparisons,array_writes,loop_iterations\n");
            for (String alg : ALGORITHMS) {
                for (String dist : distributions) {
                    for (int n : OPCOUNT_SIZES) {
                        int[] data = SortingAlgorithms.generateInput(n, dist);
                        SortingAlgorithms.OpCounts ops = SortingAlgorithms.sortCountedByName(alg, data);
                        if (!SortingAlgorithms.isSorted(data)) {
                            throw new IllegalStateException("Unsorted result in opcounts: " + alg);
                        }
                        out.write(String.format("%s,%s,%d,%d,%d,%d%n",
                                alg, dist, n, ops.comparisons, ops.arrayWrites, ops.loopIterations));
                    }
                }
            }
        }
        System.out.println("=== Operation counts written to " + outPath + " ===");
    }

    // -------------------------------------------------------------------------
    // Helpers
    // -------------------------------------------------------------------------

    private static void warmupAlgorithm(String alg, String dist) {
        int[] warmSizes = {4_096, 16_384};
        for (int wn : warmSizes) {
            int[] template = SortingAlgorithms.generateInput(wn, dist);
            int[] work = new int[wn];
            int reps = (wn == 4_096) ? 10 : 5;
            for (int r = 0; r < reps; r++) {
                System.arraycopy(template, 0, work, 0, wn);
                SortingAlgorithms.sortByName(alg, work);
                CHECKSUM_SINK ^= SortingAlgorithms.checksum(work);
            }
        }
    }

    private static PointResult measurePoint(String alg, String dist, String phase, int n, int forcedReps) {
        if (n >= 1_000_000) {
            System.gc();
        }
        int[] template = SortingAlgorithms.generateInput(n, dist);
        int[] work = new int[n];

        // One untimed probe (unless forcedReps is given) to pick repetition count cleanly.
        int reps = forcedReps;
        if (reps <= 0) {
            System.arraycopy(template, 0, work, 0, n);
            long p0 = System.nanoTime();
            SortingAlgorithms.sortByName(alg, work);
            long p1 = System.nanoTime();
            CHECKSUM_SINK ^= SortingAlgorithms.checksum(work);
            double probeSec = (p1 - p0) / 1e9;
            if (probeSec < 0.02) {
                reps = 9;
            } else if (probeSec < 0.5) {
                reps = 5;
            } else {
                reps = 3;
            }
        }

        double[] times = new double[reps];
        long totalGcCount = 0L;
        long totalGcTimeMs = 0L;
        long lastChecksum = 0L;

        for (int i = 0; i < reps; i++) {
            System.arraycopy(template, 0, work, 0, n);
            GcSnapshot gcBefore = readGc();
            long t0 = System.nanoTime();
            SortingAlgorithms.sortByName(alg, work);
            long t1 = System.nanoTime();
            GcSnapshot gcAfter = readGc();

            if (!SortingAlgorithms.isSorted(work)) {
                throw new IllegalStateException("Unsorted output for " + alg + " n=" + n);
            }
            lastChecksum = SortingAlgorithms.checksum(work);
            CHECKSUM_SINK ^= lastChecksum;

            times[i] = (t1 - t0) / 1e9;
            totalGcCount += (gcAfter.count - gcBefore.count);
            totalGcTimeMs += (gcAfter.timeMs - gcBefore.timeMs);
        }

        Runtime rt = Runtime.getRuntime();
        double heapUsedMb = (rt.totalMemory() - rt.freeMemory()) / (1024.0 * 1024.0);

        // Help GC reclaim large arrays promptly before the next size.
        template = null;
        work = null;

        Arrays.sort(times);
        double median = percentile(times, 50.0);
        double q25 = percentile(times, 25.0);
        double q75 = percentile(times, 75.0);
        double iqr = q75 - q25;

        return new PointResult(alg, dist, phase, n, reps, median, iqr, times[0], times[reps - 1],
                totalGcCount, totalGcTimeMs, heapUsedMb, lastChecksum);
    }

    private static double percentile(double[] sorted, double p) {
        if (sorted.length == 1) {
            return sorted[0];
        }
        double idx = (p / 100.0) * (sorted.length - 1);
        int lo = (int) Math.floor(idx);
        int hi = (int) Math.ceil(idx);
        if (lo == hi) {
            return sorted[lo];
        }
        double frac = idx - lo;
        return sorted[lo] * (1.0 - frac) + sorted[hi] * frac;
    }

    private static GcSnapshot readGc() {
        long count = 0L;
        long timeMs = 0L;
        for (GarbageCollectorMXBean bean : GC_BEANS) {
            long c = bean.getCollectionCount();
            long t = bean.getCollectionTime();
            if (c >= 0) {
                count += c;
            }
            if (t >= 0) {
                timeMs += t;
            }
        }
        return new GcSnapshot(count, timeMs);
    }

    private static void writePoint(BufferedWriter out, PointResult r) throws IOException {
        out.write(String.format("%s,%s,%s,%d,%d,%.9f,%.9f,%.9f,%.9f,%d,%d,%.2f,%d%n",
                r.algorithm, r.distribution, r.phase, r.n, r.reps,
                r.medianSec, r.iqrSec, r.minSec, r.maxSec,
                r.totalGcCount, r.totalGcTimeMs, r.heapUsedMb, r.checksum));
        out.flush();
    }

    private static void ensureParentDir(String path) {
        File parent = new File(path).getParentFile();
        if (parent != null && !parent.exists()) {
            parent.mkdirs();
        }
    }
}
