package sk.open.mnetcast.jungle.simulator.runtime

/** System property that turns parallel evaluation on or off (`true` / `false`, default `true`). */
const val PARALLEL_PROPERTY = "sk.open.mnetcast.jungle.simulator.parallelEvaluation"

/** Fewest elements for which [parallelMap] runs in parallel. */
private const val PARALLEL_ELEMENTS = 32

/**
 * [map], on the common fork-join pool when there are at least 32 elements, unless the system property
 * [PARALLEL_PROPERTY] is `false`. For independent computations on immutable inputs (and thread-safe memos): the
 * result, in element order, is the same either way. Size the pool with
 * `java.util.concurrent.ForkJoinPool.common.parallelism`; turn parallel evaluation off when environments already
 * run one per core.
 */
internal fun <T, R> List<T>.parallelMap(transform: (T) -> R): List<R> =
    if (size >= PARALLEL_ELEMENTS && System.getProperty(PARALLEL_PROPERTY) != "false") {
        parallelStream().map(transform).toList()
    } else {
        map(transform)
    }
