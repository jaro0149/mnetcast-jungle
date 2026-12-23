package sk.open.mnetcast.jungle.simulator.logging

import org.tinylog.ThreadContext

/** The key of the session id in tinylog's thread context; the log format in `tinylog.properties` names it too. */
private const val SESSION_KEY = "session"

/** The session id that starts this thread's log lines; `null` outside a REST session, logged as `no-session`. */
internal var logSession: String?
    get() = ThreadContext.get(SESSION_KEY)
    set(id) = if (id == null) ThreadContext.remove(SESSION_KEY) else ThreadContext.put(SESSION_KEY, id)

/**
 * Runs [block] with [id] as this thread's [logSession], then restores the previous one, also when [block] changed it.
 * Pooled threads need this for `null` too: a new thread inherits the session of the thread that started it.
 */
internal inline fun <T> withLogSession(
    id: String?,
    block: () -> T,
): T {
    val previous = logSession
    if (previous != id) logSession = id
    try {
        return block()
    } finally {
        if (logSession != previous) logSession = previous
    }
}

private val CONTROL_CHARACTERS = Regex("\\p{Cntrl}+")

/** This text on one line, for logging what a client sent: line breaks in it cannot pass for log entries. */
internal fun String.onOneLine(): String = replace(CONTROL_CHARACTERS, " ")
