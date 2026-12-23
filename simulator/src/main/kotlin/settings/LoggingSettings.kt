package sk.open.mnetcast.jungle.simulator.settings

import kotlinx.serialization.Serializable

/** The least severe entries that are logged. */
enum class LogLevel {
    TRACE,
    DEBUG,
    INFO,
    WARN,
    ERROR,
    OFF,
}

/**
 * What the process logs. The logging library reads `MNETCAST_LOG_LEVEL` itself, before any settings are loaded, and
 * keeps that level; this model validates the variable and shows it among the other settings.
 *
 * @property level the least severe entries that are logged.
 */
@Serializable
data class LoggingSettings(
    val level: LogLevel = LogLevel.INFO,
)
