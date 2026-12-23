package sk.open.mnetcast.jungle.simulator.api.session

import kotlinx.serialization.Serializable
import kotlinx.serialization.SerializationException
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonElement
import kotlinx.serialization.json.JsonNull
import kotlinx.serialization.json.JsonObject
import sk.open.mnetcast.jungle.simulator.api.dto.apiJson
import sk.open.mnetcast.jungle.simulator.settings.ApplicationSettings
import sk.open.mnetcast.jungle.simulator.settings.EnvironmentSettings
import sk.open.mnetcast.jungle.simulator.settings.GeneratorSettings

/**
 * The settings one session is built from: the server's, with the overrides of its create request applied. They are
 * fixed for the session's lifetime. The server-wide settings (`api`, `parallel`, `logging`) are not among them.
 *
 * @property generators the profiles the session's topology and state were generated with.
 * @property environment the policy of the session's environment. Its reward weights are those the session started with;
 * a calibration replaces the weights in use, not this setting.
 */
@Serializable
data class SessionSettings(
    val generators: GeneratorSettings = GeneratorSettings(),
    val environment: EnvironmentSettings = EnvironmentSettings(),
) {
    companion object {
        /** Unlike [apiJson], refuses unknown fields, so that a misspelt or server-wide setting is not silently ignored. */
        private val strictJson = Json

        /**
         * The settings of [server] with [overrides] on top: a JSON object of the shape of [SessionSettings] holding only
         * the fields to change. Objects are merged field by field; anything else, lists included, is replaced whole.
         *
         * @throws IllegalArgumentException when an override is unknown, of the wrong type or out of its range.
         */
        fun of(
            server: ApplicationSettings,
            overrides: JsonElement? = null,
        ): SessionSettings {
            val base = SessionSettings(server.generators, server.environment)
            if (overrides == null || overrides is JsonNull) return base
            require(overrides is JsonObject) { "'settings' must be a JSON object" }
            val merged = merge(encode(base), overrides)
            return try {
                strictJson.decodeFromJsonElement(serializer(), merged)
            } catch (e: IllegalArgumentException) {
                // Only the first line: the rest is advice on the parser's configuration and a dump of the input.
                throw IllegalArgumentException("Bad 'settings': ${e.message?.lineSequence()?.first()}", e)
            }
        }

        /** [settings] as JSON; failing to write the server's own settings is not the client's error. */
        private fun encode(settings: SessionSettings): JsonElement =
            try {
                apiJson.encodeToJsonElement(serializer(), settings)
            } catch (e: SerializationException) {
                throw IllegalStateException("The server's settings cannot be written as JSON", e)
            }

        private fun merge(
            base: JsonElement?,
            override: JsonElement,
        ): JsonElement =
            if (base is JsonObject && override is JsonObject) {
                JsonObject(base + override.mapValues { (name, value) -> merge(base[name], value) })
            } else {
                override
            }
    }
}
