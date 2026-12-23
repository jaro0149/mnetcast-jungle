package sk.open.mnetcast.jungle.simulator.logging

import sk.open.mnetcast.jungle.simulator.runtime.parallelMap
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertNull

class LogSessionTest {
    @Test
    fun `the session is restored after the block, changed or failed`() {
        assertNull(logSession)
        withLogSession("outer") {
            withLogSession("inner") { assertEquals("inner", logSession) }
            assertEquals("outer", logSession)
            withLogSession(null) {
                assertNull(logSession)
                logSession = "created"
            }
            assertEquals("outer", logSession)
            assertFailsWith<IllegalStateException> { withLogSession("failing") { error("failed") } }
            assertEquals("outer", logSession)
        }
        assertNull(logSession)
    }

    @Test
    fun `parallel work carries the session of its caller, or none`() {
        val elements = List(5_000) { it }
        listOf("first", "second", null).forEach { session ->
            val seen = withLogSession(session) { elements.parallelMap { logSession } }
            assertEquals(setOf(session), seen.toSet())
        }
    }

    @Test
    fun `client text stays on one line`() {
        assertEquals("a b c", "a\r\nb\tc".onOneLine())
    }
}
