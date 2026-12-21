package sk.open.mnetcast.jungle.simulator.generator.state

/**
 * A class of background (non-modelled) traffic and its share of a port's background. The class is marked with
 * [dscp], so each port's QoS policy puts it in the queue that marking maps to
 * ([sk.open.mnetcast.jungle.simulator.model.QosPolicy.queueFor]), the default queue if none; classes in the same queue add up.
 *
 * Example: 3 % of the background is voice, marked EF:
 * ```
 * BackgroundClass("voice", dscp = 46, share = 0.03)
 * ```
 *
 * @property name label, for reports and tests.
 * @property dscp DSCP the traffic is marked with; 0..63.
 * @property share relative share of a port's background; positive. Shares need not add up to 1, they are
 * normalised over the mix.
 */
data class BackgroundClass(
    val name: String,
    val dscp: Int,
    val share: Double,
) {
    init {
        require(name.isNotBlank()) { "Background class name must not be blank" }
        require(dscp in 0..63) { "Background class $name: DSCP must be in 0..63" }
        require(share.isFinite() && share > 0.0) { "Background class $name: share must be positive" }
    }

    companion object {
        /** Internet and other unmarked traffic. */
        val BEST_EFFORT = BackgroundClass("best-effort", dscp = 0, share = 0.72)

        /** Enterprise and transactional data (AF21). */
        val BUSINESS = BackgroundClass("business", dscp = 18, share = 0.18)

        /** Video conferencing and multicast not modelled as streams (AF41); competes with the modelled streams. */
        val VIDEO = BackgroundClass("video", dscp = 34, share = 0.06)

        /** Voice (EF). */
        val VOICE = BackgroundClass("voice", dscp = 46, share = 0.025)

        /** Routing protocols and network management (CS6). */
        val NETWORK_CONTROL = BackgroundClass("network-control", dscp = 48, share = 0.015)

        /**
         * A typical service-provider mix: mostly best effort, a fifth business data, a little video, and 4 % voice and
         * control, which together stay well within a priority queue's shaper (5 % of the port by default).
         */
        val DEFAULT_MIX = listOf(BEST_EFFORT, BUSINESS, VIDEO, VOICE, NETWORK_CONTROL)
    }
}
