package sk.open.topology.generator.state

/** Named sampling bounds, profile defaults, and identifier formats for network-state generation. */
internal object NetworkStateGeneratorSettings {
    const val MINIMUM_INTERFACE_LOAD_FRACTION = 0.0
    const val MAXIMUM_INTERFACE_LOAD_FRACTION = 1.0
    const val MINIMUM_STREAM_COUNT = 0
    const val MINIMUM_SUBSCRIBER_MEAN = 0.0
    const val MINIMUM_REPLICATION_POINT_MEAN = 1.0
    const val MINIMUM_TARGET_COUNT = 1
    const val MINIMUM_ENDPOINT_PORT_COUNT = 3
    const val MINIMUM_RECEIVER_COUNT = 2
    const val MINIMUM_REPLICATION_BRANCH_FANOUT = 2
    const val EXTRA_RECEIVER_PER_REPLICATION_POINT = 1L

    const val MINIMUM_POSITIVE_SAMPLE = 1.0
    const val MINIMUM_PACKET_SIZE_BYTES = 64.0
    const val MINIMUM_DSCP = 0.0
    const val MAXIMUM_DSCP = 63.0
    const val MINIMUM_BURST_PACKETS = 1.0
    const val MAXIMUM_BURST_PACKETS = 16.0
    const val MEAN_QUEUE_WEIGHT = 1.0
    const val MINIMUM_QUEUE_WEIGHT = 0.0
    const val MINIMUM_QUEUE_RATE_BITS_PER_SECOND = 0L
    val MAXIMUM_QUEUE_WEIGHT = Double.MAX_VALUE
    val MAXIMUM_INTEGER_SAMPLE = Int.MAX_VALUE.toDouble()
    val MAXIMUM_LONG_SAMPLE = Long.MAX_VALUE.toDouble()

    const val STREAM_BANDWIDTH_VARIATION = 0.20
    const val STREAM_PACKET_VARIATION = 0.10
    const val DSCP_VARIATION = 5.0
    const val BURST_PACKET_MEAN = 4.0
    const val BURST_PACKET_VARIATION = 1.0
    const val PEAK_RATE_FACTOR = 1.50
    const val PEAK_RATE_VARIATION = 0.15
    const val DEFAULT_DELAY_NANOSECONDS = 5_000_000.0
    const val DELAY_VARIATION = 0.20
    const val DEFAULT_BACKGROUND_PACKET_BYTES = 500.0
    const val BACKGROUND_PACKET_VARIATION = 0.20
    const val INTERFACE_LOAD_VARIATION = 0.15
    const val COUNT_VARIATION = 0.25
    const val QUEUE_WEIGHT_VARIATION = 0.35
    const val BACKGROUND_BURST_VARIATION = 0.25
    const val BACKGROUND_BURST_DIVISOR = 8_000L

    const val FIRST_STREAM_NUMBER = 1
    const val GENERATED_STREAM_ID_PREFIX = "generated-stream-"
    const val GENERATED_STREAM_ID_WIDTH = 5
    const val GENERATED_STREAM_GROUP_PREFIX = "ff3e::"
    const val GENERATED_STREAM_SOURCE_PREFIX = "2001:db8::"
    const val GENERATED_ADDRESS_RADIX = 16
    const val GENERATED_STREAM_ID_PADDING = '0'
}
