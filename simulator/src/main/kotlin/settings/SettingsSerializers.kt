package sk.open.mnetcast.jungle.simulator.settings

import kotlinx.serialization.KSerializer
import kotlinx.serialization.builtins.ListSerializer
import kotlinx.serialization.builtins.nullable
import kotlinx.serialization.descriptors.PrimitiveKind
import kotlinx.serialization.descriptors.PrimitiveSerialDescriptor
import kotlinx.serialization.descriptors.SerialDescriptor
import kotlinx.serialization.encoding.Decoder
import kotlinx.serialization.encoding.Encoder
import sk.open.mnetcast.jungle.simulator.units.Bandwidth
import sk.open.mnetcast.jungle.simulator.units.DataSize
import sk.open.mnetcast.jungle.simulator.units.Length
import sk.open.mnetcast.jungle.simulator.units.PacketRate
import kotlin.time.Duration

object BandwidthSerializer : KSerializer<Bandwidth> {
    override val descriptor: SerialDescriptor =
        PrimitiveSerialDescriptor("sk.open.mnetcast.jungle.simulator.units.Bandwidth", PrimitiveKind.LONG)

    override fun deserialize(decoder: Decoder): Bandwidth = Bandwidth(decoder.decodeLong())

    override fun serialize(
        encoder: Encoder,
        value: Bandwidth,
    ) = encoder.encodeLong(value.bitsPerSecond)
}

object DataSizeSerializer : KSerializer<DataSize> {
    override val descriptor: SerialDescriptor =
        PrimitiveSerialDescriptor("sk.open.mnetcast.jungle.simulator.units.DataSize", PrimitiveKind.LONG)

    override fun deserialize(decoder: Decoder): DataSize = DataSize(decoder.decodeLong())

    override fun serialize(
        encoder: Encoder,
        value: DataSize,
    ) = encoder.encodeLong(value.bytes)
}

object LengthSerializer : KSerializer<Length> {
    override val descriptor: SerialDescriptor =
        PrimitiveSerialDescriptor("sk.open.mnetcast.jungle.simulator.units.Length", PrimitiveKind.LONG)

    override fun deserialize(decoder: Decoder): Length = Length(decoder.decodeLong())

    override fun serialize(
        encoder: Encoder,
        value: Length,
    ) = encoder.encodeLong(value.millimeters)
}

object PacketRateSerializer : KSerializer<PacketRate> {
    override val descriptor: SerialDescriptor =
        PrimitiveSerialDescriptor("sk.open.mnetcast.jungle.simulator.units.PacketRate", PrimitiveKind.LONG)

    override fun deserialize(decoder: Decoder): PacketRate = PacketRate(decoder.decodeLong())

    override fun serialize(
        encoder: Encoder,
        value: PacketRate,
    ) = encoder.encodeLong(value.packetsPerSecond)
}

object DurationSerializer : KSerializer<Duration> {
    override val descriptor: SerialDescriptor =
        PrimitiveSerialDescriptor("sk.open.mnetcast.jungle.simulator.settings.DurationString", PrimitiveKind.STRING)

    override fun deserialize(decoder: Decoder): Duration = Duration.parse(decoder.decodeString())

    override fun serialize(
        encoder: Encoder,
        value: Duration,
    ) = encoder.encodeString(value.toString())
}

object FloatingRangeSerializer : KSerializer<ClosedFloatingPointRange<Double>> {
    override val descriptor: SerialDescriptor =
        PrimitiveSerialDescriptor("kotlin.ranges.ClosedFloatingPointRange<Double>", PrimitiveKind.STRING)

    override fun deserialize(decoder: Decoder): ClosedFloatingPointRange<Double> {
        val endpoints = decoder.decodeString().split("..")
        require(endpoints.size == 2) { "Expected two range endpoints separated by '..'" }
        val start = endpoints[0].toDouble()
        val end = endpoints[1].toDouble()
        require(start.isFinite() && end.isFinite() && start <= end) { "Range endpoints must be finite and ordered" }
        return start..end
    }

    override fun serialize(
        encoder: Encoder,
        value: ClosedFloatingPointRange<Double>,
    ) = encoder.encodeString("${value.start}..${value.endInclusive}")
}

object NullableBandwidthListSerializer : KSerializer<List<Bandwidth?>> {
    private val delegate = ListSerializer(BandwidthSerializer.nullable)

    override val descriptor: SerialDescriptor = delegate.descriptor

    override fun deserialize(decoder: Decoder): List<Bandwidth?> = delegate.deserialize(decoder)

    override fun serialize(
        encoder: Encoder,
        value: List<Bandwidth?>,
    ) = delegate.serialize(encoder, value)
}
