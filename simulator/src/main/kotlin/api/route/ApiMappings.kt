package sk.open.mnetcast.jungle.simulator.api.route

import sk.open.mnetcast.jungle.simulator.api.dto.ActionCodec
import sk.open.mnetcast.jungle.simulator.api.dto.ActionsInfo
import sk.open.mnetcast.jungle.simulator.api.dto.CalibrationInfo
import sk.open.mnetcast.jungle.simulator.api.dto.ControlStateInfo
import sk.open.mnetcast.jungle.simulator.api.dto.FeatureTableInfo
import sk.open.mnetcast.jungle.simulator.api.dto.FindingInfo
import sk.open.mnetcast.jungle.simulator.api.dto.ForwardingEntryInfo
import sk.open.mnetcast.jungle.simulator.api.dto.IntentInfo
import sk.open.mnetcast.jungle.simulator.api.dto.InterfaceInfo
import sk.open.mnetcast.jungle.simulator.api.dto.LinkInfo
import sk.open.mnetcast.jungle.simulator.api.dto.MaskInfo
import sk.open.mnetcast.jungle.simulator.api.dto.MulticastPolicyInfo
import sk.open.mnetcast.jungle.simulator.api.dto.NetworkSummaryInfo
import sk.open.mnetcast.jungle.simulator.api.dto.ObservationInfo
import sk.open.mnetcast.jungle.simulator.api.dto.ReceiverQualityInfo
import sk.open.mnetcast.jungle.simulator.api.dto.ReconfigurationInfo
import sk.open.mnetcast.jungle.simulator.api.dto.RewardInfo
import sk.open.mnetcast.jungle.simulator.api.dto.RouterInfo
import sk.open.mnetcast.jungle.simulator.api.dto.RpfOverrideInfo
import sk.open.mnetcast.jungle.simulator.api.dto.SessionInfo
import sk.open.mnetcast.jungle.simulator.api.dto.StateInfo
import sk.open.mnetcast.jungle.simulator.api.dto.StreamDetailInfo
import sk.open.mnetcast.jungle.simulator.api.dto.StreamInfo
import sk.open.mnetcast.jungle.simulator.api.dto.TopologyInfo
import sk.open.mnetcast.jungle.simulator.api.dto.TransitionInfo
import sk.open.mnetcast.jungle.simulator.api.session.MaskWithReasons
import sk.open.mnetcast.jungle.simulator.api.session.SimulationSession
import sk.open.mnetcast.jungle.simulator.env.FeatureTable
import sk.open.mnetcast.jungle.simulator.env.Observation
import sk.open.mnetcast.jungle.simulator.env.Reconfiguration
import sk.open.mnetcast.jungle.simulator.env.RewardBreakdown
import sk.open.mnetcast.jungle.simulator.env.RewardCalibrationResult
import sk.open.mnetcast.jungle.simulator.env.StateMetrics
import sk.open.mnetcast.jungle.simulator.env.Transition
import sk.open.mnetcast.jungle.simulator.model.Router
import sk.open.mnetcast.jungle.simulator.model.Topology
import sk.open.mnetcast.jungle.simulator.runtime.MulticastControlState
import sk.open.mnetcast.jungle.simulator.runtime.MulticastForwardingEntry
import sk.open.mnetcast.jungle.simulator.runtime.MulticastIntent
import sk.open.mnetcast.jungle.simulator.runtime.MulticastPolicy
import sk.open.mnetcast.jungle.simulator.runtime.MulticastStream
import sk.open.mnetcast.jungle.simulator.runtime.QosFinding
import sk.open.mnetcast.jungle.simulator.runtime.ReceiverQuality
import sk.open.mnetcast.jungle.simulator.runtime.Severity
import kotlin.time.Duration

/*
 * Maps the simulator's objects to the API's DTOs. Sets are sorted on the way out so that every response is stable.
 */

internal fun SimulationSession.info(): SessionInfo =
    SessionInfo(
        topology = topology.name,
        routers = topology.routers.size,
        links = topology.links.size,
        rendezvousPointCandidates = topology.rendezvousPointCandidates.size,
        streams = state.streams.size,
        version = version,
        calibrated = isCalibrated,
    )

internal fun SimulationSession.stateInfo(): StateInfo {
    val metrics = metrics()
    return StateInfo(
        version = version,
        streams = state.streams.size,
        viewers = metrics.summary.viewers,
        summary = metrics.summaryInfo(),
        policy = state.multicastPolicy.info(),
    )
}

internal fun SimulationSession.actionsInfo(): ActionsInfo =
    ActionsInfo(
        size = actionSpace.size,
        actions = actionSpace.actions.mapIndexed { i, action -> ActionCodec.info(i, action) },
    )

internal fun SimulationSession.streamsInfo(): List<StreamInfo> = state.streams.mapIndexed { i, stream -> stream.info(i) }

internal fun SimulationSession.transitionInfo(
    transition: Transition,
    committed: Boolean,
): TransitionInfo =
    TransitionInfo(
        version = version,
        committed = committed,
        action = ActionCodec.info(actionSpace.indexOf(transition.action), transition.action),
        reward = transition.reward.info(),
        reconfiguration = transition.reconfiguration.info(),
        metrics = transition.metrics.summaryInfo(),
    )

internal fun SimulationSession.streamDetail(
    streamId: String,
    findings: Boolean,
): StreamDetailInfo {
    val state = state
    val index = state.streams.indexOfFirst { it.id == streamId }
    if (index < 0) throw NoSuchElementException("No stream '$streamId'")
    val stream = state.streams[index]
    val report = metrics().reports[index]
    return StreamDetailInfo(
        index = index,
        id = stream.id,
        group = stream.group,
        source = stream.source,
        bandwidthBps = stream.bandwidth.bitsPerSecond,
        packetSizeBytes = stream.packetSize.bytes,
        dscp = stream.dscp,
        burstBytes = stream.burst.bytes,
        peakRateBps = stream.peakRate?.bitsPerSecond,
        maxDelay = stream.maxDelay?.toString(),
        intent = stream.intent?.info(),
        forwarding = stream.forwarding.map { it.info() },
        controlState = stream.controlState.map { it.info() },
        quality = report.quality.map { it.info() },
        errors = report.errors.size,
        warnings = report.findings.count { it.severity == Severity.WARNING },
        findings =
            if (findings) {
                report.findings.map { it.info() }
            } else {
                null
            },
    )
}

internal fun Topology.info(): TopologyInfo =
    TopologyInfo(
        name = name,
        rendezvousPointCandidates = rendezvousPointCandidates,
        routers = routers.map { it.info(this) },
        links =
            links.map { link ->
                LinkInfo(
                    id = link.id,
                    a = link.a.toString(),
                    b = link.b.toString(),
                    capacityBps = capacityOf(link).bitsPerSecond,
                    delay = link.delay.toString(),
                    metricFromA = metricOf(link, link.a.routerId),
                    metricFromB = metricOf(link, link.b.routerId),
                    bundle = link.bundle,
                )
            },
    )

internal fun Router.info(topology: Topology): RouterInfo =
    RouterInfo(
        id = id,
        site = site,
        rendezvousPointCandidate = rendezvousPointCandidate,
        interfaces =
            interfaces.map { iface ->
                InterfaceInfo(
                    name = iface.name,
                    speedBps = iface.speed.bitsPerSecond,
                    shapingRateBps = iface.shapingRate?.bitsPerSecond,
                    subscribers = iface.subscribers,
                    transitProvider = iface.transitProvider,
                    linked = topology.linkAt(ref(iface.name)) != null,
                )
            },
    )

internal fun StateMetrics.summaryInfo(): NetworkSummaryInfo =
    NetworkSummaryInfo(
        maxLinkUtilization = summary.maxLinkUtilization,
        p95LinkUtilization = summary.p95LinkUtilization,
        multicastLinkBandwidthBps = summary.multicastLinkBandwidth.bitsPerSecond,
        activeRendezvousPoints = summary.activeRendezvousPoints.sorted(),
        viewers = summary.viewers,
        lostViewers = summary.lostViewers,
        viewerLossRate = summary.viewerLossRate,
        viewersOverBudget = summary.viewersOverBudget,
        unprotectedViewers = summary.unprotectedViewers,
        minReplicationHeadroom = summary.minReplicationHeadroom,
        minStateTableHeadroom = summary.minStateTableHeadroom,
        maxUtilization = maxUtilization,
    )

internal fun MulticastPolicy.info(): MulticastPolicyInfo =
    MulticastPolicyInfo(
        mofrr = mofrr.sorted(),
        sptThresholds = sptThresholds.entries.sortedBy { it.key }.associate { (router, threshold) -> router to threshold.bitsPerSecond },
        rpfOverrides = rpfOverrides.map { RpfOverrideInfo(it.router, it.upstream, it.neighbor) },
    )

internal fun MulticastStream.info(index: Int): StreamInfo {
    val intent = intent
    return StreamInfo(
        index = index,
        id = id,
        group = group,
        source = source,
        bandwidthBps = bandwidth.bitsPerSecond,
        packetSizeBytes = packetSize.bytes,
        dscp = dscp,
        maxDelay = maxDelay?.toString(),
        viewers = intent?.totalViewers ?: 0,
        receivers = intent?.receivers?.size ?: 0,
        sourcePort = intent?.sourcePort?.toString(),
        rendezvousPoint = intent?.rendezvousPoint,
        bidirectional = intent?.bidirectional ?: false,
        treeRouters = forwarding.size,
        replicationPoints = replicationPoints.sorted(),
    )
}

internal fun MulticastIntent.info(): IntentInfo =
    IntentInfo(
        sourcePort = sourcePort.toString(),
        receivers = receivers.map { it.toString() }.sorted(),
        viewers = viewers.entries.associate { (receiver, viewers) -> receiver.toString() to viewers },
        rendezvousPoint = rendezvousPoint,
        bidirectional = bidirectional,
    )

internal fun MulticastForwardingEntry.info(): ForwardingEntryInfo =
    ForwardingEntryInfo(
        router = routerId,
        incoming = incoming,
        outgoing = outgoing.sorted(),
        kind = kind.name,
        standby = standby,
    )

internal fun MulticastControlState.info(): ControlStateInfo =
    ControlStateInfo(
        router = routerId,
        kind = kind.name,
        outgoing = outgoing.sorted(),
    )

internal fun ReceiverQuality.info(): ReceiverQualityInfo =
    ReceiverQualityInfo(
        receiver = receiver.toString(),
        reached = reached,
        expectedDelayNanos = expectedDelay.finiteNanos(),
        jitterNanos = jitter.finiteNanos(),
        lossRate = lossRate,
        viewers = viewers,
        withinBudget = withinBudget,
    )

internal fun QosFinding.info(): FindingInfo =
    FindingInfo(
        code = code.name,
        severity = severity.name,
        at = at.toString(),
        magnitude = magnitude.takeIf { it.isFinite() },
        message = message,
    )

internal fun Observation.info(): ObservationInfo =
    ObservationInfo(
        routers = routers.info(),
        links = links.info(),
        streams = streams.info(),
        global = global.info(),
        linkEnds = linkEnds.toList(),
        streamSources = streamSources.toList(),
        streamRendezvousPoints = streamRendezvousPoints.toList(),
        treeEntries = treeEntries.toList(),
        treeFanOut = treeFanOut.toList(),
        rpfOverrides = rpfOverrides.toList(),
    )

internal fun FeatureTable.info(): FeatureTableInfo = FeatureTableInfo(names, rows, columns, values.toList())

internal fun MaskWithReasons.info(): MaskInfo =
    MaskInfo(
        size = mask.size,
        mask = mask.toList(),
        reasons = reasons.mapKeys { it.key.toString() }.mapValues { it.value.name },
    )

internal fun RewardBreakdown.info(): RewardInfo =
    RewardInfo(
        loss = loss,
        delay = delay,
        jitter = jitter,
        efficiency = efficiency,
        headroom = headroom,
        reconfiguration = reconfiguration,
        protection = protection,
        switchover = switchover,
        total = total,
    )

internal fun Reconfiguration.info(): ReconfigurationInfo =
    ReconfigurationInfo(
        changedStreams = changedStreams.sorted(),
        changedRouters = routers.sorted(),
        addedEntries = addedEntries,
        removedEntries = removedEntries,
        modifiedEntries = modifiedEntries,
        controlStateChanges = controlStateChanges,
        configuredRouters = configuredRouters.sorted(),
    )

internal fun RewardCalibrationResult.info(): CalibrationInfo =
    CalibrationInfo(
        weights = weights,
        change = change.entries.sortedBy { it.key.ordinal }.associate { (term, rms) -> term.name to rms },
        uncalibrated = uncalibrated.map { it.name },
        transitions = transitions,
    )

/** The duration in nanoseconds, or `null` when it is infinite (an unreached receiver). */
private fun Duration.finiteNanos(): Double? = if (isFinite()) inWholeNanoseconds.toDouble() else null
