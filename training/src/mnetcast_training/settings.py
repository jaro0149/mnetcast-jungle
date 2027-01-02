# Copyright (c) 2026 Jaroslav Tóth
"""Settings of the training component.

Every default is in ``defaults.toml``; the classes here have none, so a value missing there fails at startup.
Environment variables that start with ``MNETCAST_TRAINING_`` override the defaults, with ``__`` between a section and
its value, and a ``.env`` file in the working directory may hold them. The environment wins over the file.
"""

from __future__ import annotations

import os
from itertools import pairwise
from pathlib import Path
from typing import Annotated, Literal, Self, override

from pydantic import (
    AnyHttpUrl,
    BaseModel,
    ConfigDict,
    Field,
    NonNegativeFloat,
    NonNegativeInt,
    PositiveFloat,
    PositiveInt,
    model_validator,
)
from pydantic_settings import (
    BaseSettings,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
    TomlConfigSettingsSource,
)

ENV_PREFIX = "MNETCAST_TRAINING_"
ENV_SECTION_DELIMITER = "__"
type DeviceName = Literal["auto", "cpu", "cuda"]

DEFAULTS_FILE = Path(__file__).with_name("defaults.toml")


class Section(BaseModel):
    """A group of settings: immutable, and an unknown name in it is an error."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class PathSettings(Section):
    """Where files are kept; relative paths start at the working directory."""

    data: Path = Field(description="Stored scenarios and episodes")
    runs: Path = Field(description="Settings, metrics, checkpoints and plots of each run")


class SimulatorSettings(Section):
    """How the simulator's REST API is reached and used."""

    url: AnyHttpUrl = Field(description="Address of the simulator, without the API path")
    parallel_sessions: PositiveInt = Field(description="Sessions stepped at the same time")
    connect_timeout_seconds: PositiveFloat = Field(description="Longest wait for a connection")
    request_timeout_seconds: PositiveFloat = Field(description="Longest wait for an answer")
    create_timeout_seconds: PositiveFloat = Field(description="Longest wait for creating or calibrating a session")
    retries: NonNegativeInt = Field(description="How often a call that may be repeated is repeated after a failure")
    retry_delay_seconds: NonNegativeFloat = Field(description="Wait before each repetition")
    forget_session_after_seconds: PositiveFloat = Field(
        description="How long later runs look for a session that was asked for and never seen"
    )


class ScenarioSettings(Section):
    """Which networks are generated."""

    min_routers: PositiveInt = Field(description="Smallest network accepted")
    max_routers: PositiveInt = Field(description="Largest network accepted")
    max_attempts: PositiveInt = Field(description="Maximum generated candidates per sampled scenario")
    mean_interface_load: Annotated[float, Field(gt=0, le=1)] = Field(
        description="Mean background load of the edge ports, above 0 and at most 1"
    )
    streams_per_router: Annotated[float, Field(gt=0, allow_inf_nan=False)] = Field(
        description="Target number of multicast streams per target router"
    )
    mean_stream_bandwidth_bps: PositiveInt = Field(description="Mean bandwidth of a multicast stream, in bit/s")
    mean_subscribers_per_stream: Annotated[float, Field(gt=0, allow_inf_nan=False)] = Field(
        description="Mean receiver count target of a multicast stream"
    )
    mean_replication_points_per_stream: Annotated[float, Field(ge=1, allow_inf_nan=False)] = Field(
        description="Mean replication-point target of a multicast stream"
    )
    rpf_overrides: bool = Field(description="Offer the RPF override actions")
    rpf_overrides_behind_loss_only: bool = Field(
        description="Allow RPF overrides only directly behind overloaded links, and only without cutting receivers off"
    )
    mask_lookahead: bool = Field(description="Mask actions by trying them, which is slow")

    @model_validator(mode="after")
    def _check_router_range(self) -> Self:
        if self.min_routers > self.max_routers:
            message = f"min_routers ({self.min_routers}) must not be above max_routers ({self.max_routers})"
            raise ValueError(message)
        return self


class RewardSettings(Section):
    """Weights of the reward's terms, the same for every session.

    The names are those of the simulator's reward weights. Each must be above 0, because the simulator reports weighted
    terms: a term with weight 0 could not be recovered from stored data.
    """

    loss: Annotated[float, Field(gt=0, allow_inf_nan=False)] = Field(
        description="Per unit of the viewer-weighted loss rate"
    )
    delay: Annotated[float, Field(gt=0, allow_inf_nan=False)] = Field(
        description="Per delay budget of delay above the budget"
    )
    jitter: Annotated[float, Field(gt=0, allow_inf_nan=False)] = Field(description="Per delay budget of jitter")
    efficiency: Annotated[float, Field(gt=0, allow_inf_nan=False)] = Field(
        description="Per Gbit/s of multicast traffic on links"
    )
    headroom: Annotated[float, Field(gt=0, allow_inf_nan=False)] = Field(
        description="Per unit of the highest utilization above the simulator's threshold"
    )
    reconfiguration: Annotated[float, Field(gt=0, allow_inf_nan=False)] = Field(
        description="Per router that an action changes"
    )
    protection: Annotated[float, Field(gt=0, allow_inf_nan=False)] = Field(
        description="Per share of viewers that a single failure would cut off"
    )
    switchover: Annotated[float, Field(gt=0, allow_inf_nan=False)] = Field(
        description="Factor of the loss, delay and jitter right after a failure; unused without failure scenarios"
    )


class RewardShareSettings(Section):
    """How much a typical action should change the reward through each term; a larger share gives a larger weight.

    The names are those of the reward's terms. `switchover` is missing, because scenarios have no failures to measure.
    """

    loss: Annotated[float, Field(gt=0, allow_inf_nan=False)] = Field(description="Share of the loss term")
    delay: Annotated[float, Field(gt=0, allow_inf_nan=False)] = Field(description="Share of the delay term")
    jitter: Annotated[float, Field(gt=0, allow_inf_nan=False)] = Field(description="Share of the jitter term")
    efficiency: Annotated[float, Field(gt=0, allow_inf_nan=False)] = Field(description="Share of the efficiency term")
    headroom: Annotated[float, Field(gt=0, allow_inf_nan=False)] = Field(description="Share of the headroom term")
    reconfiguration: Annotated[float, Field(gt=0, allow_inf_nan=False)] = Field(
        description="Share of the reconfiguration term"
    )
    protection: Annotated[float, Field(gt=0, allow_inf_nan=False)] = Field(description="Share of the protection term")


class CalibrationSettings(Section):
    """How `training calibrate` measures networks to derive the reward weights."""

    networks_per_group: PositiveInt = Field(description="Networks measured in each size group")
    group_boundaries: tuple[PositiveInt, ...] = Field(
        description="Router counts at which a new size group starts, ascending; the smallest network starts the first"
    )
    max_networks: PositiveInt = Field(description="Most networks sampled to fill the groups")
    walks: PositiveInt = Field(description="Random walks per network")
    walk_length: PositiveInt = Field(description="States visited per walk")
    actions_per_state: PositiveInt = Field(description="Actions sampled in every state")
    min_change: Annotated[float, Field(gt=0, allow_inf_nan=False)] = Field(
        description="Smallest typical change, at weight 1, that a term is calibrated on"
    )
    shares: RewardShareSettings

    @model_validator(mode="after")
    def _check_boundaries(self) -> Self:
        if any(following <= boundary for boundary, following in pairwise(self.group_boundaries)):
            message = f"group_boundaries must ascend, got {self.group_boundaries}"
            raise ValueError(message)
        return self


class CollectionSettings(Section):
    """What `training collect` adds to the data store."""

    networks: PositiveInt = Field(description="New networks per run, each with one episode of every baseline policy")
    steps_per_episode: PositiveInt = Field(description="Actions per episode")
    greedy_tries: PositiveInt = Field(description="Different actions that the greedy policy tries in every state")


class EvaluationSettings(Section):
    """How a run is compared with the baseline policies, by `training evaluate` and while it trains."""

    networks: PositiveInt = Field(description="Validation networks, always the same ones for the same scenarios")
    steps_per_episode: PositiveInt = Field(description="Actions of every policy on each network")
    greedy_tries: PositiveInt = Field(description="Different actions that the greedy policy tries in every state")
    every_steps: NonNegativeInt = Field(description="Actions of a run between its own evaluations; 0 = none")
    min_advantage: Annotated[float, Field(ge=0, allow_inf_nan=False)] = Field(
        description="What the model must expect to gain over doing nothing, in units of the reward, or it does nothing"
    )
    patience: NonNegativeInt = Field(description="Evaluations in a row without a gain that end a run early; 0 = never")


class ModelSettings(Section):
    """Architecture of the network; changing it needs a new run."""

    hidden_size: PositiveInt = Field(description="Width of the embeddings")
    layers: PositiveInt = Field(description="Number of graph layers")
    attention_heads: PositiveInt = Field(description="Attention heads per edge type; they share the width")
    score_unit: Annotated[float, Field(gt=0, allow_inf_nan=False)] = Field(
        description="Reward above which scores are compressed; a smaller one makes small rewards count more in training"
    )

    @model_validator(mode="after")
    def _check_heads(self) -> Self:
        if self.hidden_size % self.attention_heads:
            message = f"hidden_size {self.hidden_size} is not a multiple of attention_heads {self.attention_heads}"
            raise ValueError(message)
        return self


class LearningSettings(Section):
    """How the network is trained."""

    batch_size: PositiveInt = Field(description="Samples per update")
    max_batch_elements: PositiveInt = Field(
        description="Most nodes, edges and actions that the network reads at once; more are split, to fit into memory"
    )
    updates_per_step: Annotated[float, Field(gt=0, allow_inf_nan=False)] = Field(
        description="Updates per action carried out in any session; 0.25 = one update every four actions"
    )
    replay_capacity: PositiveInt = Field(description="Actions kept to learn from; the oldest episodes are dropped")
    discount: Annotated[float, Field(ge=0, lt=1)] = Field(
        description="How much a reward counts if it comes one action later"
    )
    return_steps: PositiveInt = Field(
        description="Actions whose rewards are added up before the network's own estimate"
    )
    learning_rate: Annotated[float, Field(gt=0, allow_inf_nan=False)] = Field(description="Step size of the optimizer")
    huber_delta: Annotated[float, Field(gt=0, allow_inf_nan=False)] = Field(
        description="Error of a score, on the compressed scale, above which the loss grows only linearly"
    )
    max_gradient_norm: Annotated[float, Field(gt=0, allow_inf_nan=False)] = Field(
        description="Length that the gradient of an update is cut to"
    )
    target_rate: Annotated[float, Field(gt=0, le=1)] = Field(
        description="How far the target network moves towards the trained one after every update"
    )


class ExplorationSettings(Section):
    """How often a run tries a random action instead of the one with the best score."""

    first_rate: Annotated[float, Field(ge=0, le=1)] = Field(description="Share of random actions at the start")
    last_rate: Annotated[float, Field(ge=0, le=1)] = Field(description="Share of random actions after the decay")
    decay_steps: PositiveInt = Field(
        description="Actions until the share has fallen, evenly, from the first to the last"
    )


class CurriculumSettings(Section):
    """How the networks of a run become larger; small ones stay in the mix."""

    first_max_routers: PositiveInt = Field(
        description="Largest network at the start, if the limits of the scenarios allow it"
    )
    growth_steps: PositiveInt = Field(description="Actions until the largest network of the scenarios is allowed")


class RunSettings(Section):
    """How long a training run is, and how it is kept."""

    seed: NonNegativeInt = Field(description="Seed of the first weights, the exploration and the samples")
    steps: PositiveInt = Field(description="Actions, in all sessions together, after which the run is finished")
    steps_per_episode: PositiveInt = Field(description="Actions per episode")
    episodes_per_session: PositiveInt = Field(description="Episodes on each network before it is replaced")
    warmup_steps: NonNegativeInt = Field(description="Actions before the first update")
    cpu_threads: PositiveInt = Field(description="Threads that PyTorch calculates with on the CPU")
    checkpoint_seconds: PositiveFloat = Field(description="Time between checkpoints")
    checkpoints_kept: PositiveInt = Field(description="Latest checkpoints that are not deleted")
    speed_seconds: PositiveFloat = Field(description="Time over which the shown speed is averaged")
    repeated_signal_seconds: NonNegativeFloat = Field(
        description="Time after the first Ctrl+C in which another one is taken for the same key press"
    )


class PlotSettings(Section):
    """How the metrics of a run are drawn."""

    points: PositiveInt = Field(description="Points per line; each is the mean of the episodes in its part of the run")


class Settings(BaseSettings):
    """All settings of the training component; get them with `load_settings`."""

    model_config = SettingsConfigDict(
        env_prefix=ENV_PREFIX,
        env_nested_delimiter=ENV_SECTION_DELIMITER,
        env_file=".env",
        env_file_encoding="utf-8",
        toml_file=DEFAULTS_FILE,
        extra="forbid",
        frozen=True,
    )

    device: DeviceName = Field(description="Where the network runs; auto = CUDA if available")
    paths: PathSettings
    simulator: SimulatorSettings
    scenarios: ScenarioSettings
    reward: RewardSettings
    calibration: CalibrationSettings
    collection: CollectionSettings
    evaluation: EvaluationSettings
    model: ModelSettings
    learning: LearningSettings
    exploration: ExplorationSettings
    curriculum: CurriculumSettings
    run: RunSettings
    plot: PlotSettings

    @classmethod
    @override
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        """Put the defaults file last, below the environment.

        Returns:
            The sources, the most important first.

        """
        return init_settings, env_settings, dotenv_settings, TomlConfigSettingsSource(settings_cls)


def load_settings(settings_class: type[Settings] = Settings) -> Settings:
    """Load the settings from the environment, ``.env`` and the defaults file.

    Args:
        settings_class: the class to load; a subclass can name another defaults file.

    Returns:
        The validated settings.

    Raises:
        ValueError: if a value is missing or invalid, or a variable names no setting. The message names it.

    """
    # pydantic-settings reports an unknown name inside a section, but ignores a variable whose section is unknown.
    unknown = sorted(
        name
        for name in os.environ
        if name.upper().startswith(ENV_PREFIX)
        and name[len(ENV_PREFIX) :].lower().split(ENV_SECTION_DELIMITER)[0] not in settings_class.model_fields
    )
    if unknown:
        message = f"Unknown settings in the environment: {', '.join(unknown)}"
        raise ValueError(message)
    return settings_class.model_validate({})
