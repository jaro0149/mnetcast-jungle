# Copyright (c) 2026 Jaroslav Tóth
"""Trained networks in files, with what is needed to use them again."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch

from mnetcast_training.graph import (
    ACTION_TYPES,
    ARGUMENT_FEATURES,
    DISTANCE_FEATURES,
    EDGE_FEATURES,
    GLOBAL_FEATURES,
    NODE_FEATURES,
)
from mnetcast_training.model.network import ActionValueNetwork
from mnetcast_training.settings import ModelSettings
from mnetcast_training.utils.files import write_atomically

if TYPE_CHECKING:
    from pathlib import Path


# Architecture settings that models had before these could be set.
_EARLIER_ARCHITECTURE = {"score_unit": 1.0}


class ModelFileError(Exception):
    """Stored weights do not fit this version of the code."""


def feature_names() -> dict[str, list[str]]:
    """Name the columns and types that the weights of a network belong to.

    Returns:
        The names, in the order that the weights depend on.

    """
    return {
        **{node_type: list(names) for node_type, names in NODE_FEATURES.items()},
        **{" ".join(edge_type): list(names) for edge_type, names in EDGE_FEATURES.items()},
        "global": list(GLOBAL_FEATURES),
        "action types": list(ACTION_TYPES),
        "argument": list(ARGUMENT_FEATURES),
        "distance": list(DISTANCE_FEATURES),
    }


def check_features(stored: dict[str, list[str]]) -> None:
    """Compare the columns that weights were trained with to those of the graphs.

    Raises:
        ModelFileError: if they differ, because the weights would then read other values than they were trained with.

    """
    current = feature_names()
    different = sorted(name for name in stored.keys() | current.keys() if stored.get(name) != current.get(name))
    if different:
        message = f"The model was trained with other features or types: {', '.join(different)}"
        raise ModelFileError(message)


def architecture_of(stored: dict[str, Any]) -> dict[str, Any]:
    """Complete the settings of a stored architecture, which an older version of the code may have written.

    Without this, they would take the current values, and the weights would be read wrongly.

    Returns:
        All settings of the architecture.

    """
    return _EARLIER_ARCHITECTURE | stored


def save_model(path: Path, network: ActionValueNetwork, settings: ModelSettings) -> None:
    """Write a network without what only further training needs.

    Args:
        path: the file, which is replaced in one step.
        network: the network.
        settings: its architecture.

    """
    document = {"architecture": settings.model_dump(), "features": feature_names(), "weights": network.state_dict()}
    write_atomically(path, lambda file: torch.save(document, file))


def load_model(path: Path) -> ActionValueNetwork:
    """Read what `save_model` wrote.

    Returns:
        The network, on the CPU.

    """
    document: dict[str, Any] = torch.load(path, map_location="cpu", weights_only=True)
    check_features(document["features"])
    network = ActionValueNetwork(ModelSettings.model_validate(architecture_of(document["architecture"])))
    network.load_state_dict(document["weights"])
    return network
