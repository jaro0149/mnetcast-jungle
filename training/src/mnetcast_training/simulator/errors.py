# Copyright (c) 2026 Jaroslav Tóth
"""What can go wrong when calling the simulator."""

from __future__ import annotations


class SimulatorError(Exception):
    """Any failure of a call to the simulator."""


class SimulatorUnavailableError(SimulatorError):
    """The simulator could not be reached, so the call was not carried out."""


class SimulatorTimeoutError(SimulatorError):
    """The simulator did not answer in time; it may still carry the call out."""


class SimulatorConnectionLostError(SimulatorError):
    """The connection broke before the answer, so it is not known whether the call was carried out."""


class SimulatorOutOfMemoryError(SimulatorConnectionLostError):
    """The connection broke while creating a session, which is how the simulator running out of memory looks."""


class StepResultLostError(SimulatorConnectionLostError):
    """A step was carried out, but its result was lost with the connection."""


class SimulatorResponseError(SimulatorError):
    """The simulator answered with an error.

    Attributes:
        status: the HTTP status.
        message: the simulator's explanation.

    """

    def __init__(self, status: int, message: str) -> None:
        """Keep the status and the message apart."""
        super().__init__(f"The simulator answered {status}: {message}")
        self.status = status
        self.message = message


class ScenarioSamplingError(RuntimeError):
    """No new candidate in the bounded sampling attempts fit the requested size range."""
