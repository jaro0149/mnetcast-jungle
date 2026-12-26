# Copyright (c) 2026 Jaroslav Tóth
"""A run in its own process that opens sessions and then waits to be killed.

Arguments: the simulator's address, the directory of the runs, and the number of clusters, which decides how long a
create takes. Prints ``creating`` before and ``open`` after the session is created.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

from mnetcast_training.simulator.client import SimulatorClient
from mnetcast_training.simulator.session import SimulatorSessions
from tests.component.conftest import settings_for
from tests.component.requests import small_request

if __name__ == "__main__":
    address, runs, clusters = sys.argv[1:]
    with SimulatorClient(settings_for(address)) as client, SimulatorSessions(client, Path(runs)) as sessions:
        sys.stdout.write("creating\n")
        sys.stdout.flush()
        with sessions.open(small_request(cluster_count=int(clusters))):
            sys.stdout.write("open\n")
            sys.stdout.flush()
            time.sleep(600)
