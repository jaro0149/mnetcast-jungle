---
name: run-simulator-container
description: Build the simulator's Docker image (REST API on a trimmed JVM in a scratch image), run it, check that it answers, and stop it. Use when asked to build or run the image, after changing the Dockerfile or the simulator's dependencies, before running training code that needs a simulator, or when a call to the simulator fails.
---

Run from the repository root:

```sh
docker build -t mnetcast-simulator simulator
docker run --rm -d --name mnetcast-simulator -p 127.0.0.1:8080:8080 mnetcast-simulator
curl -s --retry 5 --retry-all-errors localhost:8080/api/v1/health
docker logs mnetcast-simulator    # what the simulator did, one session id per line
docker stop mnetcast-simulator    # also drops every session
```

Build again after every change of the simulator; it is quick when nothing changed.

## Running it for training

- **Heap.** The default is 75 % of the container's memory. On the 96 GB training machine set it with
  `-e JAVA_TOOL_OPTIONS=-Xmx48g`; 1 GB is enough for networks of about 120 routers.
- **A dropped connection** (`SimulatorOutOfMemoryError` in the client) usually means the heap is too small. Look for
  `OutOfMemoryError` in the logs, then give it a larger heap or ask for a smaller network.
- The client's address is the setting `MNETCAST_TRAINING_SIMULATOR__URL`, by default `http://127.0.0.1:8080`.
- Sessions never expire. List them with `curl -s localhost:8080/api/v1/sessions`; do not delete those of another client.
- The component tests start and stop their own container on a free port and do not need this one (skill
  `run-training-tests`).

## When the image does not build or start

- The image has no shell, so `docker exec` does not help; use `docker logs mnetcast-simulator` before stopping it.
- A `ClassNotFoundException` or `NoClassDefFoundError` for a JDK class means a module is missing: add it to
  `--add-modules` in `simulator/Dockerfile`.
- Outgoing HTTPS needs the certificates in `lib/security`, which the Dockerfile deletes.
