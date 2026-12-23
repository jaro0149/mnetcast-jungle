---
name: build-docker-image
description: Build the simulator's Docker image (REST API on a trimmed JVM in a scratch image) and check that it runs. Use when asked to build or run the image, or after changing the Dockerfile or the simulator's dependencies.
---

Run from the repository root:

```sh
docker build -t mnetcast-simulator simulator
docker run --rm -d --name mnetcast-simulator -p 8080:8080 mnetcast-simulator
curl -s --retry 5 --retry-all-errors localhost:8080/api/v1/health
docker stop mnetcast-simulator
```

- The image has no shell, so `docker exec` does not help; use `docker logs mnetcast-simulator` before stopping it.
- A `ClassNotFoundException` or `NoClassDefFoundError` for a JDK class means a module is missing: add it to
  `--add-modules` in `simulator/Dockerfile`.
- Outgoing HTTPS needs the certificates in `lib/security`, which the Dockerfile deletes.
