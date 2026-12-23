# syntax=docker/dockerfile:1

# The simulator's REST API on a JVM cut down to what it uses, in an empty image. Build it from the repository root with:
# docker build -t mnetcast-simulator simulator

FROM eclipse-temurin:25-jdk AS build
WORKDIR /simulator
COPY gradlew build.gradle settings.gradle gradle.properties ./
COPY gradle gradle
COPY src/main src/main
# The cache keeps Gradle and the dependencies between builds.
RUN --mount=type=cache,target=/root/.gradle \
    ./gradlew --no-daemon --console=plain installDist
# A JVM with only the modules the jars use, as jdeps finds them. tinylog is left out: it also refers to java.sql and
# java.naming, for writers and settings the simulator does not use; what it needs to log to the console is java.management.
RUN set -eu; \
    mkdir -p /image/app; \
    cp build/install/mnetcast-simulator/lib/*.jar /image/app/; \
    modules=$(jdeps --ignore-missing-deps --multi-release 25 --print-module-deps \
        $(ls /image/app/*.jar | grep -v /tinylog-)),java.management; \
    echo "JVM modules: $modules"; \
    jlink --add-modules "$modules" --strip-debug --compress zip-9 --no-header-files --no-man-pages --output /image/jvm
# What jlink cannot leave out: tools, the certificates for outgoing TLS, and files only builds and other tools read.
RUN set -eu; \
    cd /image/jvm; \
    find bin -type f ! -name java -delete; \
    rm -rf lib/security lib/classlist lib/jexec lib/jrt-fs.jar lib/jspawnhelper lib/libjsig.so lib/server/libjsig.so
# The system libraries the JVM loads, at the paths the loader looks for them.
RUN set -eu; \
    find /image/jvm -name '*.so' -o -name java | xargs ldd > /tmp/libraries; \
    if grep 'not found' /tmp/libraries; then exit 1; fi; \
    grep -o '/[^ :]*' /tmp/libraries | grep -v -e '^/image/' -e "^$JAVA_HOME/" | sort -u | xargs cp -L --parents -t /image

FROM scratch
COPY --from=build /image /
# Reachable from outside the container; every other MNETCAST_* setting keeps its default.
ENV MNETCAST_API_HOST=0.0.0.0
EXPOSE 8080
USER 65532:65532
# The heap may take 75 % of the container's memory (the JVM's default is 25 %); JAVA_TOOL_OPTIONS=-Xmx... sets a fixed size.
ENTRYPOINT ["/jvm/bin/java", "-XX:MaxRAMPercentage=75", "-XX:-UsePerfData", "-cp", "/app/*", "sk.open.mnetcast.jungle.simulator.api.ApiServerKt"]
