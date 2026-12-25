FROM nvidia/cuda:12.6.3-devel-ubuntu24.04 AS build
RUN apt-get update && apt-get install -y --no-install-recommends \
      cmake make g++ ca-certificates \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /src
COPY CMakeLists.txt ./
COPY src ./src
COPY third_party ./third_party
COPY tests ./tests
RUN cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && \
    cmake --build build -j"$(nproc)" --target qasr-engine

FROM nvidia/cuda:12.6.3-runtime-ubuntu24.04
RUN apt-get update && apt-get install -y --no-install-recommends \
      ffmpeg curl ca-certificates \
    && rm -rf /var/lib/apt/lists/*
COPY --from=build /src/build/qasr-engine /usr/local/bin/qasr-engine
# deploy/host-deploy.sh takes the definition from the image, so a version keeps its settings.
COPY deploy/compose.yml /app/deploy/compose.yml
ARG QASR_VERSION=dev
ENV QASR_VERSION=${QASR_VERSION} \
    QASR_HOST=0.0.0.0 \
    QASR_PORT=8080 \
    QASR_MODELS_DIR=/models \
    QASR_IDLE_UNLOAD_S=300
USER 1000:1000
EXPOSE 8080
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
  CMD curl -fsS http://127.0.0.1:8080/health || exit 1
ENTRYPOINT ["/usr/local/bin/qasr-engine"]
