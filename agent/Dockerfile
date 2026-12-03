# Sandbox image: nvcc + the Warpscope NVBit tool. The agent server starts one
# short-lived container from this image per build / run / trace, with
# --network none and a read-only job directory (see wsagent/sandbox.py).
#
#   docker build -t warpscope-agent-sandbox -f agent/Dockerfile .
FROM nvidia/cuda:12.6.3-devel-ubuntu22.04

ARG NVBIT_VERSION=1.7
RUN apt-get update && apt-get install -y --no-install-recommends wget bzip2 make python3 && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /opt/warpscope
RUN wget -q https://github.com/NVlabs/NVBit/releases/download/v${NVBIT_VERSION}/nvbit-Linux-x86_64-${NVBIT_VERSION}.tar.bz2 && \
    tar xf nvbit-Linux-x86_64-${NVBIT_VERSION}.tar.bz2 && rm nvbit-*.tar.bz2

COPY capture/ /opt/warpscope/capture/
RUN cd capture && make NVBIT_PATH=/opt/warpscope/nvbit_release/core ARCH=all && \
    cp warpscope_nvbit.so /opt/warpscope/warpscope_nvbit.so

RUN useradd -m runner
USER runner
WORKDIR /job
