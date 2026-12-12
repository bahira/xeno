# XENO-2765 reproducible Linux build (CMake + CTest + CPU benchmarks).
# Build: docker build -t xeno-2765 .
# Run:   docker run --rm xeno-2765            # CPU benchmark harness
#        docker run --rm xeno-2765 ctest --test-dir build --output-on-failure
FROM debian:bookworm-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        cmake \
        python3 \
        python3-pip \
        ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /src
COPY . .

# Python deps used by the tests and the xeno_py / xenocodec packages.
# (bookworm python3 is PEP 668 "externally managed")
RUN python3 -m pip install --no-cache-dir --break-system-packages \
        numpy pytest scikit-build-core setuptools \
    && python3 -m pip install --no-cache-dir --break-system-packages \
        torch --index-url https://download.pytorch.org/whl/cpu

# Real command from README / CMakeLists (default generator = Unix Makefiles;
# CMakeLists needs a Python3 interpreter for the XENO-CC codegen step).
RUN cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DXENO_WARNINGS_AS_ERRORS=ON \
    && cmake --build build --parallel "$(nproc)" \
    && ctest --test-dir build --output-on-failure

CMD ["bash", "bench_repro.sh"]
