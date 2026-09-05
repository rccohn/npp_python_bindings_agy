# NVIDIA CUDA 12.6 devel image with Ubuntu 22.04
FROM nvidia/cuda:12.6.2-devel-ubuntu22.04

# Prevent interactive prompts
ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    CUDA_HOME=/usr/local/cuda \
    PATH="/root/.local/bin:/workspace/.venv/bin:$PATH"

# Install system utilities, C++ build tools, and OpenCV dependencies (OpenGL / GLib)
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    ca-certificates \
    curl \
    git \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Install uv from official image
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

WORKDIR /workspace

# Copy build files, tests, notebooks, and project source
COPY pyproject.toml uv.lock README.md CMakeLists.txt ./
COPY src/ ./src/
COPY tests/ ./tests/
COPY notebooks/ ./notebooks/

# Install standalone Python 3.12 via uv, create virtualenv, and install npp with jupyter & dev extras
RUN uv python install 3.12 && \
    uv venv --python 3.12 && \
    uv pip install -e ".[jupyter,dev]"

EXPOSE 8888

# Start JupyterLab on 0.0.0.0:8888 with workspace root and persistent notebooks
CMD ["uv", "run", "jupyter", "lab", \
     "--ip=0.0.0.0", \
     "--port=8888", \
     "--no-browser", \
     "--allow-root", \
     "--ServerApp.token=", \
     "--ServerApp.password=", \
     "--ServerApp.allow_origin=*", \
     "--ServerApp.root_dir=/workspace"]
