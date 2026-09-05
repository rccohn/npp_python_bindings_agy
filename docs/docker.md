# Docker & JupyterLab Environment

We provide a self-contained, GPU-accelerated Docker environment running JupyterLab. It packages the NVIDIA CUDA 12.6 devel toolkit, Python 3.11/3.13, PyTorch, OpenCV, JupyterLab, and pre-compiled NPP bindings.

---

## Architecture Overview

```mermaid
flowchart TD
    subgraph Host ["Host Machine"]
        GPU["NVIDIA GPU (RTX / Data Center)"]
        Drivers["NVIDIA GPU Driver (CUDA 12+)"]
        NotebooksDir["./notebooks/ (Mounted)"]
        SrcDir["./src/ (Mounted)"]
    end

    subgraph Container ["Docker Container (nvidia/cuda:12.6.2-devel)"]
        CDI["NVIDIA Container Toolkit (nvidia-smi)"]
        Jupyter["JupyterLab Server (:8888)"]
        PythonEnv["Python Virtualenv + NPP Bindings"]
    end

    GPU --> CDI
    Drivers --> CDI
    NotebooksDir <-->|Live Sync| Jupyter
    SrcDir <-->|Live Sync| PythonEnv
    Jupyter -->|Browser| HostUI["http://localhost:8888"]
```

---

## Prerequisites

1. **Docker Engine**: Docker 24.0+ installed.
2. **NVIDIA Container Toolkit**: Configured with Docker default runtime.
   Test your toolkit setup with:
   ```bash
   docker run --rm --gpus all nvidia/cuda:12.6.2-base-ubuntu22.04 nvidia-smi
   ```

---

## Launching with Docker Compose (Recommended)

The easiest way to start the environment is using `docker compose`:

```bash
# Build and run in detached mode
docker compose up --build -d
```

Check the logs and retrieve the JupyterLab token:

```bash
docker compose logs -f jupyterlab
```

Open your browser at:
```
http://localhost:8888/lab
```

---

## Persistent Workspaces & Hot Reloading

The `docker-compose.yml` mounts two host directories into the container:

- `./notebooks` $\to$ `/workspace/notebooks`: Any `.ipynb` notebooks created or edited in JupyterLab persist on your host machine.
- `./src` $\to$ `/workspace/src`: Allows editing Python code directly on your host IDE while testing inside JupyterLab without rebuilding the Docker container.

---

## Manual Docker Execution

If you prefer building and running the Docker container directly without Compose:

```bash
# Build the Docker image
docker build -t npp-jupyterlab .

# Run with full GPU access and host volume mounting
docker run -d \
  --name npp-jupyterlab \
  --gpus all \
  -p 8888:8888 \
  -v $(pwd)/notebooks:/workspace/notebooks \
  -v $(pwd)/src:/workspace/src \
  npp-jupyterlab
```

---

## Starter Notebook

The repository includes a ready-to-run interactive tutorial notebook:

📂 `notebooks/quickstart.ipynb`

### What it demonstrates:
1. Verifying CUDA GPU device name and NPP library version.
2. Loading synthetic 4K images and transferring them to GPU memory.
3. Chaining operations: `rgb_to_gray` $\to$ `gaussian_blur` $\to$ `threshold` $\to$ `warp_perspective`.
4. Zero-copy handoff from `DeviceImage` to `torch.Tensor` on CUDA.
5. Side-by-side visualization of OpenCV vs NPP results using Matplotlib.
