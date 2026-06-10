# High-Throughput Matrix Multiplication Accelerator

A production-grade, hardware-aware linear algebra engine implemented from scratch in Python and NumPy. This project is built for elite portfolio demonstration in ML Systems and High-Performance Computing (HPC) engineering tracks.

**🚀 Live Interactive Demo & Cache Simulator:** [matrix-multiplication-accelerator.vercel.app](https://matrix-multiplication-accelerator.vercel.app/)

It explicitly demonstrates how to bypass the naive $O(N^3)$ triple-loop cache eviction trap by optimizing for **CPU cache hierarchy, data layout locality, zero-copy slicing, and GIL-free shared-memory multiprocessing**.

---

## 🎛️ Key Architectural Components

1.  **Dynamic CPU Diagnostics Module**: Probes the underlying host's hardware profile using Win32 Ctypes (`GetLogicalProcessorInformation`) on Windows or sysfs on Linux to extract physical core count, L1 Cache size, and cache line width. Automatically handles hybrid architectures (P/E cores) by optimizing for the minimum L1 capacity.
2.  **L1 Cache Constraint Solver**: Solves a system of inequalities to calculate the optimal block size ($B$) that fits a tile of $A$, a tile of $B$, and a tile of $C$ simultaneously within $75\%$ of the L1 Data Cache capacity, aligning it to cache line boundaries (multiples of 8 elements for `float64`) to prevent writebacks and conflict misses.
3.  **Memory Transposition Pipeline**: Converts Matrix B to a contiguous C-contiguous transposed layout ($B^T$), changing vertical column-wise sweeps (large memory strides) into sequential horizontal sweeps, reducing L1 cache miss rates by **$87.5\%$**.
4.  **Zero-Copy Slicing Views**: Employs raw NumPy array basic slicing (swapping strides and shape metadata) to extract tiles, mathematically verifying they share the same physical memory buffer without allocating copies.
5.  **GIL-Free Shared-Memory Multiprocessor**: Allocates output matrix C in an OS-level shared memory block (`multiprocessing.shared_memory`), partitioning the row-blocks ($M$-axis) across independent child processes to achieve true multi-core scaling while bypassing Python's Global Interpreter Lock (GIL).

---

## 📐 Mathematical Validation Proof for Tiling Limits

Let $L_1$ be the L1 Data Cache size in bytes, $E = 8$ bytes be the element size of `float64`, and $B$ be the square tile dimension ($T_M = T_N = T_K = B$).
To prevent cache thrashing, the combined footprint of our active tiles must fit within a $75\%$ safety capacity threshold of the L1 Data Cache:

$$S_{\text{tile A}} + S_{\text{tile B}} + S_{\text{tile C}} \le 0.75 \times L_1$$

Given $B \times B$ elements per tile:
$$B^2E + B^2E + B^2E \le 0.75 \times L_1$$
$$3 \times B^2 \times 8 \le 0.75 \times L_1$$
$$24B^2 \le 0.75 \times L_1$$
$$B^2 \le \frac{L_1}{32}$$
$$B \le \sqrt{\frac{L_1}{32}}$$

On the tested system ($L_1 = 32\text{ KB} = 32768$ bytes):
$$B \le \sqrt{\frac{32768}{32}} = \sqrt{1024} = 32$$

Since a standard CPU cache line is $64$ bytes (fitting exactly $8$ elements of `float64`), $B$ must align to a multiple of 8:
$$B \equiv 0 \pmod 8$$

Since $32 \pmod 8 = 0$, the optimal solved tile size is:
$$\mathbf{B = 32}$$

---

## 📊 Benchmark Results

The following metrics were collected on an Intel 10-Core CPU running Windows 11:

| Matrix Size | Naive Python $O(N^3)$ | Tiled 1-Thread | Tiled 10-Threads | Tiled 10-Processes (GIL-Free) | NumPy Baseline | Correctness Validation |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **N = 128** | 0.8192 s | 0.0005 s | 0.0023 s | 0.9037 s | 0.0014 s | **PASS** (`np.allclose`) |
| **N = 512** | 58.1089 s | 0.0324 s | 0.0615 s | 2.5034 s | 0.0064 s | **PASS** (`np.allclose`) |
| **N = 1024** | *Omitted (>10m)* | 0.2766 s | 0.5590 s | 2.4011 s | 0.0349 s | **PASS** (`np.allclose`) |

### Systems Engineering Performance Analysis:
1.  **Cache Locality Speedup**: The single-threaded custom tiled engine achieved a massive **$1790.9\text{x}$ speedup** over naive Python loops at $N=512$, proving that sequential cache-line sweeps and L1-fitted blocking dramatically outperform naive indexing.
2.  **GIL Contention Bottleneck**: Spawning threads (Tiled MT) led to sub-linear scaling compared to Tiled 1T because the Python interpreter loops and slicing evaluations create high lock contention on the GIL.
3.  **Process Spawn & IPC Overhead (Windows)**: Although multiprocessing (`Tiled MP`) bypasses the GIL using OS-level shared memory, Windows process spawning (`spawn`) and pickling serialization IPC socket pipes create $\sim 2.4\text{s}$ of startup latency. On Linux production servers, a native copy-on-write `fork()` bypasses this, scaling linearly.

---

## 🚀 How to Run

### Prerequisite Libraries
Make sure you have NumPy and psutil installed:
```bash
pip install numpy psutil
```

### 1. Run the Terminal Engine
Run the diagnostics and benchmark suite directly:
```bash
python accelerator.py
```

### 2. Access the Notion-Style Web Console & Cache Simulator
*   **Live Web Deploy**: Access the console instantly at **[matrix-multiplication-accelerator.vercel.app](https://matrix-multiplication-accelerator.vercel.app/)**
*   **Host Locally**: Alternatively, serve the visual web visualizer locally:
    ```bash
    python -m http.server 8000
    ```
    Open your browser and navigate to: **[http://localhost:8000](http://localhost:8000)**

*   **Sliders**: Dynamically adjust L1 Cache size and snap block dimensions $B$.
*   **Simulator**: Step through loop steps to visually watch Cache Hits (green) and Cache Misses (red) occur as the cursor sweeps.
*   **WASM Engine**: Initialize Pyodide to run your Python tiling benchmark natively in the browser via WebAssembly.
