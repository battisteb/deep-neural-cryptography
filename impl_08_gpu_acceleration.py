"""
Implementation 08 - GPU Acceleration
====================================

Personal extension of the pedagogical Python implementation.

The pure-NumPy corner function (see impl_01) dominates the runtime of NN_SB
(impl_03) and of the full AES-as-DNN (impl_05, ~30-60 s per encryption).
Here we port the same primitive to the GPU using TWO complementary approaches:

  * CuPy       - drop-in NumPy replacement running on CUDA (high-level).
  * Numba CUDA - hand-written GPU kernel with explicit thread mapping (low-level).

Then we benchmark all three (NumPy / CuPy / Numba CUDA) on realistic sizes.

Requirements:
    pip install cupy-cuda12x numba          # adjust CuPy version to your CUDA
An NVIDIA GPU is required.

If you don't have a local NVIDIA GPU, this file runs unchanged on Google Colab
(Runtime -> Change runtime type -> T4 GPU).

Usage:
    python impl_08_gpu_acceleration.py
"""

import time
import numpy as np


# --- Optional imports (fail gracefully) --------------------------------------
try:
    import cupy as cp
    CUPY_AVAILABLE = True
except ImportError:
    CUPY_AVAILABLE = False
    print("[info] CuPy not installed - skipping CuPy benchmark.")

try:
    from numba import cuda
    NUMBA_AVAILABLE = True
except ImportError:
    NUMBA_AVAILABLE = False
    print("[info] Numba not installed - skipping Numba CUDA benchmark.")


# ---------------------------------------------------------------------------
# 1. NumPy reference (CPU) -- identical formula to impl_01
# ---------------------------------------------------------------------------
def corner_function_numpy_batch(B, X):
    """
    Evaluate corner_b(x) for many (b, x) pairs on CPU.

    Parameters
    ----------
    B : (N, k) int array of corner targets in {0, 1}
    X : (N, k) float array of evaluation points

    Returns
    -------
    (N,) float array of corner_b(x) values.
    """
    k = B.shape[1]
    contribution = np.where(B == 1, X, 1.0 - X)      # (N, k)
    activations = np.sum(contribution, axis=1) - k + 1
    return np.maximum(0.0, activations)


# ---------------------------------------------------------------------------
# 2. CuPy version (drop-in NumPy replacement running on the GPU)
# ---------------------------------------------------------------------------
def corner_function_cupy_batch(B_gpu, X_gpu):
    """
    Same math, executed on the GPU.

    Inputs are expected to be CuPy arrays already on the device
    (to make transfer cost visible outside this function).
    """
    k = B_gpu.shape[1]
    contribution = cp.where(B_gpu == 1, X_gpu, 1.0 - X_gpu)
    activations = cp.sum(contribution, axis=1) - k + 1
    return cp.maximum(0.0, activations)


# ---------------------------------------------------------------------------
# 3. Numba CUDA kernel (hand-written, one thread per (b, x) pair)
# ---------------------------------------------------------------------------
if NUMBA_AVAILABLE:

    @cuda.jit
    def corner_function_kernel(B, X, out, k):
        """
        One CUDA thread evaluates one corner function.

        Grid layout:
            - 1D grid of 1D blocks
            - Total threads = N (padded)
            - thread idx -> row index in B / X
        """
        idx = cuda.grid(1)
        if idx >= B.shape[0]:
            return

        acc = 0.0
        for i in range(k):
            if B[idx, i] == 1:
                acc += X[idx, i]
            else:
                acc += 1.0 - X[idx, i]
        acc = acc - k + 1
        out[idx] = acc if acc > 0.0 else 0.0

    def corner_function_numba_batch(B, X, threads_per_block=128):
        """
        Host wrapper: allocates device memory, launches the kernel,
        copies back the result.
        """
        N, k = B.shape
        B_dev = cuda.to_device(np.ascontiguousarray(B, dtype=np.int32))
        X_dev = cuda.to_device(np.ascontiguousarray(X, dtype=np.float32))
        out_dev = cuda.device_array(N, dtype=np.float32)

        blocks_per_grid = (N + threads_per_block - 1) // threads_per_block
        corner_function_kernel[blocks_per_grid, threads_per_block](
            B_dev, X_dev, out_dev, k
        )
        cuda.synchronize()
        return out_dev.copy_to_host()


# ---------------------------------------------------------------------------
# 4. Benchmark
# ---------------------------------------------------------------------------
def bench(N, k, repeats=5):
    print(f"\nN = {N:>10,}  |  k = {k:>3}  |  {repeats} repeats")
    print("-" * 68)

    rng = np.random.default_rng(seed=42)
    B_cpu = rng.integers(0, 2, size=(N, k), dtype=np.int32)
    X_cpu = rng.random(size=(N, k)).astype(np.float64)

    # --- NumPy (CPU) ---
    t0 = time.perf_counter()
    for _ in range(repeats):
        out_np = corner_function_numpy_batch(B_cpu, X_cpu)
    t_np = (time.perf_counter() - t0) / repeats
    print(f"  NumPy   (CPU)  : {t_np*1000:9.2f} ms/run")

    # --- CuPy (GPU, high-level) ---
    if CUPY_AVAILABLE:
        try:
            B_gpu = cp.asarray(B_cpu)
            X_gpu = cp.asarray(X_cpu)

            _ = corner_function_cupy_batch(B_gpu, X_gpu)   # warmup
            cp.cuda.Stream.null.synchronize()

            t0 = time.perf_counter()
            for _ in range(repeats):
                out_cp = corner_function_cupy_batch(B_gpu, X_gpu)
                cp.cuda.Stream.null.synchronize()
            t_cp = (time.perf_counter() - t0) / repeats

            max_err_cp = float(cp.max(cp.abs(out_cp - cp.asarray(out_np))))
            print(
                f"  CuPy    (GPU)  : {t_cp*1000:9.2f} ms/run   "
                f"speedup: {t_np/t_cp:6.1f}x   max err: {max_err_cp:.2e}"
            )
        except Exception as e:
            print(f"  CuPy    (GPU)  : failed ({type(e).__name__}: {e})")

    # --- Numba CUDA (GPU, hand-written kernel) ---
    if NUMBA_AVAILABLE:
        try:
            _ = corner_function_numba_batch(B_cpu, X_cpu)  # warmup

            t0 = time.perf_counter()
            for _ in range(repeats):
                out_nb = corner_function_numba_batch(B_cpu, X_cpu)
            t_nb = (time.perf_counter() - t0) / repeats

            max_err_nb = float(np.max(np.abs(out_nb.astype(np.float64) - out_np)))
            print(
                f"  Numba   (GPU)  : {t_nb*1000:9.2f} ms/run   "
                f"speedup: {t_np/t_nb:6.1f}x   max err: {max_err_nb:.2e}"
            )
        except Exception as e:
            print(f"  Numba   (GPU)  : failed ({type(e).__name__}: {e})")


if __name__ == "__main__":
    print("=" * 68)
    print("Deep Neural Cryptography - GPU acceleration benchmark")
    print("=" * 68)
    print(f"CuPy available  : {CUPY_AVAILABLE}")
    print(f"Numba available : {NUMBA_AVAILABLE}")

    # Realistic workloads:
    # - k = 8  : byte-level corner functions (per-bit S-box evaluations, ~1024/S-box)
    # - k = 128: full-state corner functions (used inside the symmetry attack)
    bench(N=1_000_000, k=8)
    bench(N=100_000,   k=128)
    bench(N=1_000,     k=128)
