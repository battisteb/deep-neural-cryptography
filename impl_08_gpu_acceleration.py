"""
Implementation 08 - GPU Acceleration
====================================

Personal extension of the pedagogical Python implementation.

The pure-NumPy corner function (see impl_01) dominates the runtime of NN_SB
(impl_03) and of the full AES-as-DNN (impl_05, ~30-60 s per encryption).
Here we port the same primitive to the GPU using TWO complementary approaches:

  * CuPy       - drop-in NumPy replacement running on CUDA (high-level).
  * Numba CUDA - hand-written GPU kernels with explicit thread mapping (low-level).

Benchmark methodology (v2 - the v1 benchmark was unfair, see below):

  * Every GPU backend gets its inputs ALREADY on the device. Host->device
    copies are timed separately and never counted as kernel time.
  * All backends use the same precision (float32 by default, --fp64 to switch).
  * Every GPU function is called once before timing (Numba JIT compilation,
    CuPy kernel caching), and the device is synchronized before the clock stops.
  * Each variant changes ONE thing, so each speedup can be attributed:
        naive       -> row-major (N, k) layout, `if` on B       (the v1 kernel)
        coalesced   -> transposed (k, N) layout
        branchless  -> + arithmetic select instead of `if`
        uint8 B     -> + B stored on 1 byte instead of 4 (less memory traffic)

  v1 (Aug 2026) timed the Numba kernel TOGETHER with the host->device copies,
  the float64->float32 conversion and the device->host copy, while CuPy was
  timed with data already on the GPU. The row "Numba naive, v1 method" below
  reproduces that measurement so the bias is visible.

Requirements:
    pip install cupy-cuda12x numba          # adjust CuPy version to your CUDA
An NVIDIA GPU is required.

If you don't have a local NVIDIA GPU, this file runs unchanged on Google Colab
(Runtime -> Change runtime type -> T4 GPU).

Usage:
    python impl_08_gpu_acceleration.py            # float32, full sizes
    python impl_08_gpu_acceleration.py --fp64     # float64 everywhere
    python impl_08_gpu_acceleration.py --quick    # tiny sizes (correctness only)
"""

import argparse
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
    import numba
    from numba import cuda
    NUMBA_AVAILABLE = cuda.is_available()
    if not NUMBA_AVAILABLE:
        print("[info] Numba installed but no CUDA device - skipping Numba benchmark.")
except ImportError:
    NUMBA_AVAILABLE = False
    print("[info] Numba not installed - skipping Numba CUDA benchmark.")


THREADS_PER_BLOCK = 256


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
    (N,) float array of corner_b(x) values (same dtype as X).
    """
    k = B.shape[1]
    one = X.dtype.type(1.0)
    contribution = np.where(B == 1, X, one - X)      # (N, k)
    activations = np.sum(contribution, axis=1) - X.dtype.type(k - 1)
    return np.maximum(X.dtype.type(0.0), activations)


# ---------------------------------------------------------------------------
# 2. CuPy version (drop-in NumPy replacement running on the GPU)
# ---------------------------------------------------------------------------
def corner_function_cupy_batch(B_gpu, X_gpu):
    """
    Same math, executed on the GPU.

    Inputs are expected to be CuPy arrays already on the device
    (to make transfer cost visible outside this function).
    Note: cp.where materializes an (N, k) temporary, so CuPy reads and
    writes more memory than the fused Numba kernels below.
    """
    k = B_gpu.shape[1]
    one = X_gpu.dtype.type(1.0)
    contribution = cp.where(B_gpu == 1, X_gpu, one - X_gpu)
    activations = cp.sum(contribution, axis=1) - X_gpu.dtype.type(k - 1)
    return cp.maximum(X_gpu.dtype.type(0.0), activations)


# ---------------------------------------------------------------------------
# 3. Numba CUDA kernels (hand-written, one thread per (b, x) pair)
# ---------------------------------------------------------------------------
def make_numba_kernels(nb_float):
    """
    Build the kernels for one float type (numba.float32 or numba.float64).

    The accumulator is created with nb_float explicitly: `acc = 0.0` would be
    typed float64 by Numba, silently doing float64 math on float32 data
    (and float64 throughput on a T4 is 1/32 of float32).
    """
    zero = nb_float(0.0)
    one = nb_float(1.0)
    two = nb_float(2.0)

    @cuda.jit
    def naive(B, X, out):
        """
        Row-major layout: B, X are (N, k), thread idx reads row idx.
        At loop step i, the 32 threads of a warp read X[idx, i] for 32
        consecutive idx -> addresses k elements apart -> uncoalesced loads.
        """
        idx = cuda.grid(1)
        if idx >= X.shape[0]:
            return
        k = X.shape[1]
        acc = zero
        for i in range(k):
            if B[idx, i] == 1:
                acc += X[idx, i]
            else:
                acc += one - X[idx, i]
        acc -= nb_float(k - 1)
        out[idx] = acc if acc > zero else zero

    @cuda.jit
    def coalesced(BT, XT, out):
        """
        Transposed layout: BT, XT are (k, N). At loop step i, a warp reads
        XT[i, idx..idx+31] -> 32 neighbouring addresses -> one coalesced load.
        """
        idx = cuda.grid(1)
        if idx >= XT.shape[1]:
            return
        k = XT.shape[0]
        acc = zero
        for i in range(k):
            if BT[i, idx] == 1:
                acc += XT[i, idx]
            else:
                acc += one - XT[i, idx]
        acc -= nb_float(k - 1)
        out[idx] = acc if acc > zero else zero

    @cuda.jit
    def coalesced_branchless(BT, XT, out):
        """
        Same layout, no `if` inside the loop:
            b ? x : 1 - x  ==  (1 - b) + x * (2b - 1)      for b in {0, 1}
        Works for int32 or uint8 BT (the value is cast to nb_float).
        """
        idx = cuda.grid(1)
        if idx >= XT.shape[1]:
            return
        k = XT.shape[0]
        acc = zero
        for i in range(k):
            b = nb_float(BT[i, idx])
            acc += (one - b) + XT[i, idx] * (two * b - one)
        acc -= nb_float(k - 1)
        out[idx] = acc if acc > zero else zero

    return naive, coalesced, coalesced_branchless


def launch(kernel, B_dev, X_dev, out_dev, n):
    blocks = (n + THREADS_PER_BLOCK - 1) // THREADS_PER_BLOCK
    kernel[blocks, THREADS_PER_BLOCK](B_dev, X_dev, out_dev)


# ---------------------------------------------------------------------------
# 4. Benchmark helpers
# ---------------------------------------------------------------------------
def time_it(fn, repeats, sync=None):
    """Average wall time of fn() over `repeats` calls, after one warmup call."""
    fn()
    if sync:
        sync()
    t0 = time.perf_counter()
    for _ in range(repeats):
        fn()
    if sync:
        sync()
    return (time.perf_counter() - t0) / repeats


def useful_bytes(N, k, x_itemsize, b_itemsize, out_itemsize):
    """Bytes a perfect kernel must move: read X and B once, write out once."""
    return N * k * (x_itemsize + b_itemsize) + N * out_itemsize


def report(label, t, t_ref, nbytes, err):
    bw = nbytes / t / 1e9
    err_s = "" if err is None else f"{err:.1e}"
    print(f"  {label:<38} {t*1000:9.3f}  {t_ref/t:8.1f}x  {bw:8.1f}  {err_s:>8}")


def bench(N, k, dtype, repeats):
    np_float = np.dtype(dtype)
    print(f"\nN = {N:,}  |  k = {k}  |  {np_float.name}  |  {repeats} repeats")
    print(f"  {'backend':<38} {'time (ms)':>9}  {'speedup':>9}  {'GB/s':>8}  {'max err':>8}")
    print("  " + "-" * 80)

    rng = np.random.default_rng(seed=42)
    B_cpu = rng.integers(0, 2, size=(N, k), dtype=np.int32)
    X_cpu = rng.random(size=(N, k)).astype(np_float)
    xs, os_ = np_float.itemsize, np_float.itemsize
    bytes_i32 = useful_bytes(N, k, xs, 4, os_)
    bytes_u8 = useful_bytes(N, k, xs, 1, os_)

    # --- NumPy (CPU) -------------------------------------------------------
    out_np = corner_function_numpy_batch(B_cpu, X_cpu)
    t_np = time_it(lambda: corner_function_numpy_batch(B_cpu, X_cpu), repeats)
    report("NumPy (CPU)", t_np, t_np, bytes_i32, None)

    def max_err(out):
        return float(np.max(np.abs(np.asarray(out, dtype=np.float64) - out_np)))

    # --- CuPy (GPU, high-level) --------------------------------------------
    if CUPY_AVAILABLE:
        try:
            B_gpu = cp.asarray(B_cpu)
            X_gpu = cp.asarray(X_cpu)
            sync = cp.cuda.Stream.null.synchronize
            t_cp = time_it(lambda: corner_function_cupy_batch(B_gpu, X_gpu), repeats, sync)
            err = max_err(cp.asnumpy(corner_function_cupy_batch(B_gpu, X_gpu)))
            report("CuPy (data already on GPU)", t_cp, t_np, bytes_i32, err)
            del B_gpu, X_gpu
        except Exception as e:
            print(f"  CuPy failed ({type(e).__name__}: {e})")

    # --- Numba CUDA (GPU, hand-written kernels) ----------------------------
    if NUMBA_AVAILABLE:
        try:
            nb_float = numba.float32 if np_float == np.float32 else numba.float64
            naive, coal, coal_bl = make_numba_kernels(nb_float)
            sync = cuda.synchronize

            # Host->device copies, timed on their own
            BT_i32 = np.ascontiguousarray(B_cpu.T)
            BT_u8 = BT_i32.astype(np.uint8)
            XT = np.ascontiguousarray(X_cpu.T)

            def h2d():
                cuda.to_device(B_cpu)
                cuda.to_device(X_cpu)
            t_h2d = time_it(h2d, repeats, sync)

            B_d, X_d = cuda.to_device(B_cpu), cuda.to_device(X_cpu)
            BT_d, BTu8_d, XT_d = (cuda.to_device(BT_i32), cuda.to_device(BT_u8),
                                  cuda.to_device(XT))
            out_d = cuda.device_array(N, dtype=np_float)

            # v1 method: copies + conversion + copy back inside the timing
            X_cpu64 = X_cpu.astype(np.float64)

            def v1_method():
                b = cuda.to_device(np.ascontiguousarray(B_cpu, dtype=np.int32))
                x = cuda.to_device(np.ascontiguousarray(X_cpu64, dtype=np_float))
                o = cuda.device_array(N, dtype=np_float)
                launch(naive, b, x, o, N)
                sync()
                return o.copy_to_host()
            t_v1 = time_it(v1_method, repeats)
            report("Numba naive, v1 method (copies incl.)", t_v1, t_np, bytes_i32,
                   max_err(v1_method()))

            variants = [
                ("Numba naive (row-major, if)", naive, B_d, X_d, bytes_i32),
                ("Numba coalesced (transposed)", coal, BT_d, XT_d, bytes_i32),
                ("Numba coalesced + branchless", coal_bl, BT_d, XT_d, bytes_i32),
                ("Numba coalesced + branchless + uint8 B", coal_bl, BTu8_d, XT_d, bytes_u8),
            ]
            for label, kern, b_dev, x_dev, nbytes in variants:
                t = time_it(lambda: launch(kern, b_dev, x_dev, out_d, N), repeats, sync)
                report(label, t, t_np, nbytes, max_err(out_d.copy_to_host()))

            print(f"  (host->device copy of B int32 + X alone: {t_h2d*1000:.3f} ms)")
        except Exception as e:
            print(f"  Numba failed ({type(e).__name__}: {e})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--fp64", action="store_true", help="float64 everywhere")
    parser.add_argument("--quick", action="store_true", help="tiny sizes")
    parser.add_argument("--repeats", type=int, default=20)
    args = parser.parse_args()
    dtype = np.float64 if args.fp64 else np.float32

    print("=" * 84)
    print("Deep Neural Cryptography - GPU acceleration benchmark (v2)")
    print("=" * 84)
    print(f"CuPy available  : {CUPY_AVAILABLE}")
    print(f"Numba available : {NUMBA_AVAILABLE}")
    if NUMBA_AVAILABLE:
        try:
            name = cuda.get_current_device().name
            name = name.decode() if isinstance(name, bytes) else name
        except AttributeError:          # Numba CUDA simulator (NUMBA_ENABLE_CUDASIM=1)
            name = "CUDA simulator (timings meaningless)"
        print(f"GPU             : {name}")
    print("GB/s = useful bytes (read X and B once, write out once) / time")

    # Realistic workloads:
    # - k = 8  : byte-level corner functions (per-bit S-box evaluations, ~1024/S-box)
    # - k = 128: full-state corner functions (used inside the symmetry attack)
    if args.quick:
        sizes = [(2_000, 8), (300, 128)]
        args.repeats = min(args.repeats, 2)
    else:
        sizes = [(1_000_000, 8), (100_000, 128), (1_000, 128)]
    for N, k in sizes:
        bench(N, k, dtype, args.repeats)
