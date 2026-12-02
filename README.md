# Deep Neural Cryptography — Pedagogical Implementation

Progressive Python implementation of the paper
**"Deep Neural Cryptography"** by David Gerault¹, Anna Hambitzer¹, Eyal Ronen², and Adi Shamir³ (2026).

¹ Cryptography Research Center, Technology Innovation Institute (TII, Abu Dhabi)
² Tel Aviv University
³ Weizmann Institute of Science

> Implemented as part of a research internship at **Sapienza University of Rome**,
> in the group of **Prof. Daniele Venturi**, as an exercise assigned by the supervisor.
> Reproduction based solely on the published paper — the code is independent from any
> reference implementation.

---

## Overview

The paper of Gerault, Hambitzer, Ronen & Shamir shows that if a symmetric cipher is
implemented as a **Deep Neural Network** using standard **ReLU** activations, then
sending **real-valued** inputs (instead of the usual binary inputs) breaks the cipher
in **linear time** in the key size — dramatically faster than exhaustive search or even
Grover's quantum algorithm.

This repository implements the paper's construction step by step, applied to **AES-128**:

1. Build **corner functions** — the fundamental ReLU brick (Section 4).
2. Compose them into `NN_XOR`, `NN_ARK`, `NN_SB` (S-box), `NN_MC` (MixColumns), `NN_SR` (ShiftRows).
3. Assemble a full **AES-as-DNN** verified against the FIPS-197 test vector.
4. Reproduce the **exponential gap** on the toy unstructured-search problem (Section 5).
5. Reproduce the **symmetry attack** that recovers the AES key in linear time (Algorithms 4-5, Section 7).

The code is intentionally **pedagogical**, not optimized — it prioritizes readability
over raw performance.

---

## Structure

```
implementation_papier_recherche/
├── README_EN.md                    # ← this file
├── impl_00_README.md               # French version (companion doc)
├── impl_01_corner_functions.py     # Fundamental brick (Section 4)
├── impl_02_nn_xor_blocks.py        # NN_XOR, NN_ARK
├── impl_03_nn_sbox.py              # NN_SB (S-box via corner functions)
├── impl_04_nn_mixcolumns.py        # NN_MUL2, NN_MUL3, NN_MC, NN_SR
├── impl_05_aes_as_dnn.py           # Full AES realized as a DNN (Algorithm 2)
├── impl_06_toy_gap.py              # Exponential binary-vs-real gap (Section 5)
├── impl_07_symmetry_attack.py      # Symmetry attack (Algorithms 4-5, Section 7)
├── impl_08_gpu_acceleration.py     # GPU corner function: CuPy + Numba CUDA kernels, benchmark v2
├── aes_pedagogique.py              # Standard AES reference implementation
├── explications_consolidees.md     # Consolidated notes (French)
├── cheatsheet_presentation.md      # Presentation cheatsheet (French)
├── requirements.txt
└── LICENSE
```

---

## What each file demonstrates

### `impl_01_corner_functions.py` — the fundamental brick

`corner_b(x) = ReLU( Σᵢ:bᵢ=1 xᵢ + Σᵢ:bᵢ=0 (1 - xᵢ) - k + 1 )`

Shows that on the `2^k` corners of the hypercube, `corner_b` equals 1 at `b`, 0 elsewhere.
On the center point `(0.5, …, 0.5)` it returns 0. On real inputs outside the cube, it can
return very large values — the leak that the attack exploits.

### `impl_02_nn_xor_blocks.py` — XOR as a ReLU composition

`|x₁ - x₂| = ReLU(x₁ - x₂) + ReLU(x₂ - x₁)`

Verifies that `NN_XOR2` on binary inputs equals standard XOR, and shows how the same
network — evaluated on real inputs — reveals the key `k` because `|x - k|` is symmetric
around `k`.

### `impl_03_nn_sbox.py` — the AES S-box as ReLU

Reproduces the AES S-box exactly on the 256 binary inputs, using approximately
128 corner functions per output bit → 1024 neurons per S-box, matching the paper's count.

### `impl_04_nn_mixcolumns.py` — MixColumns as ReLU

Implements `NN_MUL2` and `NN_MUL3` as lookup tables over corner functions
(since GF(2⁸) multiplication is non-linear at the bit level due to the reduction
modulo the AES polynomial), then composes them into a full `NN_MC` matching MixColumns.
`NN_SR` (ShiftRows) is a pure topological permutation and adds **zero neurons**.

### `impl_05_aes_as_dnn.py` — full AES as a DNN

Complete composition:
`NN_ARK + 9 × (NN_SB + NN_SR + NN_MC + NN_ARK) + NN_SB + NN_SR + NN_ARK`

Verified against the **FIPS-197** test vector and on random `(plaintext, key)` pairs.
Approximately **130 000 neurons** per encryption. Runtime ~30-60 seconds per encryption
in unoptimized pure-NumPy Python (see notes on performance below).

### `impl_06_toy_gap.py` — the exponential gap

Empirically demonstrates the paper's toy result (Section 5):

| k | Binary attacker (avg queries) | Real attacker (avg queries) |
|---|---|---|
| 8 | ~115 | 8 |
| 20 | thousands (~1 s) | 20 (<1 ms) |
| 128 | ~10³⁸ | 128 |

The real-valued attacker even **beats Grover's quantum algorithm** for this problem.

### `impl_08_gpu_acceleration.py` — GPU acceleration (personal extension)

Personal follow-up to the internship: ports the corner function primitive
(which dominates the runtime of NN_SB and full AES-as-DNN) to the GPU with
two complementary approaches:

- **CuPy** — drop-in NumPy on CUDA (high-level GPU stack).
- **Numba `@cuda.jit`** — hand-written CUDA kernels, one thread per corner function.

**Benchmark v2** (NVIDIA T4 on Google Colab, float32, N = 100,000 corner functions,
k = 128 inputs each, 20 repeats, warm-up excluded, GPU synchronized before the clock stops):

| Variant | Time | vs NumPy | Useful bandwidth |
|---|---|---|---|
| NumPy (CPU) | 112.9 ms | 1× | 0.9 GB/s |
| CuPy (data already on GPU) | 2.76 ms | 41× | 37 GB/s |
| Numba naive, **v1 method** (host↔device copies timed) | 47.1 ms | 2.4× | — |
| Numba naive (row-major layout, data on GPU) | 2.45 ms | 46× | 42 GB/s |
| Numba coalesced (transposed layout) | 0.41 ms | 276× | 252 GB/s |
| Numba coalesced + branchless + `uint8` B | **0.27 ms** | **418×** | 238 GB/s |

What each step changes:

1. **Fair measurement.** The v1 benchmark (Aug 2026) timed the Numba kernel together
   with the host→device copies (≈ 26 ms on their own) while CuPy was timed with data
   already on the GPU. v1 therefore measured transfers, not the kernel. The "v1 method"
   row reproduces that bias on purpose.
2. **Memory coalescing.** In the naive kernel each thread reads its own row of a
   row-major (N, k) array, so the 32 threads of a warp touch addresses k elements apart.
   Transposing to (k, N) makes neighbouring threads read neighbouring addresses:
   one memory transaction per warp, **6× faster**.
3. **Fewer bytes.** Storing the bits of B as `uint8` instead of `int32` cuts the
   traffic for that matrix by 4×.

The final kernel is **~10× faster than CuPy** (which materializes an (N, k) temporary)
and reaches **~250 GB/s, about 78% of the T4's 320 GB/s peak**: it is **memory-bound**.
Removing the branch alone brings nothing, as expected for a memory-bound kernel.
In float64 the time roughly doubles with the bytes moved, which confirms it.

Numerical correctness: `max_err = 0` on k = 128 (≈ 5e-7 in float32 on k = 8).
On tiny inputs (N = 1,000) the GPU barely helps: launch overhead dominates.

Run it yourself with
`python impl_08_gpu_acceleration.py` (add `--fp64` or `--quick`).

### `impl_07_symmetry_attack.py` — the main attack

The core of the paper (Algorithms 4-5, Section 7.1-7.2). Recovers the AES key in
linear time by exploiting the symmetry of `|x - k|`:

- For each key bit `i`, generate 4 plaintexts differing on bit `i` by `±ε` around 0 and around 1.
- Encrypt the 4 plaintexts through `NN_AES`.
- The pair that produces a **collision** in the ciphertexts reveals `k_i`.

Cost: **512 encryptions to recover a full 128-bit key** — versus 2¹²⁸ for brute force.

Verified: on the FIPS-197 key, the attack correctly recovers `k_0 = 0`. The collision
gap is exactly 0.0 for the right pair vs ~10³⁷ for the wrong one.

---

## Dependencies between files

```
   impl_01                                  (corner functions)
       │
       ├─────────────────────────►  impl_06  (uses 01 only, exponential gap)
       ▼
   impl_02  (uses 01)                       (NN_XOR, NN_ARK)
       │
       ▼
   impl_03  (uses 01, 02)                   (NN_SB)
       │
       ▼
   impl_04  (uses 01, 02)                   (NN_MC, NN_SR)
       │
       ▼
   impl_05  (uses 02, 03, 04)               (full AES-as-DNN)
       │
       ▼
   impl_07  (uses 02, 03, 04, 05)           (symmetry attack)
```

---

## Results reproduced

| File | Claim verified | Status |
|---|---|---|
| `impl_01` | Corner functions behave as specified | ✅ |
| `impl_02` | `NN_XOR` equals XOR on binary inputs | ✅ |
| `impl_03` | `NN_SB` equals the AES S-box on all 256 inputs | ✅ |
| `impl_04` | `NN_MUL2`, `NN_MUL3`, `NN_MC` match reference | ✅ |
| `impl_05` | AES-as-DNN matches AES on the FIPS-197 test vector | ✅ |
| `impl_06` | Exponential `2^k` vs `k` gap observed empirically | ✅ |
| `impl_07` | Key bit `k_0` recovered via symmetry attack | ✅ |

---

## Installation & usage

### Requirements

- Python **3.10+**
- NumPy

### Install

```bash
git clone https://github.com/battisteb/deep-neural-cryptography.git
cd deep-neural-cryptography
pip install -r requirements.txt
```

### Run any file directly (each is self-executable)

```bash
python impl_01_corner_functions.py
python impl_02_nn_xor_blocks.py
python impl_03_nn_sbox.py
python impl_04_nn_mixcolumns.py
python impl_05_aes_as_dnn.py         # ~30-60 s
python impl_06_toy_gap.py
python impl_07_symmetry_attack.py    # 1 bit, fast
python impl_07_symmetry_attack.py --full  # 8 first bits, slower
```

### Recommended learning path

1. **Corner functions** (`impl_01`) — understand the fundamental building block.
2. **XOR as DNN** (`impl_02`) — see how `|x - k|` leaks the key.
3. **S-box** (`impl_03`) — each output bit = a sum of ~128 corners.
4. **Full AES** (`impl_05`) — verify on FIPS-197 that the DNN really *is* AES.
5. **Toy gap** (`impl_06`) — the "aha" moment: real inputs are exponentially more powerful.
6. **Attack** (`impl_07`) — combine everything: linear-time key recovery.

---

## Correspondence with the paper

| Code | Paper |
|---|---|
| `corner_function(b, x)` | Definition 3 (Section 4) |
| `nn_xor2` | Figure 3.b |
| `nn_sb_byte` | Section 6 (NN_SB) |
| `nn_mc_column` | Algorithm 3 (Section 6) |
| `nn_aes_encrypt` | Algorithm 2 |
| `attack_real` (impl_06) | Exponential gap proof (Section 5) |
| `gen_pairs_sym` | Algorithm 5 (Section 7.1) |
| `recover_key_symmetry` | Algorithm 4 (Section 7.1) |

---

## Performance notes

These implementations are **pedagogical**, not optimized:

- Each S-box evaluates 1024 corner functions in pure Python.
- Each AES-as-DNN encryption takes ~30-60 seconds.
- A vectorized (NumPy tensor) or JAX/PyTorch version would run in <1 second.

For production-grade experimentation, one could:

- Precompile the S-boxes into weight matrices once.
- Use JAX or PyTorch (with GPU) for batched forward propagation.
- Batch multiple encryptions.

Readability was prioritized to make the attack mechanics transparent.

---

## Reference

If you use this implementation, please cite the original paper:

```bibtex
@article{gerault2026deep,
  title  = {Deep Neural Cryptography},
  author = {Gerault, David and Hambitzer, Anna and Ronen, Eyal and Shamir, Adi},
  year   = {2026}
}
```

---

## Acknowledgments

- **Prof. Daniele Venturi** (Sapienza University of Rome) for supervising the internship
  and assigning this reproduction exercise.
- The paper's authors for making their work publicly available.

---

## Disclaimer

This is a personal, pedagogical implementation for research learning purposes.
It is not affiliated with, nor endorsed by, the paper's authors, TII, Tel Aviv University,
Weizmann Institute of Science, or Sapienza University of Rome.
Results may differ slightly from the paper due to random seeds or minor implementation choices.

---

## License

Released under the **MIT License** — see [`LICENSE`](LICENSE) for details.
