# Kernel Golf

Five fixed courses. Same problem size, same inputs, same tolerance for everyone.
Fastest verified kernel wins, and every entry carries its replay as proof.

| Challenge   | Size                         | What fights back |
|-------------|------------------------------|------------------|
| `transpose` | 4096 x 4096 fp32             | coalescing on both the read and the write |
| `reduce`    | 2^24 fp32 into one number    | bandwidth, divergence, the last warp |
| `softmax`   | 4096 rows x 1024 cols        | two passes, numerical stability |
| `histogram` | 256 bins over 2^24 ints      | atomic contention |
| `matmul`    | 1024 x 1024 fp32             | the roofline itself |

Signatures, launches and tolerances live in [`challenges.toml`](challenges.toml).
The naive-but-honest baselines live in [`reference/`](reference/).

## Play

```bash
# on a box with an NVIDIA GPU, Docker and the sandbox image from agent/
python golf/checker.py transpose my_transpose.cu --name you
# transpose: 412.3 us (2.71x reference), rank #3
```

Want a different shape? Put this on the first line of your file:

```cuda
// @launch grid=(128,128,1) block=(32,8,1) smem=0
```

Grid, block and shared memory are yours. Problem size and inputs are not.

## What the checker does

1. **Validate**: exact signature, only the kernel file, a legal block shape.
2. **Build** reference and submission with the same generated host harness.
3. **Verify** outputs on three seeded inputs (exact for ints, `rtol`/`atol` for floats).
   A wrong answer never gets timed.
4. **Time** 20 uninstrumented runs each; median and spread are recorded.
5. **Trace** the submission under NVBit and attach the `.wscope` to the entry.

## Hosted board

```bash
uvicorn api:app --app-dir golf --port 8001
```

| Route | |
|---|---|
| `GET  /golf/challenges` | the course |
| `GET  /golf/{challenge}/leaderboard` | best run per player |
| `POST /golf/{challenge}/submit` | `{"name", "source"}` → rank, time, speedup, percentile |
| `GET  /golf/entries/{id}` | one entry with its source |
| `GET  /golf/entries/{id}/trace` | its replay, ready for the player |

Submissions are serialized on one lock so two timings never share the GPU.
