# Native autoregressive arithmetic compression validation

Qwen3-4B BF16, pinned vLLM 0.11.0, one NVIDIA A100-SXM4-80GB. All chunks enter one native `generate()` call; concurrency is 128.

Exact recovery passed in the encoding engine and in a fresh decoder process. Repeated encoding produced an identical archive. CPU regression: 32 tests, 30 passed and 2 opt-in GPU tests skipped; the actual GPU coding checks below ran separately.

Input: 256 chunks, 184,976 tokens, 719,589 bytes. Chunk lengths range from 437 to 1024 tokens, with a 1,024-token cap. Warmup also verified empty, Unicode and embedded-EOS chunks.

| Operation | Seconds | Tokens/s | Peak allocated GiB | Peak reserved GiB | Graph replays | Refills while active |
|---|---:|---:|---:|---:|---:|---:|
| encode | 35.618 | 5,193.4 | 44.09 | 45.61 | 1,857 | 128 |
| decode | 37.203 | 4,972.1 | 44.31 | 45.61 | 1,857 | 128 |

    , 15.51% of input (6.45× smaller). Shared model weights are external. Timing includes coding, bundling and file I/O; initialization,   raph capture and warmup are excluded. GPU peaks include weights and the preallocated KV pool.

## Reproducible execution

The initial default compiler configuration failed the full fresh-process checksum check. The supported configuration uses native full decode CUDA graphs with compilation level 0, deterministic PyTorch operations, `PYTHONHASHSEED=0`, `CUBLAS_WORKSPACE_CONFIG=:4096:8`, disabled matmul TF32, in-process synchronous scheduling, disabled prefix caching, and 16,384 fixed KV-cache blocks. These settings are recorded in each archive. The compression API rejects unsupported compiler/runtime profiles before coding. See [usage](README.md#native-autoregressive-chunk-compression).

The GPU CDF reduction/scan equivalence check passed at the model vocabulary size. CPU tests cover interval equality and rare symbols, real arithmetic round trips, request row reordering, refill, partial-prefill discard, empty/Unicode chunks, failure cleanup, overwrite rejection, and runtime identity checks.

## Artifacts

Artifacts are in `/tmp/hyperzip-ar-valid 

Source SHA-256: `2d7a35d4e6bba70070db4ed3fd33beec0314cba631a0409037b4aa30808eda95`.
Model revision: `1cfa9a7208912126459214e8b04321603b3df60c`.
