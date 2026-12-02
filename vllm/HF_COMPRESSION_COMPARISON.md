# vLLM versus Hugging Face: actual arithmetic compression

One A100-SXM4-80GB, Qwen3-4B BF16, identical pinned model/tokenizer revision, 184,976 tokens / 719,589 bytes / 256 chunks, up to 1,024 tokens per chunk, batch capacity 128.

Both implementations encode real arithmetic streams and decode in a fresh process with exact byte recovery. Both use full-vocabulary FP32 softmax, the same integer CDF, CPU arithmetic coder and bundle framing. Times include tokenization/request preparation, cached inference, CDF/transfer, coding, framing and file I/O. Loading and warmup are excluded. One timed full-workload pass per operation.

| Operation | vLLM seconds | HF seconds | vLLM tokens/s | HF tokens/s | vLLM speedup |
|---|---:|---:|---:|---:|---:|
| encode | 35.618 | 109.576 | 5,193.4 | 1,688.1 | 3.08× |
| decode | 37.203 | 111.684 | 4,972.1 | 1,656.2 | 3.00× |

| Backend / operation | Peak allocated GiB | Peak reserved GiB |
|---|---:|---:|
| vLLM / encode | 44.09 | 45.61 |
| vLLM / decode | 44.31 | 45.61 |
| HF / encode | 16.52 | 55.02 |
| HF / decode | 16.73 | 33.58 |

Allocated and reserved memory measure different things: vLLM includes its fixed, preallocated KV pool, while HF grows DynamicCache and retains freed allocator blocks. These peaks describe the measured configurations, not minimum memory requirements.

| Backend | Arithmetic payload bytes | Complete file bytes |
|---|---:|---:|
| vLLM | 75,312 | 111,622 |
| HF | 75,305 | 108,243 |

Arithmetic payloads differ by 7 bytes (under 0.01%). Complete file sizes also reflect different runtime metadata. Shared model weights are external.

## What is being compared

vLLM uses native continuous refill and full decode CUDA graphs with compilation level 0. HF uses eager cached `model.forward` with PyTorch SDPA, ordered groups of 128, and removes finished DynamicCache rows; the next group starts after the current group drains. This is a comparison of those complete implementations, including their scheduling and attention/cache differences, rather than an isolated CUDA graph speedup measurement.

- vLLM: 1,974 token-step batches, mean active batch 93.71.
- HF: 2,037 token-step batches, mean active batch 90.81.

## Reproduce

First produce the native workload with the coding benchmark documented in [README](README.md#native-autoregressive-chunk-compression). Then run:

```bash
PYTHONHASHSEED=0 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=8 PYTHONPATH=vllm \
  vllm/.venv/bin/python vllm/benchmarks/benchmark_hf_chunks.py \
  --workload /tmp/hyperzip-ar-validation-20261030/measured/workload.json \
  --output /tmp/hyperzip-hf-comparison-new-run
```

HF artifacts: `/tmp/hyperzip-hf-comparison-20261030` (`encode.json`, `decode.json`, `compressed.vab`, `restored.txt`, `run.log`, `cpu-tests.log`, `gpu.txt`, and frozen `source/`). vLLM artifacts: `/tmp/hyperzip-ar-validation-20261030/measured`. Both new HF benchmark correctness tests passed.

Model revision: `1cfa9a7208912126459214e8b04321603b3df60c`. Torch: `2.8.0+cu128`; Transformers: `4.55.2`; vLLM: `0.11.0`.
Source SHA-256: `2d7a35d4e6bba70070db4ed3fd33beec0314cba631a0409037b4aa30808eda95`.
