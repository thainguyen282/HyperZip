# Compact independent-stream compression results

2026-10-30. Qwen3-4B BF16, vLLM 0.11.0, one NVIDIA A100-SXM4-80GB.

**Lossless validation passed:** all three fresh-process full-workload decoders recovered every original token ID and UTF-8 byte. The shorter-final-chunk case also passed. All three full-workload encoders produced byte-identical archives.

## Input and storage

The source is a verified prefix of `datasets/enwiki8_full.txt`: **994,358 bytes, 262,144 tokens, 256 chunks of exactly 1,024 tokens**. Native capacity is 128. No adjustment for a UTF-8 boundary was needed.

| File component | Bytes |
|---|---:|
| Arithmetic payloads, including coder termination/padding | 100,660 |
| 256 unsigned 16-bit stream lengths | 512 |
| Unsigned 16-bit final-chunk token count | 2 |
| **Additional framing** | **514** |
| **Complete archive** | **101,174** |

Framing is **0.508% of the file**. The complete file is **9.83× smaller** than the original. Individual payloads range from 66 to 568 bytes, below the enforced 65,535-byte limit.

The archive has no target IDs, source text, prompt, model/runtime metadata, checksum, magic/version marker, or outer zlib compression. Prompt/model/runtime/coding configuration is external; shared model weights are not counted. The external validation and reporting files are not part of the archive and are not needed by the public decoder.

## Timings

| Run | Encode seconds | Encode tokens/s | Decode seconds | Decode tokens/s | Exact recovery |
|---|---:|---:|---:|---:|---|
| 1 | 43.739620 | 5993.3 | 45.184055 | 5801.7 | Passed |
| 2 | 43.760713 | 5990.4 | 45.168180 | 5803.7 | Passed |
| 3 | 43.741840 | 5993.0 | 45.152908 | 5805.7 | Passed |
| **Median** | **43.741840** | **5993.0** | **45.168180** | **5803.7** | **3/3 passed** |

Encoding includes source tokenization, exact token slicing, inference, probability conversion, CPU arithmetic coding, framing, and file writing. Decoding includes archive reading, inference, arithmetic decoding, detokenization, and restored-file writing. Loading, graph capture, warmup, source-file reading, and external equality checks are excluded.

## GPU execution and native batching

| Operation | Peak allocated GiB | Peak reserved GiB | Graph replays | Requests admitted | Admissions beyond capacity |
|---|---:|---:|---:|---:|---:|
| encode | 44.09 | 45.61 | 2046 | 256 | 128 |
| decode | 44.31 | 45.61 | 2046 | 256 | 128 |

These values were identical across all three full-workload repeats. GPU peaks include model weights and the fixed KV pool. Each operation submitted all requests in one native generation call and recorded 2,048 sampling steps with 128 active requests each. vLLM admitted the queued second cohort after the first completed. Refill **while other requests remained active** was zero because the first cohort had equal prompt and target lengths; this is distinct from the 128 admissions beyond capacity. No external chunk-group loop or custom scheduler was used.

## Shorter final chunk

The second workload has 994,306 source bytes and 262,127 tokens: 255 chunks of 1,024 tokens and one of 1,007 tokens. Fresh-process decoding recovered all tokens and bytes exactly.

| Encode seconds | Decode seconds | Payload bytes | Complete file bytes | Framing bytes |
|---:|---:|---:|---:|---:|
| 43.725700 | 45.085155 | 100655 | 101169 | 514 |

Both operations recorded 2,046 graph replays, 2,031 sampling steps with 128 active requests, and 17 steps with 127 active requests. This also exercises completing the final stream before other streams while storing all streams in original order.

## Validation and reproduction

The CPU suite passed 36 tests with one opt-in GPU test skipped. The eight real GPU encode/decode processes above ran separately and passed. Tests cover 1,023/1,024/1,025-token boundaries, empty input, Unicode crossing token slices, embedded EOS warmup, framing limits, truncated fields, request reordering, partial-prefill discard, failure cleanup, and interval equivalence including rare symbols.

The tested profile uses in-process synchronous execution, no prefix caching or speculation, deterministic PyTorch operations, disabled TF32, `PYTHONHASHSEED=0`, `CUBLAS_WORKSPACE_CONFIG=:4096:8`, 16,384 fixed KV blocks, and `compilation_config={"level":0,"cudagraph_mode":"FULL_DECODE_ONLY"}`. The context limit was 1,028, capacity 128, and batched-token limit 8,192. This validates the pinned configuration; it does not establish decoding portability across hardware or batching settings. Compact archives omit checksums and cannot detect all corruption or configuration mismatches on their own.

Model/tokenizer revision: `1cfa9a7208912126459214e8b04321603b3df60c`. Python 3.10.14; Torch 2.8.0+cu128; Transformers 4.55.2.

```bash
PYTHONPATH=vllm HF_HUB_OFFLINE=1 OMP_NUM_THREADS=8 \
  vllm/.venv/bin/python vllm/benchmarks/benchmark_compact.py \
  --input datasets/enwiki8_full.txt --output /tmp/hyperzip-compact-new-run
```

[Machine-readable measurements and source hashes](COMPACT_COMPRESSION_RESULTS.json). [API and format usage](README.md#compact-independent-streams).

Full archives, restored files, logs, external ground truth, configuration and frozen source: `/tmp/hyperzip-compact-20261030`. CPU test log: `/tmp/hyperzip-compact-cpu-tests-final.log`.

Full-workload archive SHA-256: `e089d4ffe4f013afc75d4363670b2a42c26b827d4ce0ee68d541e5a11c4dd0d6`.

The earlier benchmark used 184,976 tokens with unequal chunk lengths. Its throughput and compression ratio are not a controlled comparison with this new 262,144-token workload. HF was not rerun.
