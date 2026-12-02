# Measured LLM arithmetic compression

Fast teacher-forced arithmetic encoding and padded reconstruction both passed byte-exact validation on the full benchmark input.

Model: `Qwen/Qwen3-4B` at `1cfa9a7208912126459214e8b04321603b3df60c`; BF16; NVIDIA A100-SXM4-80GB.
Input: the first 4,096 characters of `datasets/enwiki8_partial.txt`: 4,101 UTF-8 bytes, 1,021 target tokens, 11 independent chunks of at most 128 target tokens.
Input SHA-256: `a658761fe42bbf7a467489729594adbe2315a913f549cce07b08dc3262e4916d`.

Encoding measurements are medians of three warm whole-input passes. Each method has one complete timed reconstruction pass after decoder warm-up. CUDA synchronization brackets timings. Tokenization, inference, integer interval construction, transfer, arithmetic coding and per-chunk framing are included; loading and disk writes are excluded.

| Method | Encode tokens/s | Encode seconds | Decode tokens/s | Exact reconstruction |
|---|---:|---:|---:|---|
| vllm_prefill | 3805.52 | 0.268 | 45.59 | yes |
| hf_prefill | 2132.44 | 0.479 | 23.88 | yes |
| hf_cached | 29.31 | 34.836 | 29.45 | yes |

vLLM prefill encoding is **1.78x faster** than HF prefill encoding in the paired run. Both use the same arithmetic coder and probability quantization and both reconstruct the original bytes.

The two prefill rows were measured in job `1469837` on the same GPU allocation, from one frozen source snapshot. The HF cached row is a separate reference from job `1469769`; input IDs, model revision, BF16 dtype, GPU model and probability format were checked equal. Cached encoding is sequential; both prefill encoders process observed text in parallel. Do not attribute that algorithmic difference solely to the inference backend.

## Probability conversion

| 32 random vocabulary rows | Median ms |
|---|---:|
| softmax_cdf_scan | 0.804 |
| logsoftmax_exp_cdf_scan | 0.810 |
| softmax_interval_reduction | 0.379 |
| logsoftmax_exp_interval_reduction | 0.385 |

Computing only selected intervals by integer reduction is **2.12x faster** than materializing a full CDF in this conversion-only microbenchmark. Direct softmax alone gives a much smaller improvement over log-softmax/exp. This result does not claim globally optimal kernels.

## Actual compressed files

| Method | Arithmetic payload bytes | Compact bundle bytes | Bundle/source |
|---|---:|---:|---:|
| vllm/prefill | 605 | 2164 | 0.528 |
| hf/prefill | 604 | 2122 | 0.517 |

Compact bundles share repeated metadata using Deflate around the arithmetic chunks. Packaging was measured separately (under 0.1 ms here), and unpacking was checked byte-for-byte against every archive used in model reconstruction. The model weights are shared externally and are not included in these sizes.

## Numerical execution

A conventional cached or shorter-prefix decoder failed to decode parallel prefill probabilities because inference shape changed their integer CDFs. The final decoder pads unknown future positions to the original input length and preserves output-head/softmax row counts. Causal attention keeps future padding outside the prediction being reconstructed. The archive stores the numerical schedule and token count, not the source tokens or probability tables.

The vLLM prefill path requires eager execution and disabled prefix caching. Keep the pinned software, model and numerical execution environment for reconstruction; cross-backend or cross-hardware bitstream portability is not established. Every reconstruction verifies the source checksum.

## Reproduce

```bash
mkdir -p vllm/results/compression-inputs
python3 - <<'PY_INPUT'
from pathlib import Path
source = Path('datasets/enwiki8_partial.txt').read_text()
Path('vllm/results/compression-inputs/enwiki8-first4096-chars.txt').write_text(source[:4096])
PY_INPUT
sbatch vllm/scripts/benchmark_compression.sbatch \
  --input vllm/results/compression-inputs/enwiki8-first4096-chars.txt \
  --methods prefill --repeats 3
```

To benchmark a complete file, replace the input path with `datasets/enwiki8_partial.txt`. To include the cached and prefix methods, omit `--methods`.

Raw samples, model/software manifests, frozen source, archives and reports:

* [Paired fast compression report](results/compression-1469837/report.md)
* [Bundle sizes and packaging timings](results/compression-1469837/bundle-report.md)
* [Combined machine-readable comparison](results/compression-1469837/final-comparison.json)
* [Cached reference and prefix baseline](results/compression-1469769/report.md)

Validation: 20 CPU tests passed; one pre-existing opt-in GPU scoring test was skipped. The actual GPU compression benchmark independently reconstructed all 11 chunks and compared the full UTF-8 input byte-for-byte. Both final backend runs completed successfully.
