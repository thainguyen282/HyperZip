# Native language-model arithmetic compression

The optional vLLM plugin makes `LLM.generate(prompt, reconstruction_target=chunks,
output_path=...)` compress independent text chunks into one file. Target requests
use autoregressive arithmetic compression by default. Calls without a target use
normal native generation.

The installed plugin identifiers `TeacherForcedScoring` and
`teacher_forced_scoring` retain their historical names for configuration compatibility.

## Native autoregressive chunk compression

The compression mode uses the existing sampling hook and submits every chunk in
one native `generate()` call. vLLM owns continuous batching, request refill and
KV caches; `max_num_seqs=128` bounds concurrency even when 256 chunks are supplied.
CUDA graphs cover native model execution. The CPU arithmetic coder runs outside
graph capture.

Set these before importing vLLM or creating the engine:

```bash
export VLLM_CUSTOM_PATCHES=TeacherForcedScoring VLLM_PLUGINS=teacher_forced_scoring
export VLLM_ENABLE_V1_MULTIPROCESSING=0 VLLM_AC_ENABLE=0
export PYTHONHASHSEED=0 CUBLAS_WORKSPACE_CONFIG=:4096:8
```

```python
from pathlib import Path
import torch
from vllm import LLM
from vllm_ac.config import MODEL_ID, MODEL_REVISION
from vllm_ac.compression import decompress

torch.use_deterministic_algorithms(True)
torch.backends.cuda.matmul.allow_tf32 = False

llm = LLM(model=MODEL_ID, revision=MODEL_REVISION,
          tokenizer_revision=MODEL_REVISION, dtype="bfloat16",
          max_model_len=1100, max_num_seqs=128, max_num_batched_tokens=8192,
          enable_prefix_caching=False, enforce_eager=False, seed=0,
          num_gpu_blocks_override=16384,
          compilation_config={"level": 0, "cudagraph_mode": "FULL_DECODE_ONLY"})
path = llm.generate("Continue:\n",
    reconstruction_target=["First chunk.", "Second independent chunk."],
    output_path="compressed.vab")
restored = decompress(llm, Path(path).read_bytes())
assert restored == "First chunk.Second independent chunk."
```

Supply a single shared prompt and a nonempty list of text chunks (empty chunks
are allowed). Prompt and each chunk must fit the model context. Output is a
`Path` to one ordered bundle; existing paths are never overwritten. Decode returns
the concatenated text. The archive contains prompt IDs, chunk lengths, model and
execution metadata, checksums and arithmetic streams, never target IDs, original
text or probability tables. Existing VAC2/VAB1 helpers provide framing.

Every valid native sampling step computes one FP32 full-vocabulary softmax and
uses the existing 30-bit integer weights / positive 24-bit CDF. Encoding reduces
the target prefix mass; decoding scans the same weights. Only the selected token
and interval bounds cross to the CPU. There are no score objects, top-k searches
or full-vocabulary CPU transfers. Completed compressed streams are retrieved in
one worker RPC after generation; request state is cleared on success or failure.

This mode requires pinned vLLM 0.11.0, one GPU, synchronous non-speculative
execution, in-process scheduling and disabled prefix caching. Use the deterministic
settings, fixed KV block count, and graph-only configuration above. The default
compiler configuration failed the full-workload checksum check; it is rejected
by this mode. Choose enough KV blocks for all active contexts to avoid preemption.
Decode must use the same model, runtime, engine settings and chunk order. Integer accumulation alone
does not make model logits batch invariant. Checksums reject incorrect recovery;
cross-hardware or changed-batch decoding is not supported.

Run real compression and fresh-process decompression on the default 256 chunks
of up to 1,024 tokens, capacity 128:

```bash
PYTHONHASHSEED=0 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=8 PYTHONPATH=vllm \
  vllm/.venv/bin/python vllm/benchmarks/benchmark_autoregressive.py \
  --backend codec --output vllm/results/ar-codec-run
```

The coding benchmark configures the deterministic runtime and graph-only engine
automatically. Its warmup also verifies empty, Unicode and embedded-EOS chunks.
Choose a new output directory per run. `encode.json` and `decode.json` report
payload/file sizes, time including coding and file I/O, memory peaks, graph replay
counts and request refill counts. Loading, graph capture and warmup are excluded.
`compressed.vab` and `restored.txt` are the actual outputs. The decoder uses a
fresh model process and verifies source bytes. Add `--smoke-tokens 20 --batch 1`
for a small check.

See [the HF compression comparison](HF_COMPRESSION_COMPARISON.md) for a real
batch-128 cached SDPA baseline on the identical chunks, including fresh-process
decoding, timings, memory and compressed sizes. The reusable HF runner is
`benchmarks/benchmark_hf_chunks.py`.


## Setup

From the HyperZip root, use Python 3.10 or newer:

```bash
python3.10 -m venv vllm/.venv
vllm/.venv/bin/python -m pip install -e ./vllm
```

The package pins vLLM 0.11.0 and Transformers 4.55.2. Retain the pinned model and
tokenizer revision and the same runtime for encoding and decoding.

The public compression call needs only the prompt, target chunks, and output path.
`arithmetic_encode=True` remains accepted for older callers but is unnecessary.
`compression_mode="autoregressive"` is the default. The result is a `Path`.

Run a small example after setting the environment above:

```bash
vllm/.venv/bin/python vllm/examples/compress_target.py \
  --target 'First chunk.' --target 'Another chunk.' --output compressed.vab
```

## Validation

```bash
PYTHONPATH=vllm vllm/.venv/bin/python -m unittest discover -s vllm/tests -v
```

The CPU suite downloads no models. To run the actual-model check after setting
all environment variables above:

```bash
RUN_VLLM_AC_AR_GPU_TESTS=1 PYTHONPATH=vllm \
  vllm/.venv/bin/python -m unittest discover -s vllm/tests -p test_autoregressive_gpu.py -v
```

[Validation results](AR_COMPRESSION_VALIDATION.md) include the 256-chunk workload,
fresh-process exact recovery, graph replay and native refill measurements.
`bash vllm/scripts/compare_autoregressive_local.sh` runs actual native compression,
fresh-process decoding, and the HF comparison in separate GPU processes.

## Existing diagnostic compression formats

Explicit `compression_mode="prefill"` and `compression_mode="prefix"` remain
available for existing single-target diagnostic callers. They return
`CompressionResult`, whose `save(path)` writes its archive. The prefill path
requires eager execution and disabled prefix caching; its decoder preserves the
encoder's padded prefill shapes. The prefix path recomputes each prefix.
Set `VLLM_AC_ENABLE=1` before initialization to use these legacy worker paths.

The native autoregressive mode reuses `cdf.py`, `codec.py`, `bundle.py`, and the
existing arithmetic coder. Its integer CDF uses FP32 softmax, 30-bit integer
weights, and a positive 24-bit frequency budget. Encoding reduces the selected
prefix mass; decoding scans the same weights. Source text, target IDs, and
probability tables are never written into the archive.

## Compact independent streams

Use the same deterministic engine configuration above. Compact mode takes one
complete UTF-8 source string, tokenizes it once, and slices token IDs into exactly
1,024-token requests except the final request. Every request retains its own
arithmetic coder. Native batching and batched interval lookup are unchanged.

```python
original = Path("input.txt").read_bytes()
path = llm.generate("Continue:\n", reconstruction_target=original.decode("utf-8"),
                    compression_mode="compact", output_path="compressed.bin")
restored = decompress(llm, path.read_bytes(), compression_mode="compact", prompt="Continue:\n")
assert restored.encode("utf-8") == original
```

The format is a big-endian unsigned 16-bit final-chunk token count, followed by
repeated unsigned 16-bit payload lengths and their arithmetic bytes through EOF.
The final count is 1–1,024 for nonempty input; empty input is two zero bytes with
no streams. Non-final chunks always contain 1,024 tokens. Each payload must fit
65,535 bytes; larger payloads are rejected. For 256 streams the file has exactly
**514 bytes beyond the arithmetic payloads** (2 + 256 × 2). Arithmetic termination
and padding are included in payload sizes. There is no outer zlib compression.

Compact mode has no magic/version marker, prompt, model identity, runtime metadata,
or checksums in the archive. Select the mode explicitly and supply the identical
prompt, model/tokenizer and execution configuration externally. Structural parsing
rejects incomplete fields and payloads, but cannot detect every corruption or
configuration mismatch. Keep original data or external checksums for validation.
All recovered IDs are concatenated before detokenization; individual token slices
need not be valid Unicode text.

Run three fresh-engine encode/decode pairs and a shorter-final-chunk validation:

```bash
PYTHONPATH=vllm HF_HUB_OFFLINE=1 OMP_NUM_THREADS=8 \
  vllm/.venv/bin/python vllm/benchmarks/benchmark_compact.py \
  --input datasets/enwiki8_full.txt --output /tmp/hyperzip-compact-new-run
```

The harness prepares an exact round-trippable source prefix, submits 256 requests
with capacity 128, and compares actual recovered token IDs and output file bytes
against the originals after timing. Ground truth is not passed to the decoder.
It reports each timing and the median, payload/file/overhead sizes, peak GPU memory,
graph replay, and request admissions. Equal-length requests can finish together;
queued admissions beyond capacity and refill while others remain active are
reported separately. Loading, graph capture, warmup, source-file reading, and
external comparisons are excluded; source tokenization, arithmetic coding, framing,
and output writing are included. Decode timing also includes archive reading.

Experiment artifacts include `config.json` (external decoding configuration),
`validation.json` (external ground truth), per-run archives and restored files,
JSON measurements, logs, `summary.json`, and `report.md`. The distributed archive
is only `compressed.bin`; ground-truth and reporting files are not needed to decode.

[Measured compact-format results](COMPACT_COMPRESSION_RESULTS.md) include three fresh-engine pairs, the shorter-final-chunk check, and an exact storage breakdown.
