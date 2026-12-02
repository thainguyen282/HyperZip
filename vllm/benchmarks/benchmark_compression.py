"""Actual arithmetic compression, including CDF, transfer, coder and framing."""
import argparse
import hashlib
import importlib.metadata
import json
import statistics
import time
from pathlib import Path

from vllm_ac.config import MODEL_ID, MODEL_REVISION
import math


def split_text(text, tokenizer, limit):
    """Split at Unicode character boundaries, preserving all source text exactly."""
    if not text:
        return []
    pending = [text]
    chunks = []
    while pending:
        part = pending.pop()
        ids = list(tokenizer.encode(part, add_special_tokens=False))
        if len(ids) <= limit:
            chunks.append({"text": part, "target_ids": ids})
        else:
            if len(part) < 2:
                raise ValueError("One Unicode character exceeds the target token limit")
            middle = len(part) // 2
            pending.extend([part[middle:], part[:middle]])
    if ''.join(chunk['text'] for chunk in chunks) != text:
        raise RuntimeError("Chunking did not preserve input text")
    return chunks


def summarize(samples, tokens):
    ordered = sorted(samples)
    median = statistics.median(samples)
    return {
        "samples_seconds": samples,
        "median_seconds": median,
        "mean_seconds": statistics.mean(samples),
        "min_seconds": min(samples),
        "max_seconds": max(samples),
        "p95_seconds": ordered[max(0, math.ceil(.95 * len(ordered)) - 1)],
        "target_tokens_per_second": tokens / median,
    }


def run(args):
    import torch
    from transformers import AutoTokenizer
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required')
    raw = Path(args.input).read_bytes() if args.input else 'The rain stopped. Tiếng Việt 🌧'.encode()
    print(f'Preparing {len(raw)} input bytes for {args.backend}', flush=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
    chunks = split_text(raw.decode('utf-8'), tokenizer, args.chunk_tokens)
    if not chunks:
        raise ValueError('Nonempty input required')
    count = sum(len(c['target_ids']) for c in chunks)
    output_dir = Path(args.output).parent
    if args.backend == 'vllm':
        from vllm import LLM
        from vllm_ac.compression import decompress
        llm = LLM(model=MODEL_ID, revision=MODEL_REVISION, tokenizer_revision=MODEL_REVISION,
                  dtype='bfloat16', enforce_eager=True, enable_prefix_caching=False,
                  max_model_len=4096, max_logprobs=2, seed=0)
        methods = {name: (lambda text, mode=name: llm.generate(
            args.prompt, reconstruction_target=text, arithmetic_encode=True,
            compression_mode=mode, use_tqdm=False)) for name in ('prefix', 'prefill')}
        decode = lambda archive: decompress(llm, archive)
    else:
        from transformers import AutoModelForCausalLM
        from vllm_ac.hf_compression import HFCompressor
        model = AutoModelForCausalLM.from_pretrained(MODEL_ID, revision=MODEL_REVISION,
            torch_dtype=torch.bfloat16, attn_implementation='sdpa').to('cuda').eval()
        codec = HFCompressor(model, tokenizer, MODEL_ID, MODEL_REVISION)
        methods = {
            'cached': lambda text: codec.compress(args.prompt, text),
            'cached_logsoftmax_exp': lambda text: codec.compress(args.prompt, text, reference=True),
            'prefill': lambda text: codec.compress(args.prompt, text, mode='prefill'),
        }
        decode = codec.decompress
    if args.methods:
        requested = args.methods.split(',')
        if any(name not in methods for name in requested):
            raise ValueError(f'Unsupported methods for {args.backend}: {args.methods}')
        methods = {name: methods[name] for name in requested}
    metadata = dict(backend=args.backend, model=MODEL_ID, revision=MODEL_REVISION,
        cdf='softmax-fp32-weights30-cdf24-v2', prefill_decode='padded-prefill-v1', dtype='bfloat16', gpu=torch.cuda.get_device_name(), input_sha256=hashlib.sha256(raw).hexdigest(),
        input_bytes=len(raw), target_tokens=count, prompt=args.prompt,
        chunk_ids=[c['target_ids'] for c in chunks], chunk_tokens=args.chunk_tokens,
        repeats=args.repeats, warmups=args.warmups, decode_warmup_chunks=1, torch=torch.__version__,
        vllm=importlib.metadata.version('vllm'), transformers=importlib.metadata.version('transformers'),
        timing='CUDA synchronized; tokenization, inference, CDF, transfer, arithmetic coding and framing included; loading and disk writes excluded')
    report = dict(metadata=metadata, measurements={})
    for name, encode in methods.items():
        for _ in range(args.warmups):
            encode(chunks[0]['text'])
        samples, archives = [], []
        for _ in range(args.repeats):
            torch.cuda.synchronize()
            start = time.perf_counter()
            archives = [encode(c['text']) for c in chunks]
            torch.cuda.synchronize()
            samples.append(time.perf_counter()-start)
        measurement = summarize(samples, count)
        measurement.update(payload_bytes=sum(a.payload_bytes for a in archives),
                           archive_bytes=sum(len(a.archive) for a in archives))
        measurement['source_bytes_per_second'] = len(raw)/measurement['median_seconds']
        measurement['archive_ratio'] = measurement['archive_bytes']/len(raw)
        measurement['payload_ratio'] = measurement['payload_bytes']/len(raw)
        measurement['payload_bits_per_token'] = 8*measurement['payload_bytes']/count
        # Decode with only the archive and model: source tokens are not passed.
        # Validate all chunks, not a sampled subset. Never count failed decodes.
        for i, archive in enumerate(archives):
            (output_dir / f'{args.backend}-{name}-{i}.vac').write_bytes(archive.archive)
        # Warm the decoder's searchsorted path as well as model inference.
        try:
            decode(archives[0].archive)
        except ValueError:
            pass  # Experimental prefill streams may already fail this warm-up.
        torch.cuda.synchronize()
        started = time.perf_counter()
        try:
            reconstructed = ''.join(decode(a.archive) for a in archives).encode('utf-8')
            if reconstructed != raw:
                raise ValueError('Whole-file reconstruction differs')
            torch.cuda.synchronize()
            measurement.update(roundtrip=True, decode_seconds=time.perf_counter()-started)
            measurement['decode_tokens_per_second'] = count/measurement['decode_seconds']
        except ValueError as exc:
            torch.cuda.synchronize()
            measurement.update(roundtrip=False, decode_error=str(exc))
        report['measurements'][name] = measurement
        Path(args.output).write_text(json.dumps(report, indent=2)+'\n')
        print(name, json.dumps(measurement), flush=True)
    # Isolate probability conversion on realistic Qwen vocabulary rows.
    from vllm_ac.cdf import integer_cdf, encoding_intervals, select_intervals
    torch.manual_seed(0)
    logits = torch.randn(32, len(tokenizer), dtype=torch.bfloat16, device='cuda')
    conversion = {}
    tokens = torch.randint(len(tokenizer), (32,), device='cuda')
    conversion_methods = {
        'softmax_cdf_scan': lambda: integer_cdf(logits),
        'logsoftmax_exp_cdf_scan': lambda: integer_cdf(logits, reference=True),
        'softmax_interval_reduction': lambda: encoding_intervals(logits, tokens),
        'logsoftmax_exp_interval_reduction': lambda: encoding_intervals(logits, tokens, reference=True),
    }
    if not torch.equal(encoding_intervals(logits, tokens),
                       select_intervals(integer_cdf(logits), tokens=tokens)):
        raise RuntimeError('GPU reduction/scan interval mismatch')
    for name, call in conversion_methods.items():
        for _ in range(5):
            call()
        samples = []
        for _ in range(30):
            torch.cuda.synchronize()
            started = time.perf_counter()
            call()
            torch.cuda.synchronize()
            samples.append(time.perf_counter()-started)
        conversion[name] = summarize(samples, 32)
    report['cdf_microbenchmark'] = conversion
    Path(args.output).write_text(json.dumps(report, indent=2)+'\n')


def combine(root):
    root = Path(root)
    v = json.loads((root/'vllm.json').read_text())
    h = json.loads((root/'hf.json').read_text())
    for key in ('model', 'revision', 'dtype', 'gpu', 'input_sha256', 'chunk_ids', 'prompt'):
        if v['metadata'][key] != h['metadata'][key]:
            raise ValueError(f'Incomparable runs: {key}')
    if v['metadata'].get('cdf') != h['metadata'].get('cdf'):
        raise ValueError('Incomparable runs: CDF versions differ')
    baseline_name = 'cached' if 'cached' in h['measurements'] else 'prefill'
    baseline = h['measurements'][baseline_name]['median_seconds']
    lines = ['# Arithmetic compression comparison', '',
             f"Qwen3-4B BF16, {v['metadata']['gpu']}; {v['metadata']['input_bytes']} source bytes, "
             f"{v['metadata']['target_tokens']} tokens, {len(v['metadata']['chunk_ids'])} independent chunks.", '',
             'Includes tokenization, inference, integer CDF, transfer, arithmetic coder and archive framing. '
             'Excludes model loading and disk writes. Encoding uses repeated warm samples; decoding is one full validation pass.', '',
             f'| Method | Encode tokens/s | Encode ms | Payload bytes | Archive bytes | Exact round trip | Decode tokens/s | Speed vs HF {baseline_name} |',
             '|---|---:|---:|---:|---:|---|---:|---:|']
    for backend, data in [('vllm', v), ('hf', h)]:
        for name, row in data['measurements'].items():
            speed = f"{baseline/row['median_seconds']:.3f}x" if row['roundtrip'] else 'invalid stream'
            lines.append(f"| {backend}/{name} | {row['target_tokens_per_second']:.2f} | "
                         f"{row['median_seconds']*1000:.2f} | {row['payload_bytes']} | {row['archive_bytes']} | "
                         f"{row['roundtrip']} | {row.get('decode_tokens_per_second', 0):.2f} | {speed} |")
    lines += ['', 'Prefill decoding pads unknown future tokens to preserve the encoding input length and head batch size. '
              'Any result failing reconstruction is a diagnostic encoding measurement only, '
              'not usable lossless compression speedups. Matching model names or close log probabilities '
              'do not imply identical integer CDFs. Archives require the original backend and numerical execution configuration.', '',
              'vLLM prefix mode repeats prompt prefill for each token (prefix caching disabled); HF cached mode '
              'retains KV cache. This benchmark exposes that cost and does not claim an optimized vLLM decoder.', '',
              '| CDF conversion, 32 random vocabulary rows (vLLM process) | Median ms |', '|---|---:|']
    for name, row in v['cdf_microbenchmark'].items():
        lines.append(f"| {name} | {row['median_seconds']*1000:.3f} |")
    lines += ['', 'This microbenchmark isolates probability/CDF conversion, not model inference. '
              'Direct softmax avoids log-softmax/exp; integer prefix reduction also avoids the encoder CDF scan. '
              'This is an optimization candidate, not a claim of globally optimal kernels.', '']
    (root/'report.md').write_text('\n'.join(lines))
    print('\n'.join(lines))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--backend', choices=['vllm', 'hf'])
    parser.add_argument('--output')
    parser.add_argument('--methods', help='Comma-separated methods to run; default: all backend methods')
    parser.add_argument('--report')
    parser.add_argument('--input')
    parser.add_argument('--prompt', default='Continue:\n')
    parser.add_argument('--chunk-tokens', type=int, default=128)
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--warmups', type=int, default=1)
    args = parser.parse_args()
    if args.report:
        combine(args.report)
    else:
        if not args.backend or not args.output or args.repeats < 1 or args.warmups < 0 or args.chunk_tokens < 1:
            parser.error('Require backend, output, positive repeats/chunk-tokens and nonnegative warmups')
        run(args)
