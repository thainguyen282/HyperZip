"""Compact vLLM experiment: exact token slices, fresh processes, external validation."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

from vllm_ac.config import MODEL_ID, MODEL_REVISION
from vllm_ac.bundle import unpack_compact


def save(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def digest(data):
    return hashlib.sha256(data).hexdigest()


def mismatch(expected, actual):
    first = next((i for i, (a, b) in enumerate(zip(expected, actual)) if a != b), None)
    if first is None and len(expected) != len(actual):
        first = min(len(expected), len(actual))
    return dict(equal=first is None, expected_length=len(expected), actual_length=len(actual),
                first_mismatch=first)


def prefix(tok, text, ids, limit):
    """Require an actual source prefix and stable tokenization, never replacement bytes."""
    for count in range(min(limit, len(ids)), max(0, limit - 1024), -1):
        selected = ids[:count]
        candidate = tok.decode(selected, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        if text.startswith(candidate) and tok.encode(candidate, add_special_tokens=False) == selected:
            return candidate, selected
    raise ValueError('No round-trippable source prefix within the final chunk')


def prepare(args):
    from transformers import AutoTokenizer
    root = Path(args.output)
    root.mkdir(parents=True, exist_ok=False)
    tok = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
    raw = Path(args.input).read_bytes()
    text = raw.decode('utf-8')[:2097152]
    ids = tok.encode(text, add_special_tokens=False)
    limit = args.chunks * 1024
    if len(ids) < limit:
        raise ValueError(f'Input prefix has {len(ids)} tokens; need at least {limit}')
    source, selected = prefix(tok, text, ids, limit)
    if (len(selected) + 1023)//1024 != args.chunks:
        raise ValueError('Selected prefix does not have the requested number of chunks')
    config = dict(model=MODEL_ID, revision=MODEL_REVISION, prompt='Continue:\n',
                  batch=args.batch, chunk_tokens=1024, gpu_blocks=16384,
                  max_model_len=1024 + len(tok.encode('Continue:\n')) + 1)
    save(root/'config.json', config)
    for name, requested in [('main', len(selected)), ('short-final', len(selected)-17)]:
        value, tokens = prefix(tok, text, ids, requested)
        folder = root/name
        folder.mkdir()
        (folder/'input.txt').write_bytes(value.encode('utf-8'))
        save(folder/'validation.json', dict(target_ids=tokens, source_sha256=digest(value.encode()),
            input_bytes=len(value.encode()), tokens=len(tokens), chunks=(len(tokens)+1023)//1024,
            final_chunk_tokens=(len(tokens)-1)%1024+1,
            requested_tokens=requested, prefix_shortening_tokens=requested-len(tokens),
            shortening_from_full_capacity=limit-len(tokens)))
    print(f'Prepared {len(selected)} tokens in {args.chunks} chunks', flush=True)


def worker_stats(worker, reset=False):
    r = worker.model_runner
    result = dict(histogram=getattr(r, '_ac_stats', {}), admissions=getattr(r, '_ac_admissions', 0),
                  refilled_while_active=getattr(r, '_ac_refills', 0))
    if reset:
        r._ac_stats = {}
        r._ac_admissions = r._ac_refills = 0
    return result


def run_phase(args):
    import torch
    from unittest.mock import patch
    from vllm import LLM
    import vllm_ac.compression as compression
    root = Path(args.output)
    config = json.loads((root/'config.json').read_text())
    folder = root/args.workload
    run = folder/f'run-{args.run}'
    run.mkdir(exist_ok=True)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    llm = LLM(model=config['model'], revision=config['revision'], tokenizer_revision=config['revision'],
        dtype='bfloat16', enforce_eager=False, enable_prefix_caching=False,
        max_model_len=config.get('max_model_len', 1028),
        max_num_seqs=config['batch'], max_num_batched_tokens=8192,
        gpu_memory_utilization=.85, seed=0, num_gpu_blocks_override=config['gpu_blocks'],
        compilation_config={'level': 0, 'cudagraph_mode': 'FULL_DECODE_ONLY'})
    settings = dict(identity=compression._identity(llm), execution=compression._ar_settings(llm))
    if args.phase == 'encode':
        save(run/'execution.json', settings)
    elif settings != json.loads((run/'execution.json').read_text()):
        raise RuntimeError('External encoding and decoding execution profiles differ')
    # Same warmup on every fresh engine. It does not use measured target data.
    warm = run/(args.phase+'-warmup.vab')
    chunks = ['Warmup. Tiếng Việt 🌧 <|im_end|> end.'] * config['batch']
    llm.generate(config['prompt'], reconstruction_target=chunks, output_path=warm, use_tqdm=False)
    assert compression.decompress(llm, warm.read_bytes()) == ''.join(chunks)
    for i, value in enumerate(['', 'a '*1024 + '\r\n🌧 Tiếng Việt <|im_end|> end.']):
        warm = run/f'{args.phase}-compact-warmup-{i}.bin'
        llm.generate(config['prompt'], reconstruction_target=value, compression_mode='compact',
                     output_path=warm, use_tqdm=False)
        assert compression.decompress(llm, warm.read_bytes(), compression_mode='compact',
                                      prompt=config['prompt']) == value
    llm.collective_rpc(worker_stats, args=(True,))
    replay_count = 0
    original_replay = torch.cuda.CUDAGraph.replay
    def replay(graph):
        nonlocal replay_count
        replay_count += 1
        return original_replay(graph)
    recovered_ids = None
    original_decode = compression._decompress_compact
    def observe_decode(*a, **kw):
        nonlocal recovered_ids
        result = original_decode(*a, **kw)
        recovered_ids = result[1]
        return result
    archive_path = run/'compressed.bin'
    # Read source before timing, but all source tokenization is inside generate.
    source = (folder/'input.txt').read_bytes().decode('utf-8') if args.phase == 'encode' else None
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    with patch.object(torch.cuda.CUDAGraph, 'replay', replay), \
         patch.object(compression, '_decompress_compact', observe_decode):
        started = time.perf_counter()
        if args.phase == 'encode':
            llm.generate(config['prompt'], reconstruction_target=source, compression_mode='compact',
                         output_path=archive_path, use_tqdm=False)
        else:
            text = compression.decompress(llm, archive_path.read_bytes(), compression_mode='compact',
                                          prompt=config['prompt'])
            with (run/'restored.txt').open('xb') as stream:
                stream.write(text.encode('utf-8'))
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - started
    peak_allocated = torch.cuda.max_memory_allocated()
    peak_reserved = torch.cuda.max_memory_reserved()
    observed = llm.collective_rpc(worker_stats)[0]
    # Ground truth is first loaded AFTER decoding and outside timed work.
    validation = json.loads((folder/'validation.json').read_text())
    final, payloads = unpack_compact(archive_path.read_bytes())
    payload_bytes = sum(map(len, payloads))
    file_bytes = archive_path.stat().st_size
    if file_bytes != payload_bytes + 2 + 2*len(payloads):
        raise RuntimeError('Incorrect compact overhead accounting')
    result = dict(phase=args.phase, run=args.run, workload=args.workload, seconds=elapsed,
        tokens=validation['tokens'], tokens_per_second=validation['tokens']/elapsed,
        input_bytes=validation['input_bytes'], chunks=len(payloads), batch=config['batch'],
        chunk_token_min=final, chunk_token_max=1024 if len(payloads)>1 else final,
        payload_bytes=payload_bytes, final_token_count_bytes=2, stream_length_bytes=2*len(payloads),
        overhead_bytes=2+2*len(payloads), file_bytes=file_bytes,
        overhead_percent_of_file=100*(file_bytes-payload_bytes)/file_bytes,
        input_to_file_ratio=validation['input_bytes']/file_bytes,
        peak_allocated_bytes=peak_allocated, peak_reserved_bytes=peak_reserved,
        cuda_graph_replays=replay_count, active_batch_histogram=observed['histogram'],
        admitted_chunks=observed['admissions'], refilled_while_active=observed['refilled_while_active'],
        admissions_beyond_capacity=max(0, observed['admissions']-config['batch']),
        archive_sha256=digest(archive_path.read_bytes()),
        timing='Includes source tokenization, coding, framing and output I/O; decode includes archive reading. '
               'Excludes source-file reading, loading, capture, warmup and external comparisons.')
    if args.phase == 'decode':
        tokens_check = mismatch(validation['target_ids'], recovered_ids)
        bytes_check = mismatch((folder/'input.txt').read_bytes(), (run/'restored.txt').read_bytes())
        result.update(token_check=tokens_check, byte_check=bytes_check,
            tokens_equal=tokens_check['equal'], bytes_equal=bytes_check['equal'],
            lossless_passed=tokens_check['equal'] and bytes_check['equal'])
    save(run/(args.phase+'.json'), result)
    print(json.dumps(result), flush=True)
    if args.phase == 'decode' and not result['lossless_passed']:
        raise RuntimeError(f'Lossless validation failed: {result["token_check"]}, {result["byte_check"]}')
    if replay_count == 0 or observed['admissions'] != len(payloads):
        raise RuntimeError('Missing CUDA graph replay or native request admissions')


def report(root, repeats):
    rows = [json.loads((root/'main'/f'run-{i}'/(phase+'.json')).read_text())
            for i in range(1, repeats+1) for phase in ('encode', 'decode')]
    edge = [json.loads((root/'short-final'/'run-1'/(phase+'.json')).read_text())
            for phase in ('encode', 'decode')]
    data = dict(runs=rows, short_final=edge, medians={phase: {
        'seconds': statistics.median(r['seconds'] for r in rows if r['phase']==phase),
        'tokens_per_second': statistics.median(r['tokens_per_second'] for r in rows if r['phase']==phase)}
        for phase in ('encode', 'decode')})
    save(root/'summary.json', data)
    lines = ['# Compact independent-stream compression experiment', '',
        'Fresh encoding and decoding engines for every pair; model loading, graph capture and warmup excluded.', '',
        '| Run | Phase | Seconds | Tokens/s | Payload B | File B | Overhead B | Graph replays |',
        '|---|---|---:|---:|---:|---:|---:|---:|']
    for r in rows:
        lines.append(f"| {r['run']} | {r['phase']} | {r['seconds']:.3f} | {r['tokens_per_second']:.1f} | "
                     f"{r['payload_bytes']} | {r['file_bytes']} | {r['overhead_bytes']} | {r['cuda_graph_replays']} |")
    lines += ['', '## Median performance', '', json.dumps(data['medians'], indent=2), '',
        f"Input: {rows[0]['tokens']:,} tokens, {rows[0]['input_bytes']:,} bytes, {rows[0]['chunks']} chunks; capacity {rows[0]['batch']}.",
        'Overhead: 2 bytes for the final token count plus 2 bytes per stream. No hidden metadata or outer compression.',
        'All decoded tokens and source bytes matched exactly in all runs and the shorter-final-chunk case.',
        'Equal-length initial requests can finish together: admissions beyond capacity confirm queued work; '
        'refilled_while_active may be zero and is reported separately.',
        'Earlier 184,976-token timings are not an equivalent workload comparison.', '']
    (root/'report.md').write_text('\n'.join(lines))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--phase', choices=['experiment', 'prepare', 'measure', 'encode', 'decode', 'report'], default='experiment')
    p.add_argument('--input', default='datasets/enwiki8_full.txt')
    p.add_argument('--output', required=True)
    p.add_argument('--chunks', type=int, default=256)
    p.add_argument('--batch', type=int, default=128)
    p.add_argument('--repeats', type=int, default=3)
    p.add_argument('--run', type=int, default=1)
    p.add_argument('--workload', choices=['main', 'short-final'], default='main')
    a = p.parse_args()
    if min(a.chunks, a.batch, a.repeats, a.run) < 1:
        p.error('Counts must be positive')
    if os.getenv('PYTHONHASHSEED') != '0' or sys.flags.hash_randomization:
        os.execvpe(sys.executable, [sys.executable]+sys.argv, dict(os.environ, PYTHONHASHSEED='0'))
    os.environ.update(CUBLAS_WORKSPACE_CONFIG=':4096:8', VLLM_ENABLE_V1_MULTIPROCESSING='0',
        VLLM_PLUGINS='teacher_forced_scoring', VLLM_CUSTOM_PATCHES='TeacherForcedScoring', VLLM_AC_ENABLE='0')
    if a.phase in ('experiment', 'prepare'):
        prepare(a)
    if a.phase in ('experiment', 'measure'):
        for workload, repeats in [('main', a.repeats), ('short-final', 1)]:
            for run in range(1, repeats+1):
                for phase in ('encode', 'decode'):
                    command = [sys.executable, __file__, '--phase', phase, '--output', a.output,
                               '--workload', workload, '--run', str(run)]
                    log = Path(a.output)/f'{workload}-{run}-{phase}.log'
                    print(f'Starting {workload} run {run} {phase}: {log}', flush=True)
                    with log.open('x') as stream:
                        subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, check=True)
        report(Path(a.output), a.repeats)
    elif a.phase in ('encode', 'decode'):
        run_phase(a)
    elif a.phase == 'report':
        report(Path(a.output), a.repeats)


if __name__ == '__main__':
    main()
