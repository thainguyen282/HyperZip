"""Native autoregressive compression and fresh-process decoding benchmark."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from vllm_ac.config import MODEL_ID, MODEL_REVISION


def save(path, data):
    path = Path(path)
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')
    temp.replace(path)


def prepare(args):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
    with Path(args.input).open(encoding='utf-8', newline='') as stream:
        text = stream.read(min(args.characters, 4096) if args.smoke_tokens else args.characters)
    pending, chunks = [text], []
    while pending and len(chunks) < args.max_chunks:
        part = pending.pop()
        ids = list(tok.encode(part, add_special_tokens=False, verbose=False))
        if len(ids) > args.chunk_tokens:
            if len(part) < 2:
                raise ValueError('One character exceeds the token cap')
            mid = len(part)//2
            pending.extend([part[mid:], part[:mid]])
        elif ids:
            if tok.decode(ids, clean_up_tokenization_spaces=False) != part:
                raise ValueError('Tokenizer does not preserve the source')
            chunks.append(dict(text=part, target_ids=ids))
    if args.smoke_tokens:
        ids = list(tok.encode(text, add_special_tokens=False, verbose=False))[:args.smoke_tokens]
        text = tok.decode(ids, clean_up_tokenization_spaces=False)
        if len(ids) != args.smoke_tokens or list(tok.encode(text, add_special_tokens=False)) != ids:
            raise ValueError('Smoke prefix must round-trip to exactly the requested token count')
        chunks = [dict(text=text, target_ids=ids)]
    raw = ''.join(c['text'] for c in chunks).encode('utf-8')
    tokens = sum(len(c['target_ids']) for c in chunks)
    if not chunks:
        raise ValueError('Use a nonempty input')
    prompt = list(tok.encode(args.prompt, add_special_tokens=True))
    warm = []
    for chunk in chunks[:args.batch]:
        text = chunk['text'][:64]
        ids = tok.encode(text, add_special_tokens=False)
        while len(ids) > 32:
            text = text[:len(text)//2]
            ids = tok.encode(text, add_special_tokens=False)
        warm.append(dict(text=text, target_ids=list(ids)))
    root = Path(args.output)
    root.mkdir(parents=True, exist_ok=True)
    (root/'input.txt').write_bytes(raw)
    data = dict(model=MODEL_ID, revision=MODEL_REVISION, prompt=args.prompt, prompt_ids=prompt,
        chunks=chunks, warmup=warm, batch=args.batch, chunk_token_limit=args.smoke_tokens or args.chunk_tokens,
        target_tokens=tokens, input_bytes=len(raw), input_sha256=hashlib.sha256(raw).hexdigest())
    save(root/'workload.json', data)
    print(f'Prepared {tokens:,} tokens, {len(chunks)} chunks, {len(raw):,} bytes; batch {args.batch}', flush=True)


def codec_run(args):
    """Actual coding benchmark; encode and decode are separate engine processes."""
    import torch
    from vllm import LLM
    from vllm_ac.compression import decompress
    from vllm.config import CompilationConfig, CUDAGraphMode
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    from vllm_ac.bundle import unpack_bundle
    from vllm_ac.codec import unpack
    root = Path(args.output)
    work = json.loads((root/'workload.json').read_text())
    llm = LLM(model=MODEL_ID, revision=MODEL_REVISION, tokenizer_revision=MODEL_REVISION,
        dtype='bfloat16', enforce_eager=False, enable_prefix_caching=False,
        max_model_len=work['chunk_token_limit']+len(work['prompt_ids'])+1,
        max_num_seqs=work['batch'], max_num_batched_tokens=8192,
        gpu_memory_utilization=.85, seed=0, num_gpu_blocks_override=16384,
        compilation_config=CompilationConfig(level=0, cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY))
    warm = root / (args.backend + '-warmup.vab')
    warm_chunks = [c['text'] for c in work['warmup']] + ['', 'Tiếng Việt <|im_end|> end 🌧️']
    llm.generate(work['prompt'], reconstruction_target=warm_chunks,
        output_path=warm, use_tqdm=False)
    assert decompress(llm, warm.read_bytes()) == ''.join(warm_chunks)
    def stats(worker, reset=False):
        runner = worker.model_runner
        result = dict(histogram=getattr(runner, '_ac_stats', {}), admissions=getattr(runner, '_ac_admissions', 0),
                      refilled_while_active=getattr(runner, '_ac_refills', 0))
        if reset:
            runner._ac_stats = {}
            runner._ac_admissions = runner._ac_refills = 0
        return result
    llm.collective_rpc(stats, args=(True,))
    replay_count = 0
    original_replay = torch.cuda.CUDAGraph.replay
    def replay(graph):
        nonlocal replay_count
        replay_count += 1
        return original_replay(graph)
    torch.cuda.CUDAGraph.replay = replay
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    started = time.perf_counter()
    path = root/'compressed.vab'
    try:
        if args.backend == 'encode':
            llm.generate(work['prompt'], reconstruction_target=[c['text'] for c in work['chunks']],
                output_path=path, use_tqdm=False)
        else:
            text = decompress(llm, path.read_bytes())
            with (root/'restored.txt').open('xb') as stream:
                stream.write(text.encode('utf-8'))
        torch.cuda.synchronize()
        elapsed = time.perf_counter()-started
    finally:
        torch.cuda.CUDAGraph.replay = original_replay
    observed = llm.collective_rpc(stats)[0]
    if args.backend == 'decode' and hashlib.sha256(text.encode()).hexdigest() != work['input_sha256']:
        raise RuntimeError('Decoded source checksum mismatch')
    payload_bytes = sum(len(unpack(record)[1]) for record in unpack_bundle(path.read_bytes()))
    result = dict(backend=args.backend, seconds=elapsed, tokens=work['target_tokens'],
        tokens_per_second=work['target_tokens']/elapsed, chunks=len(work['chunks']), batch=work['batch'],
        input_bytes=work['input_bytes'], payload_bytes=payload_bytes, file_bytes=path.stat().st_size,
        peak_allocated_bytes=torch.cuda.max_memory_allocated(), peak_reserved_bytes=torch.cuda.max_memory_reserved(),
        cuda_graph_replays=replay_count, active_batch_histogram=observed['histogram'],
        admitted_chunks=observed['admissions'], refilled_while_active=observed['refilled_while_active'],
        exact_recovery=True if args.backend == 'decode' else None,
        timing='Native generate, arithmetic coding, archive and file I/O; excludes initialization and warmup')
    save(root/(args.backend+'.json'), result)
    print(json.dumps(result), flush=True)


def comparison_report(root):
    """Report actual coding results from the native and HF backends."""
    root = Path(root)
    rows = {name: {phase: json.loads((folder/(phase+'.json')).read_text())
                   for phase in ('encode', 'decode')}
            for name, folder in [('vLLM', root), ('HF', root/'hf')]}
    if (root/'restored.txt').read_bytes() != (root/'hf'/'restored.txt').read_bytes():
        raise RuntimeError('Backend reconstructions differ')
    lines = ['# Actual arithmetic compression comparison', '',
             'Same workload and batch capacity. vLLM uses native continuous CUDA graphs; '
             'HF uses cached SDPA in ordered waves. Loading and warmup excluded.', '',
             '| Operation | vLLM seconds | HF seconds | vLLM speedup |', '|---|---:|---:|---:|']
    for phase in ('encode', 'decode'):
        native, hf = rows['vLLM'][phase], rows['HF'][phase]
        for key in ('tokens', 'chunks', 'batch', 'input_bytes'):
            if native[key] != hf[key]:
                raise RuntimeError(f'Workload mismatch: {key}')
        lines.append(f"| {phase} | {native['seconds']:.3f} | {hf['seconds']:.3f} | {hf['seconds']/native['seconds']:.2f}x |")
    lines += ['', 'Both fresh-process decoders verified exact source recovery.', '']
    (root/'comparison.md').write_text('\n'.join(lines))
    print('\n'.join(lines), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--backend', choices=['compare', 'codec', 'encode', 'decode'], default='compare')
    p.add_argument('--output', required=True)
    p.add_argument('--input', default='datasets/enwiki8_full.txt')
    p.add_argument('--characters', type=int, default=1048576)
    p.add_argument('--max-chunks', type=int, default=256)
    p.add_argument('--chunk-tokens', type=int, default=1024)
    p.add_argument('--batch', type=int, default=128)
    p.add_argument('--smoke-tokens', type=int, default=0)
    a = p.parse_args()
    a.prompt = 'Continue:\n'
    if min(a.characters, a.max_chunks, a.chunk_tokens, a.batch) < 1:
        p.error('Workload limits must be positive')
    if a.smoke_tokens < 0 or (a.smoke_tokens and a.batch != 1):
        p.error('Smoke mode requires positive token count and --batch 1')
    if os.getenv('PYTHONHASHSEED') != '0' or sys.flags.hash_randomization:
        os.execvpe(sys.executable, [sys.executable] + sys.argv, dict(os.environ, PYTHONHASHSEED='0'))
    os.environ.update(CUBLAS_WORKSPACE_CONFIG=':4096:8', VLLM_ENABLE_V1_MULTIPROCESSING='0',
        VLLM_PLUGINS='teacher_forced_scoring', VLLM_CUSTOM_PATCHES='TeacherForcedScoring', VLLM_AC_ENABLE='0')
    if a.backend in ('compare', 'codec'):
        prepare(a)
        for backend in ('encode', 'decode'):
            subprocess.run([sys.executable, __file__, '--backend', backend, '--output', a.output], check=True)
        if a.backend == 'compare':
            root = Path(a.output)
            subprocess.run([sys.executable, str(Path(__file__).with_name('benchmark_hf_chunks.py')),
                '--workload', str(root/'workload.json'), '--output', str(root/'hf')], check=True)
            comparison_report(root)
    else:
        codec_run(a)


if __name__ == '__main__':
    main()
