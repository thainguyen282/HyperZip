"""Batched cached HF arithmetic coding on the native-vLLM benchmark workload.

HF uses ordered waves and drops finished DynamicCache rows. This measures real
coding, not known-token scores or an oracle decoder. No full-vocabulary CPU copy.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from vllm_ac.bundle import pack_bundle, unpack_bundle
from vllm_ac.cdf import encoding_intervals, integer_cdf, select_intervals
from vllm_ac.codec import Encoder, Decoder, pack, unpack, text_metadata, recover_text
from vllm_ac.config import MODEL_ID, MODEL_REVISION


def run_chunks(codec, records, batch, targets=None):
    """Shared causal schedule for encoding and decoding; archive lengths stop rows."""
    import torch
    if batch < 1:
        raise ValueError('Batch must be positive')
    indices = [i for i, (meta, _) in enumerate(records) if meta['token_count']]
    completed, histogram = {}, {}
    with torch.inference_mode():
        for left in range(0, len(indices), batch):
            active = indices[left:left + batch]
            coders = {i: Decoder(records[i][1]) if targets is None else Encoder() for i in active}
            outputs = {i: [] for i in active}
            current = torch.tensor([records[i][0]['prompt_token_ids'] for i in active],
                                   dtype=torch.long, device=codec.model.device)
            cache, position = None, 0
            while active:
                size = len(active)
                histogram[size] = histogram.get(size, 0) + 1
                output = codec.model(input_ids=current, past_key_values=cache,
                                     use_cache=True, logits_to_keep=1)
                cache = output.past_key_values
                logits = output.logits[:, -1]
                if targets is None:
                    packed = select_intervals(integer_cdf(logits),
                                              values=[coders[i].value() for i in active])
                else:
                    tokens = torch.tensor([targets[i][position] for i in active],
                                          device=logits.device, dtype=torch.long)
                    packed = encoding_intervals(logits, tokens)
                tokens = packed[:, 0].long()
                for i, (token, low, high) in zip(active, packed.cpu().tolist()):
                    if targets is None:
                        coders[i].advance(low, high)
                    else:
                        coders[i].write(low, high)
                    outputs[i].append(token)
                    if position + 1 == records[i][0]['token_count']:
                        completed[i] = (outputs[i], None if targets is None else coders[i].finish())
                        del coders[i], outputs[i]
                survivors = [row for row, i in enumerate(active)
                             if position + 1 < records[i][0]['token_count']]
                if not survivors:
                    del output, cache, logits, packed, tokens
                    break
                if len(survivors) != len(active):
                    selected = torch.tensor(survivors, device=logits.device, dtype=torch.long)
                    cache.batch_select_indices(selected)
                    tokens = tokens.index_select(0, selected)
                    active = [active[row] for row in survivors]
                current = tokens[:, None]
                position += 1
                del output, logits, packed
    return completed, histogram


def encode_chunks(codec, prompt, chunks, batch, output_path):
    path = Path(output_path)
    if path.exists():
        raise FileExistsError(path)
    prompt_ids = list(codec.tokenizer.encode(prompt, add_special_tokens=True))
    if not prompt_ids:
        raise ValueError('Nonempty prompt required')
    records, targets = [], []
    for index, text in enumerate(chunks):
        ids = list(codec.tokenizer.encode(text, add_special_tokens=False))
        meta = text_metadata(text, ids, prompt_ids, mode='hf-batched-cached',
            decode_schedule='hf-cached-waves-v1', batch=batch, chunk_index=index,
            chunk_count=len(chunks), **codec.identity)
        recover_text(codec.tokenizer, ids, meta)
        records.append((meta, b''))
        targets.append(ids)
    result, histogram = run_chunks(codec, records, batch, targets)
    for i, (ids, _) in result.items():
        if ids != targets[i]:
            raise RuntimeError('HF encoding token alignment mismatch')
    archives = [pack(result[i][1] if i in result else Encoder().finish(), meta)
                for i, (meta, _) in enumerate(records)]
    with path.open('xb') as stream:
        stream.write(pack_bundle(archives))
    return histogram


def decode_chunks(codec, archive):
    records = [unpack(record) for record in unpack_bundle(archive)]
    if not records:
        raise ValueError('Empty benchmark bundle')
    batch = records[0][0]['batch']
    for i, (meta, _) in enumerate(records):
        for key, value in dict(codec.identity, batch=batch, chunk_index=i,
            chunk_count=len(records), mode='hf-batched-cached',
            decode_schedule='hf-cached-waves-v1').items():
            if meta.get(key) != value:
                raise ValueError(f'Archive/model mismatch: {key}')
    result, histogram = run_chunks(codec, records, batch)
    text = ''.join(recover_text(codec.tokenizer, result[i][0] if i in result else [], meta)
                   for i, (meta, _) in enumerate(records))
    return text, histogram


def run(args):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from vllm_ac.hf_compression import HFCompressor
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    root = Path(args.output)
    root.mkdir(parents=True, exist_ok=True)
    work = json.loads(Path(args.workload).read_text())
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, revision=MODEL_REVISION,
        torch_dtype=torch.bfloat16, attn_implementation='sdpa').to('cuda').eval()
    codec = HFCompressor(model, tokenizer, MODEL_ID, MODEL_REVISION)
    if list(tokenizer.encode(work['prompt'], add_special_tokens=True)) != work['prompt_ids']:
        raise ValueError('Prompt tokens differ from vLLM workload')
    for chunk in work['chunks']:
        if list(tokenizer.encode(chunk['text'], add_special_tokens=False)) != chunk['target_ids']:
            raise ValueError('Target tokens differ from vLLM workload')
    warm_chunks = [c['text'] for c in work['warmup']] + ['', 'Tiếng Việt <|im_end|> end 🌧️']
    warm = root / (args.phase + '-warmup.vab')
    encode_chunks(codec, work['prompt'], warm_chunks, work['batch'], warm)
    if decode_chunks(codec, warm.read_bytes())[0] != ''.join(warm_chunks):
        raise RuntimeError('HF warmup round trip failed')
    print('HF initialized; warmup round trip passed', flush=True)
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    started = time.perf_counter()
    path = root / 'compressed.vab'
    if args.phase == 'encode':
        histogram = encode_chunks(codec, work['prompt'], [c['text'] for c in work['chunks']], work['batch'], path)
    else:
        text, histogram = decode_chunks(codec, path.read_bytes())
        with (root/'restored.txt').open('xb') as stream:
            stream.write(text.encode('utf-8'))
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    if args.phase == 'decode' and hashlib.sha256(text.encode('utf-8')).hexdigest() != work['input_sha256']:
        raise RuntimeError('HF whole-source checksum mismatch')
    if sum(size*steps for size,steps in histogram.items()) != work['target_tokens']:
        raise RuntimeError('HF token accounting mismatch')
    result = dict(backend='hf', operation=args.phase, seconds=elapsed,
        tokens=work['target_tokens'], tokens_per_second=work['target_tokens']/elapsed,
        chunks=len(work['chunks']), batch=work['batch'], input_bytes=work['input_bytes'],
        input_sha256=work['input_sha256'], model=MODEL_ID, revision=MODEL_REVISION,
        dtype='bfloat16', attention='sdpa', scheduling='ordered waves; finished cache rows removed',
        file_bytes=path.stat().st_size,
        payload_bytes=sum(len(unpack(record)[1]) for record in unpack_bundle(path.read_bytes())),
        peak_allocated_bytes=torch.cuda.max_memory_allocated(),
        peak_reserved_bytes=torch.cuda.max_memory_reserved(), active_batch_histogram=histogram,
        exact_recovery=True if args.phase=='decode' else None,
        torch=torch.__version__, transformers=__import__('transformers').__version__,
        timing='Tokenization, cached forward, softmax/CDF, CPU arithmetic coding, framing and file I/O; excludes loading and warmup')
    (root/(args.phase+'.json')).write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--phase', choices=['compare','encode','decode'], default='compare')
    parser.add_argument('--workload', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    if os.getenv('PYTHONHASHSEED') != '0' or sys.flags.hash_randomization:
        os.execvpe(sys.executable, [sys.executable] + sys.argv, dict(os.environ, PYTHONHASHSEED='0'))
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    if args.phase == 'compare':
        for phase in ('encode','decode'):
            subprocess.run([sys.executable, __file__, '--phase', phase,
                '--workload', args.workload, '--output', args.output], check=True)
    else:
        run(args)
