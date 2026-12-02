"""Supplement an existing GPU report with separately measured bundle packaging.

No inference timings are changed. Verify every unpacked archive is byte-identical
to the archive used in the GPU reconstruction test.
"""
import argparse
import json
import statistics
import time
from pathlib import Path

from vllm_ac.bundle import pack_bundle, unpack_bundle


def run(directory):
    root = Path(directory)
    measurements = {}
    for backend in ('vllm', 'hf'):
        data = json.loads((root/f'{backend}.json').read_text())
        count = len(data['metadata']['chunk_ids'])
        for mode, measurement in data['measurements'].items():
            archives = [(root/f'{backend}-{mode}-{i}.vac').read_bytes() for i in range(count)]
            samples = []
            for _ in range(10):
                started = time.perf_counter()
                bundle = pack_bundle(archives)
                samples.append(time.perf_counter()-started)
            assert unpack_bundle(bundle) == archives
            (root/f'{backend}-{mode}.vacb').write_bytes(bundle)
            measurements[f'{backend}/{mode}'] = dict(
                bundle_bytes=len(bundle), source_bytes=data['metadata']['input_bytes'],
                ratio=len(bundle)/data['metadata']['input_bytes'],
                median_pack_seconds=statistics.median(samples),
                samples_seconds=samples, archives_byte_identical=True,
                model_roundtrip=measurement['roundtrip'])
    (root/'bundles.json').write_text(json.dumps(measurements, indent=2)+'\n')
    lines = ['# Compact bundle supplement', '',
             'Packaging is timed separately on the reporting host; the GPU inference timings are unchanged. '
             'Deflate shares repeated metadata across arithmetic chunks. Unpacking was checked byte-for-byte '
             'against every archive used in the GPU reconstruction test.', '',
             '| Method | Bundle bytes | Bundle/source | Packaging ms | Model round trip |',
             '|---|---:|---:|---:|---|']
    for name, row in measurements.items():
        lines.append(f"| {name} | {row['bundle_bytes']} | {row['ratio']:.3f} | "
                     f"{row['median_pack_seconds']*1000:.3f} | {row['model_roundtrip']} |")
    (root/'bundle-report.md').write_text('\n'.join(lines)+'\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('directory')
    run(parser.parse_args().directory)
