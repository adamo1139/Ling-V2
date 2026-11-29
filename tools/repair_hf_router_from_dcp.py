#!/usr/bin/env python3
"""Recover demonstrably broken HF routers from same-checkpoint FP32 master weights.

Creates a separate HF directory; never overwrites the source. Supports full,
unsharded router entries in DCP only. Use PYTHONPATH pointing at patched Megatron.
"""
import argparse
import io
import json
import shutil
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from torch.distributed.checkpoint import FileSystemReader


def read_full_tensor(root, metadata, key):
    entries = [(idx, loc) for idx, loc in metadata.storage_data.items() if idx.fqn == key]
    spec = metadata.state_dict_metadata[key]
    if len(entries) != 1 or len(spec.chunks) != 1 or any(spec.chunks[0].offsets) or spec.chunks[0].sizes != spec.size:
        raise ValueError(f'Recovery requires one full tensor chunk: {key}')
    _, loc = entries[0]
    with (root / loc.relative_path).open('rb') as stream:
        stream.seek(loc.offset)
        value = torch.load(io.BytesIO(stream.read(loc.length)), map_location='cpu', weights_only=True)
    if value.shape != spec.size or value.dtype != spec.properties.dtype:
        raise ValueError(f'DCP tensor metadata mismatch: {key}')
    return value


def suspicious(value):
    value = value.double()
    return (not bool(torch.isfinite(value).all()) or value.abs().max() > 100
            or value.square().mean().sqrt() < 1e-8)


def repair(source, dcp, output):
    if output.exists():
        raise ValueError(f'Output must not exist: {output}')
    metadata = FileSystemReader(dcp).read_metadata()
    replacements = {}
    audit = []
    for shard in sorted(source.glob('*.safetensors')):
        with safe_open(shard, framework='pt', device='cpu') as handle:
            for key in handle.keys():
                if not key.endswith('.mlp.gate.weight'):
                    continue
                original = handle.get_tensor(key)
                if not suspicious(original):
                    continue
                dcp_key = key.replace('model.layers.', 'decoder.layers.').replace('.mlp.gate.', '.mlp.router.')
                saved = read_full_tensor(dcp, metadata, dcp_key)
                if not torch.equal(original, saved.to(original.dtype)):
                    raise ValueError(f'HF does not match supplied DCP: {key}')
                master = read_full_tensor(dcp, metadata, 'chained_0.optimizer.state.fp32_param.' + dcp_key)
                if master.dtype != torch.float32 or master.shape != original.shape or suspicious(master):
                    raise ValueError(f'Invalid FP32 recovery source: {key}')
                restored = master.to(original.dtype).contiguous()
                replacements.setdefault(shard.name, {})[key] = restored
                audit.append(dict(key=key, source='chained_0.optimizer.state.fp32_param.' + dcp_key,
                    old_abs_max=float(original.double().abs().max()),
                    restored_abs_max=float(restored.double().abs().max())))
    if not audit:
        raise ValueError('No suspicious router tensors to recover')
    output.mkdir(parents=True)
    for entry in source.iterdir():
        if entry.is_file() and entry.suffix != '.safetensors':
            shutil.copy2(entry, output / entry.name)
    for shard in sorted(source.glob('*.safetensors')):
        if shard.name not in replacements:
            shutil.copy2(shard, output / shard.name)
            continue
        with safe_open(shard, framework='pt', device='cpu') as original:
            tensors = {key: replacements[shard.name].get(key) for key in original.keys()}
            for key in tensors:
                if tensors[key] is None:
                    tensors[key] = original.get_tensor(key)
            save_file(tensors, output / shard.name, metadata=original.metadata())
            del tensors
            with safe_open(output / shard.name, framework='pt', device='cpu') as repaired:
                if set(repaired.keys()) != set(original.keys()):
                    raise ValueError('Tensor keys changed during recovery')
                for key in original.keys():
                    expected = replacements[shard.name].get(key)
                    if expected is None:
                        expected = original.get_tensor(key)
                    if not torch.equal(repaired.get_tensor(key), expected):
                        raise ValueError(f'Recovery verification failed: {key}')
        print(f'Verified {shard.name}: only intended router tensors changed', flush=True)
    report = dict(source=str(source), dcp=str(dcp), recovered= audit,
                  note='BF16 routers restored from FP32 master parameters in the same checkpoint; quality evaluation still required.')
    (output / 'router_recovery.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--dcp', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    torch.set_num_threads(2)
    repair(a.source, a.dcp, a.output)
