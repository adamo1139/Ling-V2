#!/usr/bin/env python3
"""Read-only router integrity screen; reports suspicious scales, not model quality."""
import argparse
import json
from pathlib import Path

import torch
from safetensors import safe_open


def inspect(directory):
    rows = []
    for path in sorted(Path(directory).glob('*.safetensors')):
        with safe_open(path, framework='pt', device='cpu') as handle:
            for key in handle.keys():
                if not key.endswith(('.mlp.gate.weight', '.mlp.gate.expert_bias')):
                    continue
                value = handle.get_tensor(key).double()
                finite = bool(torch.isfinite(value).all())
                maximum = float(value.abs().max()) if finite else None
                rms = float(value.square().mean().sqrt()) if finite else None
                reason = []
                if not finite:
                    reason.append('nonfinite')
                if key.endswith('.weight') and finite:
                    # Deliberately broad screening thresholds, not training constraints.
                    if maximum > 100:
                        reason.append('extreme_router_scale')
                    if rms < 1e-8:
                        reason.append('near_zero_router')
                rows.append(dict(key=key, file=path.name, shape=list(value.shape),
                                 abs_max=maximum, rms=rms,
                                 zero_fraction=float((value == 0).double().mean()),
                                 flags=reason))
    if not any(row['key'].endswith('.weight') for row in rows):
        raise ValueError(f'No HF MoE router weights found in {directory}')
    return dict(directory=str(directory), tensors=rows,
                suspicious_tensors=sum(bool(row['flags']) for row in rows))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    report = inspect(args.directory)
    text = json.dumps(report, indent=2, allow_nan=False) + '\n'
    if args.output:
        args.output.write_text(text)
    else:
        print(text, end='')
    raise SystemExit(1 if report['suspicious_tensors'] else 0)
