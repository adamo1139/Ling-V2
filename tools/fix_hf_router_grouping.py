#!/usr/bin/env python3
"""Create a separate HF copy with group selection matching Ling Megatron."""
import argparse
import shutil
from pathlib import Path

OLD = '        group_scores = scores.view(num_tokens, self.n_group, -1).topk(2, dim=-1)[0].sum(dim=-1)'
NEW = '''        # Match Ling Megatron: use top_k / topk_group scores per group.
        group_scores = (
            scores.view(num_tokens, self.n_group, -1)
            .topk(self.top_k // self.topk_group, dim=-1)[0].sum(dim=-1)
        )'''


def fix(source, output):
    model = source / 'modeling_bailing_moe_v2.py'
    text = model.read_text()
    if text.count(OLD) != 1:
        raise ValueError('Expected exactly one original group-scoring expression')
    updated = text.replace(OLD, NEW)
    compile(updated, str(model), 'exec')
    if output.exists():
        raise ValueError('Output must be new')
    shutil.copytree(source, output, ignore=shutil.ignore_patterns('.cache', '__pycache__'))
    (output / model.name).write_text(updated)
    print(f'Created {output}; weights unchanged, group selection corrected', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    fix(a.source, a.output)
