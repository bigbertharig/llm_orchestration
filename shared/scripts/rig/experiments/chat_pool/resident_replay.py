"""Rank matched resident-chat trials offline. This never grants a lease."""
import json
from math import isfinite
from statistics import median
from pathlib import Path
import sys


def compare(rows):
    phases = ('attach_ms', 'prefill_ms', 'decode_ms', 'detach_ms')
    grouped = {}
    previous = None
    reference = None
    parity = True
    depth = None
    for row in rows:
        device = row['device']
        if not isinstance(device, str) or not device:
            raise ValueError('missing device binding')
        if previous is not None and row['parent_used'] != previous + 1:
            raise ValueError('parent did not advance once per detach')
        previous = row['parent_used']
        if depth is not None and row['prompt_tokens'] != depth:
            raise ValueError('mixed prompt depths')
        depth = row['prompt_tokens']
        if len(row['ids']) != 16 or not all(type(x) is int and x >= 0 for x in row['ids']):
            raise ValueError('incomplete token trace')
        if reference is None:
            reference = row['ids']
        parity &= row['ids'] == reference
        if any(type(row[k]) not in (float, int) or not isfinite(row[k]) or row[k] <= 0
               for k in (*phases, 'parent_step_ms')):
            raise ValueError('invalid timing')
        grouped.setdefault(device, []).append(row)
    widths = {len(v) for v in grouped.values()}
    if len(grouped) < 2 or len(widths) != 1 or min(widths) < 3:
        raise ValueError('need at least three matched trials per placement')
    summary = {}
    for device, samples in grouped.items():
        windows = [sum(r[k] for k in phases) for r in samples]
        summary[device] = dict(median_ms=round(median(windows), 3),
                               median_decode_ms=median(r['decode_ms'] for r in samples),
                               slowest_parent_step_ms=max(r['parent_step_ms'] for r in samples),
                               best_ms=round(min(windows), 3), worst_ms=round(max(windows), 3))
    top, second = sorted(summary, key=lambda k: summary[k]['median_ms'])[:2]
    separated = summary[top]['worst_ms'] < summary[second]['best_ms']
    return dict(authorized=False, parity=parity, measurements=summary,
                preference=top if parity and separated else None,
                reason='token_mismatch' if not parity else 'matched' if separated else 'overlap')


if __name__ == '__main__':
    for path in map(Path, sys.argv[1:]):
        records = [json.loads(line) for line in path.read_text().splitlines()]
        if not records[0].get('load_and_parent_ms'):
            raise ValueError('expected one model load')
        print(json.dumps(dict(case=path.stem, **compare(records[1:]))))
