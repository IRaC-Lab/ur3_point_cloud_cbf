#!/usr/bin/env python3
import argparse
import csv
import math
from pathlib import Path

import numpy as np


def read_rows(path):
    with open(path, newline='') as f:
        return list(csv.DictReader(f))


def numeric_values(rows, key):
    vals = []
    for row in rows:
        try:
            v = float(row.get(key, ''))
        except (TypeError, ValueError):
            continue
        if math.isfinite(v) and v >= 0.0:
            vals.append(v)
    return np.asarray(vals, dtype=float)


def summarize(a):
    return {
        'n': int(a.size),
        'mean': float(np.mean(a)),
        'median': float(np.median(a)),
        'std': float(np.std(a)),
        'p95': float(np.percentile(a, 95)),
        'p99': float(np.percentile(a, 99)),
        'max': float(np.max(a)),
    }


def main():
    ap = argparse.ArgumentParser(description='Summarize robot response latency CSV')
    ap.add_argument('csv_file')
    args = ap.parse_args()

    rows = read_rows(args.csv_file)
    if not rows:
        raise SystemExit('CSV contains no rows.')

    print(f'File: {Path(args.csv_file)}')
    print(f'Total trials: {len(rows)}')

    status_counts = {}
    for row in rows:
        status = row.get('status', '') or '(empty)'
        status_counts[status] = status_counts.get(status, 0) + 1
    print('\nStatus counts:')
    for status, count in sorted(status_counts.items()):
        print(f'  {status:24s} {count:5d}')

    metrics = [
        ('Command -> motion (feedback)', 'command_to_motion_feedback_ms'),
        ('Stop command -> stop (feedback)', 'command_to_stop_feedback_ms'),
        ('Command -> motion (JointState stamp)', 'command_to_motion_jointstamp_ms'),
        ('Stop command -> stop (JointState stamp)', 'command_to_stop_jointstamp_ms'),
    ]

    print('\nLatency summary (ms)')
    print('-' * 105)
    print(f"{'Metric':43s} {'N':>5s} {'mean':>9s} {'median':>9s} {'std':>9s} {'P95':>9s} {'P99':>9s} {'max':>9s}")
    print('-' * 105)
    for label, key in metrics:
        a = numeric_values(rows, key)
        if a.size == 0:
            continue
        s = summarize(a)
        print(
            f"{label:43s} {s['n']:5d} {s['mean']:9.3f} {s['median']:9.3f} "
            f"{s['std']:9.3f} {s['p95']:9.3f} {s['p99']:9.3f} {s['max']:9.3f}"
        )

    drift = []
    for row in rows:
        try:
            v = float(row.get('position_drift_from_start_rad', ''))
        except (TypeError, ValueError):
            continue
        if math.isfinite(v):
            drift.append(v)
    if drift:
        a = np.abs(np.asarray(drift, dtype=float))
        print(f'\nMax absolute target-joint drift: {np.max(a):.6f} rad')


if __name__ == '__main__':
    main()
