#!/usr/bin/env python3
"""Summarize matched camera-to-command and all control-loop timings.

Usage: python3 tools/analysis/analyze_final18_latency.py ~/ur3_cbf_logs/final18_latency_matched_*.csv
       python3 tools/analysis/analyze_final18_latency.py ~/ur3_cbf_logs/final18_controller_cycles_*.csv
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('csv', type=Path, nargs='+')
    parser.add_argument('--carrying-only', action='store_true',
                        help='Use only rows with actual 18 active spheres (carrying=1)')
    args = parser.parse_args()
    for filepath in args.csv:
        df = pd.read_csv(filepath)
        if args.carrying_only:
            df = df.loc[(pd.to_numeric(df.carrying_object, errors='coerce') == 1)
                        & (pd.to_numeric(df.controller_active_spheres, errors='coerce') == 18)]
        print('\n', filepath, '\nRows:', len(df))
        if not len(df):
            print('No matching rows. Check gripper carrying state and 18-sphere YAML.')
            continue
        for col in df.columns:
            if not col.endswith('_ms'):
                continue
            vals = pd.to_numeric(df[col], errors='coerce').to_numpy(dtype=float)
            vals = vals[np.isfinite(vals)]
            if not len(vals):
                continue
            print(f'{col:38s} n={len(vals):5d}  mean={np.mean(vals):9.3f}  '
                  f'std={np.std(vals):9.3f}  p95={np.percentile(vals,95):9.3f}  '
                  f'max={np.max(vals):9.3f} ms')
        if 'controller_active_spheres' in df.columns:
            print('Active collision-sphere counts:',
                  df.controller_active_spheres.value_counts().to_dict())


if __name__ == '__main__':
    main()
