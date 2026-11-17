#!/usr/bin/env python3
"""Plot TCP 3-D / top-view path and human clearance from existing run CSV.

Usage:
  python3 tools/analysis/plot_final_trajectory.py ~/ur3_cbf_logs/pick_place_cbf_YYYYMMDD_HHMMSS.csv
  python3 tools/analysis/plot_final_trajectory.py path.csv --cycle 2 --direction A_to_B

Output PNG files go beside the CSV unless --output-dir is given.
No need to modify any live controller to obtain these plots.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('csv', type=Path)
    parser.add_argument('--cycle', type=int, help='Value in cycle_count column')
    parser.add_argument('--direction', help='Exact value in direction column')
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--margin', type=float, default=0.04,
                        help='Horizontal safety margin reference [m]')
    args = parser.parse_args()
    df = pd.read_csv(args.csv)
    required = ['time_s', 'tcp_x_m', 'tcp_y_m', 'tcp_z_m',
                'minimum_distance_m', 'h_obs_m', 'avoidance',
                'cycle_count', 'direction']
    missing = [c for c in required if c not in df]
    if missing:
        parser.error('Missing required columns: ' + ', '.join(missing))

    if args.cycle is not None:
        df = df.loc[df.cycle_count == args.cycle].copy()
    if args.direction:
        df = df.loc[df.direction.astype(str) == args.direction].copy()
    if df.empty:
        parser.error('No CSV rows remain after filtering: check --cycle and --direction')

    xyz = df[['tcp_x_m', 'tcp_y_m', 'tcp_z_m']].apply(pd.to_numeric, errors='coerce')
    t = pd.to_numeric(df.time_s, errors='coerce').to_numpy(dtype=float)
    a = pd.to_numeric(df.avoidance, errors='coerce').fillna(0).to_numpy() > 0
    valid = np.isfinite(xyz.to_numpy()).all(axis=1) & np.isfinite(t)
    x, y, z = (xyz[c].to_numpy(dtype=float) for c in xyz.columns)
    if not np.any(valid):
        parser.error('No finite TCP coordinates were found')
    out_dir = args.output_dir or args.csv.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    prefix = args.csv.stem
    if args.cycle is not None:
        prefix += f'_cycle{args.cycle}'
    if args.direction is not None:
        prefix += '_'+str(args.direction).replace('/', '-')

    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, projection='3d')
    ax.plot(x[valid], y[valid], z[valid], linewidth=1.5, label='TCP trajectory')
    sel = valid & a
    if np.any(sel):
        ax.scatter(x[sel], y[sel], z[sel], s=8, label='Avoidance active')
    ax.scatter([x[valid][0]], [y[valid][0]], [z[valid][0]], marker='o', s=70, label='Start')
    ax.scatter([x[valid][-1]], [y[valid][-1]], [z[valid][-1]], marker='x', s=70, label='End')
    ax.set(xlabel='X [m]', ylabel='Y [m]', zlabel='Z [m]', title='TCP trajectory (3D)')
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir/(prefix+'_3D.png'), dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot(x[valid], y[valid], linewidth=1.5, label='TCP trajectory')
    if np.any(sel):
        ax.scatter(x[sel], y[sel], s=10, label='Avoidance active')
    ax.scatter(x[valid][0], y[valid][0], marker='o', s=70, label='Start')
    ax.scatter(x[valid][-1], y[valid][-1], marker='x', s=70, label='End')
    ax.set(xlabel='X [m]', ylabel='Y [m]', title='TCP trajectory (top view)')
    ax.set_aspect('equal', adjustable='box')
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir/(prefix+'_top_view.png'), dpi=200)
    plt.close(fig)

    distance = pd.to_numeric(df.minimum_distance_m, errors='coerce').to_numpy(dtype=float)
    h = pd.to_numeric(df.h_obs_m, errors='coerce').to_numpy(dtype=float)
    t_rel = t-t[valid][0]
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    dvalid = np.isfinite(distance) & valid
    hvalid = np.isfinite(h) & valid
    ax1.plot(t_rel[dvalid], distance[dvalid], linewidth=1.2, label='Modeled minimum clearance')
    ax1.axhline(args.margin, linestyle='--', label=f'Margin reference ({args.margin:g} m)')
    ax1.set_ylabel('Clearance [m]')
    ax1.legend()
    ax1.grid(alpha=0.3)
    ax2.plot(t_rel[hvalid], h[hvalid], linewidth=1.2, label='Human safety function h_obs')
    ax2.axhline(0, linestyle='--', label='h = 0')
    ax2.set(xlabel='Time from first sample [s]', ylabel='h_obs [m]')
    ax2.legend()
    ax2.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir/(prefix+'_clearance_h.png'), dpi=200)
    plt.close(fig)
    print('Saved plots to', out_dir)
    print('Rows:', len(df), '| avoidance rows:', int(np.sum(a & valid)))
    print('Note: modeled minimum_distance_m = h_obs_m + configured safety margin;')
    print('      this is NOT independent optical ground truth distance.')


if __name__ == '__main__':
    main()
