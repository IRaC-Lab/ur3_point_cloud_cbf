#!/usr/bin/env python3
import argparse
import csv
import math
from pathlib import Path
import numpy as np

DEFAULT_COLUMNS = [
    'camera1_frame_age_ms', 'camera2_frame_age_ms', 'camera_pair_skew_ms',
    'pointcloud_queue_ms', 'camera1_processing_ms', 'camera2_processing_ms',
    'merge_voxel_publish_ms', 'pointcloud_to_distance_receive_ms',
    'cloud_conversion_tf_ms', 'sphere_fk_ms', 'minimum_distance_ms',
    'distance_postprocess_publish_ms', 'distance_to_controller_ms',
    'controller_wait_ms', 'controller_sphere_kinematics_ms',
    'avoidance_nominal_ms', 'cbf_constraint_build_ms', 'qp_call_ms',
    'post_qp_to_command_ms', 'command_to_robot_response_ms',
    'camera_to_command_ms', 'camera_to_robot_response_ms',
]

def main():
    ap = argparse.ArgumentParser(description='Summarize latency_breakdown CSV')
    ap.add_argument('csv_file')
    ap.add_argument('--include-timeout', action='store_true')
    args = ap.parse_args()

    rows = []
    with open(args.csv_file, newline='') as f:
        for row in csv.DictReader(f):
            if not args.include_timeout and row.get('status') != 'detected':
                continue
            rows.append(row)
    if not rows:
        raise SystemExit('No matching rows found.')

    stats = []
    for col in DEFAULT_COLUMNS:
        values = []
        for r in rows:
            try:
                v = float(r[col])
            except (KeyError, ValueError, TypeError):
                continue
            if math.isfinite(v):
                values.append(v)
        if not values:
            continue
        a = np.asarray(values, dtype=float)
        stats.append((col, len(a), float(np.mean(a)), float(np.std(a)),
                      float(np.percentile(a, 95)), float(np.max(a))))

    stats.sort(key=lambda x: x[2], reverse=True)
    print(f'File: {Path(args.csv_file)}')
    print(f'Rows used: {len(rows)}')
    print('\n{:38s} {:>6s} {:>10s} {:>10s} {:>10s} {:>10s}'.format(
        'stage', 'N', 'mean(ms)', 'std(ms)', 'P95(ms)', 'max(ms)'))
    print('-' * 92)
    for name, n, mean, std, p95, mx in stats:
        print(f'{name:38s} {n:6d} {mean:10.3f} {std:10.3f} {p95:10.3f} {mx:10.3f}')

if __name__ == '__main__':
    main()
