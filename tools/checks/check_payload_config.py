#!/usr/bin/env python3
"""Offline preflight check. Requires only PyYAML; does NOT move the robot."""
import math
from pathlib import Path
import yaml

root = Path(__file__).resolve().parents[2]
path = root / 'src/ur3_cartesian_pick_place/config/ur3_collision_spheres.yaml'
with path.open(encoding='utf-8') as handle:
    spheres = [s for s in yaml.safe_load(handle)['collision_spheres'] if s.get('enabled', True)]
robot = [s for s in spheres if s.get('group', 'robot') == 'robot']
payload = [s for s in spheres if s.get('group', 'robot') == 'carried_object']
assert robot, 'No robot collision spheres found'
assert payload, 'No carried-object collision spheres found'
assert len({s['name'] for s in spheres}) == len(spheres), 'Duplicate sphere names'
for s in spheres:
    assert 1 <= int(s['link_index']) <= 6, s['name']
    assert float(s['radius']) > 0.0, s['name']
    assert len(s['local_offset']) == 3, s['name']

# Only verifies the supplied 3-sphere, 145 x 80 x 60 mm rectangular box preset.
if len(payload) == 3:
    half_segment = .145 / 6.0
    needed_radius = math.sqrt(.04**2 + .03**2 + half_segment**2)
    actual_radius = min(float(s['radius']) for s in payload)
    print(f'Model coverage (initial 145x80x60 mm box): '
          f'r_needed={needed_radius:.5f} m, r_min={actual_radius:.5f} m')
    if actual_radius < needed_radius:
        print('WARNING: Some corners of the initial box may not be fully enclosed.')

print(f'OK: {len(robot)} normal + {len(payload)} payload = {len(spheres)} '
      'enabled spheres, parsed from:', path)
print('IMPORTANT: This does not verify the physical tool-axis or actual gripper pose.')
