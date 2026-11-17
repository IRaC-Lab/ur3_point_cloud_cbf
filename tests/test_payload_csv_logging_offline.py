#!/usr/bin/env python3
"""ROS2-independent checks for the controller CSV payload/table diagnostics.

Run: python3 tests/test_payload_csv_logging_offline.py
This validates log arithmetic and state flags, NOT robot hardware safety.
"""
import ast
from pathlib import Path
import numpy as np

SOURCE = (Path(__file__).resolve().parents[1]
          / 'src/ur3_cartesian_pick_place/ur3_cartesian_pick_place'
          / 'pick_place_original_cbf_controller.py')
tree = ast.parse(SOURCE.read_text(encoding="utf-8"))
controller_class = next(node for node in tree.body if isinstance(node, ast.ClassDef)
                        and node.name == 'PickPlaceOldAvoidanceCBFController')
log_method = next(node for node in controller_class.body if isinstance(node, ast.FunctionDef)
                  and node.name == 'write_csv_log')
method = ast.FunctionDef(name='write_csv_log', args=log_method.args, body=log_method.body,
                         decorator_list=[], returns=None, type_comment=None)
namespace = {'np': np}
exec(compile(ast.fix_missing_locations(ast.Module(body=[method], type_ignores=[])),
             str(SOURCE), 'exec'), namespace)
write_csv_log = namespace['write_csv_log']

class Collector:
    def __init__(self):
        self.rows = []
    def writerow(self, row):
        self.rows.append(row)

class FakeController:
    def __init__(self, *, carrying, protection, payload_h):
        self.csv_writer = Collector()
        self.csv_file = None
        self.csv_rows_since_flush = 0
        self.rate = 50
        self.obstacle_position = None
        self.obstacle_velocity = np.zeros(3)
        self.margin = 0.04
        self.work_table_margin = 0.01
        self.work_table_cbf_enabled = True
        self.object_sphere_indices = [15, 16, 17]
        self._carrying = carrying
        self._protection = protection
        self._payload_h = payload_h
        self.state = 'LIFT' if carrying and protection else 'PLACE' if carrying else 'PRE_PICK'
        self.direction = 'A_TO_B'
        self.cycle_count = 1
        self.avoidance_active = False
        self.active_sphere_name = None
        self.singularity_cbf_enabled = True
        self.singularity_h = 0.2
        self.singularity_mu = 0.0008
        self.singularity_sigma_min = 0.01
        self.singularity_command_blocked = False
        self.dls_lambda = 0.02
        self.q = np.zeros(6)
    def carrying_object(self):
        return self._carrying
    def protect_carried_object_from_table(self):
        return self._protection
    def object_table_clearance(self, q):
        return self._payload_h
    def target_for_state(self):
        return np.array([0.2, 0.4, 0.2])
    def obstacle_stale(self):
        return True
    def _csv_vector(self, prefix, values):
        return {f'{prefix}{i+1}': float(v) for i, v in enumerate(values)}

def run_case(carrying, protection, h, expect_collision, expect_violation, expect_allowed):
    obj = FakeController(carrying=carrying, protection=protection, payload_h=h)
    write_csv_log(obj,
        elapsed=2.0, position_error=0.1, orientation_error_norm=0.02,
        minimum_h=np.inf, minimum_floor_h=0.1, avoid_ratio=0,
        avoid_sphere_name='none', closing_speed=0,
        obstacle_active_count=0, floor_active_count=0, qp_status=1,
        qp_ms=0.2, qdot_pickplace=np.zeros(6),
        qdot_nominal=np.zeros(6), qdot_safe=np.zeros(6),
        tcp_position=np.array([0.201, 0.4, 0.207]))
    row = obj.csv_writer.rows[0]
    assert row['payload_table_collision'] == expect_collision, row
    assert row['payload_table_safety_violation'] == expect_violation, row
    assert row['payload_table_contact_allowed'] == expect_allowed, row
    assert abs(row['tcp_xy_error_m'] - 0.001) < 1e-10
    assert abs(row['tcp_z_error_m'] - 0.007) < 1e-10
    assert row['human_observation_valid'] == 0
    assert row['payload_table_command_blocked'] == 0
    if carrying:
        assert abs(row['payload_table_collision_clearance_m'] - (h + 0.01)) < 1e-12
    else:
        assert np.isnan(row['payload_table_collision_clearance_m'])
    return row

if __name__ == '__main__':
    run_case(True, True, 0.02, 0, 0, 0)     # protected and safely separated
    run_case(True, True, -0.006, 0, 1, 0)  # safety margin violated, no contact
    run_case(True, True, -0.012, 1, 1, 0)  # modeled contact while protected
    run_case(True, False, -0.012, 1, '', 1) # intentional PLACE contact
    run_case(False, False, float('nan'), '', '', '') # no payload
    # Headers and written keys must remain consistent to avoid DictWriter errors.
    init_method = next(n for n in controller_class.body if isinstance(n, ast.FunctionDef)
                       and n.name == 'init_csv_log')
    headers = next(ast.literal_eval(node.value) for node in ast.walk(init_method)
                   if isinstance(node, ast.Assign)
                   and any(isinstance(t, ast.Name) and t.id == 'fieldnames' for t in node.targets))
    sample_row = run_case(True, True, 0.01, 0, 0, 0)
    assert set(headers) == set(sample_row), f'Mismatch: {set(headers) ^ set(sample_row)}'
    print('PASS: payload/table logging flags, XY/Z errors, CSV header consistency')
