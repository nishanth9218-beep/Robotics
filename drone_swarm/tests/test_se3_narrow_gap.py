import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from drone_swarm.control.se3_controller import RigidBodyQuadcopterSE3, SE3GeometricController
from drone_swarm.math3d import Vec3, rot_to_euler
from drone_swarm.types import NarrowWindow


class TestSE3NarrowGapFlight(unittest.TestCase):
    def test_knife_edge_roll_threads_narrow_window(self) -> None:
        ctrl = SE3GeometricController(wingspan_m=0.76, frame_height_m=0.22)
        window = NarrowWindow(
            window_id="narrow_slit",
            center=Vec3(0.0, 0.0, 6.0),
            normal_xy=(1.0, 0.0),
            width_m=0.56,   # narrower than 0.76 m wingspan!
            height_m=1.50,
        )
        plan = ctrl.plan_narrow_gap(window, entry_dist_m=3.2, exit_dist_m=3.2)
        self.assertGreater(math.degrees(plan.knife_edge_roll_rad), 50.0)

        drone = RigidBodyQuadcopterSE3(
            initial_pos=plan.entry_point,
            initial_vel=Vec3(4.5, 0.0, 0.0),
            wingspan_m=0.76,
            frame_height_m=0.22,
        )

        dt = 0.005
        passage_width_at_gap = None
        max_roll_deg = 0.0
        for step in range(360):
            t = step * dt
            # Smooth ballistic reference across the 6.4 m window corridor
            alpha = min(1.0, t / 1.2)
            pos_ref = plan.entry_point + (plan.exit_point - plan.entry_point) * alpha
            vel_ref = Vec3(5.0, 0.0, 0.0) if alpha < 1.0 else Vec3()

            # Roll knife-edge while traversing window core, recover level after exit
            near_gap = abs(drone.state.position.x - window.center.x) < 1.8
            roll_cmd = plan.knife_edge_roll_rad if near_gap else 0.0

            out = ctrl.compute_control(
                drone.state,
                pos_ref=pos_ref,
                vel_ref=vel_ref,
                acc_ref=Vec3(),
                knife_edge_roll_rad=roll_cmd,
                passage_dir_xy=Vec3(1.0, 0.0, 0.0),
            )
            drone.step(out, dt)
            roll, _, _ = rot_to_euler(drone.state.rotation)
            max_roll_deg = max(max_roll_deg, abs(math.degrees(roll)))

            if abs(drone.state.position.x - window.center.x) < 0.25:
                passage_width_at_gap = drone.effective_horizontal_width()

        self.assertGreater(max_roll_deg, 50.0)
        self.assertIsNotNone(passage_width_at_gap)
        self.assertLess(passage_width_at_gap, window.width_m)
        self.assertGreater(drone.state.position.x, 1.5)


if __name__ == "__main__":
    unittest.main()
