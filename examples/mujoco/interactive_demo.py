"""
Interactive J-PARSE demo for the Franka Panda and PUMA 560 in MuJoCo.

The arm is driven through joint velocity servos by resolved-rate control,
qd = J# (Kp e), the paper's xArm / Kinova / PUMA controller. The red mocap
sphere is the Cartesian target; drag it with the mouse or nudge it with the
keyboard. Drag it beyond the arm's reach or through a wrist/elbow singularity
and compare the methods.

Controls (focus the viewer first):
  Mouse:  Ctrl + Right-drag      translate the red sphere
  W / S   target +X / -X (forward / back)
  A / D   target +Y / -Y (left / right)
  Q / E   target +Z / -Z (up / down)
  R       snap target to current EE
  H       reset arm to HOME pose
  M       cycle the inverse: jparse -> jparse_dc -> pinv -> dls
  SPACE   pause / resume control
  ESC     quit
"""

import argparse
import os
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np

from arm_velocity import INVERSE_METHODS, ROBOTS, ArmVelocityController, get_robot_spec

# GLFW keycodes (uppercase ASCII for letters, plus a few specials)
KEY_SPACE, KEY_ESC = 32, 256
KEY_A, KEY_D, KEY_E, KEY_H = 65, 68, 69, 72
KEY_M, KEY_Q, KEY_R, KEY_S, KEY_W = 77, 81, 82, 83, 87


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--robot", choices=sorted(ROBOTS), default="panda")
    ap.add_argument("--xml", type=Path, default=None,
                    help="Override the robot's default scene xml")
    ap.add_argument("--kbd-step", type=float, default=0.02)
    ap.add_argument("--mode", choices=INVERSE_METHODS, default="jparse")
    ap.add_argument("--vel-kp", type=float, default=3.0,
                    help="Task gain for resolved-rate control [1/s]")
    ap.add_argument("--gamma", type=float, default=0.1, help="J-PARSE singularity threshold")
    ap.add_argument("--dls-lambda", type=float, default=0.1, help="DLS damping")
    args = ap.parse_args()

    os.environ.setdefault("MUJOCO_GL", "glfw")

    ctl = ArmVelocityController(get_robot_spec(args.robot), args.xml)
    ctl.reset()
    modes = INVERSE_METHODS

    target_body = mujoco.mj_name2id(ctl.model, mujoco.mjtObj.mjOBJ_BODY, "target")
    if target_body < 0:
        raise RuntimeError("scene is missing the 'target' mocap body")
    target_mocap = int(ctl.model.body_mocapid[target_body])
    ctl.data.mocap_pos[target_mocap] = ctl.ee_pos

    state = {"mode": args.mode, "paused": False, "mode_idx": modes.index(args.mode),
             "last_report": time.time()}

    def nudge(axis: int, sign: float):
        ctl.data.mocap_pos[target_mocap, axis] += sign * args.kbd_step

    def cycle_mode():
        state["mode_idx"] = (state["mode_idx"] + 1) % len(modes)
        state["mode"] = modes[state["mode_idx"]]
        print(f"[mode = {state['mode']}]")

    def key_callback(keycode: int):
        if keycode == KEY_SPACE:
            state["paused"] = not state["paused"]
            print(f"[paused = {state['paused']}]")
        elif keycode == KEY_M:
            cycle_mode()
        elif keycode == KEY_R:
            ctl.data.mocap_pos[target_mocap] = ctl.ee_pos
            print("[target snapped to EE]")
        elif keycode == KEY_H:
            ctl.reset()
            ctl.data.mocap_pos[target_mocap] = ctl.ee_pos
            print("[home]")
        elif keycode == KEY_W: nudge(0, +1)
        elif keycode == KEY_S: nudge(0, -1)
        elif keycode == KEY_A: nudge(1, +1)
        elif keycode == KEY_D: nudge(1, -1)
        elif keycode == KEY_Q: nudge(2, +1)
        elif keycode == KEY_E: nudge(2, -1)

    print(__doc__)
    print(f"robot = {args.robot}    start mode = {state['mode']}    EE @ {ctl.ee_pos}")

    with mujoco.viewer.launch_passive(
        ctl.model, ctl.data, key_callback=key_callback
    ) as viewer:
        while viewer.is_running():
            target = ctl.data.mocap_pos[target_mocap].copy()

            if state["paused"]:
                qd = np.zeros(ctl.n_arm)
            else:
                qd = ctl.resolved_rate_velocity(
                    target, method=state["mode"], kp_pos=args.vel_kp,
                    gamma=args.gamma, damping=args.dls_lambda,
                    q_nullspace=ctl.home_q,
                )
            ctl.apply_velocity(qd)
            ctl.step()
            viewer.sync()

            if time.time() - state["last_report"] > 1.0:
                manip, inv_cond = ctl.singularity_metrics(position_only=True)
                err = np.linalg.norm(target - ctl.ee_pos)
                print(f"  [{state['mode']:<12s}] err={err*1000:6.1f} mm  "
                      f"manip={manip:.4f}  inv_cond={inv_cond:.3f}  "
                      f"|qdot|max={np.abs(ctl.qdot).max():.2f}")
                state["last_report"] = time.time()


if __name__ == "__main__":
    main()
