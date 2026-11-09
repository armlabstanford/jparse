"""
Circle-tracking demo: the arm traces a circle in Cartesian space with
resolved-rate control (ArmVelocityController.resolved_rate_velocity) and
velocity feedforward. The planned circle is drawn in the viewer as a ring of
small grey spheres; a green sphere shows the moving setpoint; a thin red trail
shows the actual end-effector path.

    python circle_traj.py [--robot puma560 --method jparse --radius 0.12 --period 5.0 --plane yz]
    SPACE pauses; H homes; ESC quits.
"""

import argparse
import os
import time
from collections import deque
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np

from arm_velocity import INVERSE_METHODS, ROBOTS, ArmVelocityController, get_robot_spec

# GLFW keycodes
KEY_SPACE, KEY_ESC, KEY_H = 32, 256, 72


def plane_basis(name: str):
    """Return (e1, e2, normal) for the named plane."""
    name = name.lower()
    if name == "yz":
        return np.array([0., 1., 0.]), np.array([0., 0., 1.]), np.array([1., 0., 0.])
    if name == "xz":
        return np.array([1., 0., 0.]), np.array([0., 0., 1.]), np.array([0., 1., 0.])
    if name == "xy":
        return np.array([1., 0., 0.]), np.array([0., 1., 0.]), np.array([0., 0., 1.])
    raise ValueError(f"unknown plane '{name}' (use xy, xz, or yz)")


def circle_target(t: float, center, e1, e2, radius: float, period: float):
    """Return (p_des, pd_des) for time t."""
    w = 2.0 * np.pi / period
    c, s = np.cos(w * t), np.sin(w * t)
    p = center + radius * (c * e1 + s * e2)
    pd = radius * w * (-s * e1 + c * e2)
    return p, pd


def draw_geom(scn, idx, gtype, size, pos, rgba, mat=None):
    """Initialise / update one geom in viewer.user_scn."""
    g = scn.geoms[idx]
    if mat is None:
        mat = np.eye(3).flatten()
    mujoco.mjv_initGeom(
        g, type=gtype,
        size=np.asarray(size, dtype=np.float64),
        pos=np.asarray(pos, dtype=np.float64),
        mat=np.asarray(mat, dtype=np.float64).flatten(),
        rgba=np.asarray(rgba, dtype=np.float32),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--robot", choices=sorted(ROBOTS), default="panda")
    ap.add_argument("--xml", type=Path, default=None,
                    help="Override the robot's default scene xml")
    ap.add_argument("--radius", type=float, default=0.12, help="Circle radius (m)")
    ap.add_argument("--period", type=float, default=5.0, help="One revolution (s)")
    ap.add_argument("--plane", default="yz", choices=("yz", "xz", "xy"))
    ap.add_argument("--method", choices=INVERSE_METHODS, default="jparse",
                    help="Jacobian inverse used by the resolved-rate controller")
    ap.add_argument("--gamma", type=float, default=0.1)
    ap.add_argument("--dls-lambda", type=float, default=0.1)
    ap.add_argument("--vel-kp", type=float, default=3.0, help="Task gain [1/s]")
    ap.add_argument("--n-waypoints", type=int, default=48,
                    help="How many marker spheres draw the planned circle")
    ap.add_argument("--trail-len", type=int, default=240,
                    help="Number of past EE points to render as a trail")
    args = ap.parse_args()

    os.environ.setdefault("MUJOCO_GL", "glfw")

    spec = get_robot_spec(args.robot)
    ctl = ArmVelocityController(spec, args.xml or spec.scene)
    ctl.reset()

    e1, e2, _ = plane_basis(args.plane)

    # Anchor the circle at the EE's current position projected into the plane.
    # Shift the centre so the EE starts on the circle (t=0 → +radius * e1).
    p0 = ctl.ee_pos
    center = p0 - args.radius * e1

    print(__doc__)
    print(f"robot={args.robot}  method={args.method}  plane={args.plane}  radius={args.radius} m  period={args.period} s")
    print(f"center = {center}    EE start = {p0}")
    print(f"max linear speed = {2*np.pi*args.radius/args.period:.3f} m/s")

    # Trajectory time is SIMULATION time (ctl.data.time), not the wall clock: the
    # render loop cannot hold 500 Hz, so several physics steps run per frame to
    # keep up with real time and the target never runs ahead of the simulation.
    state = {"paused": False, "t0": ctl.data.time, "wall0": time.time()}
    sim_dt = ctl.model.opt.timestep
    max_steps_per_frame = 20
    trail = deque(maxlen=args.trail_len)
    err_window = deque(maxlen=int(args.period / 0.002))   # ~1 revolution of samples

    def key_callback(keycode):
        if keycode == KEY_SPACE:
            state["paused"] = not state["paused"]
            print(f"[paused = {state['paused']}]")
        elif keycode == KEY_H:
            ctl.reset()
            state["t0"] = ctl.data.time; state["wall0"] = time.time()
            trail.clear(); err_window.clear()
            print("[home]")

    def control_step(p_des, pd_des):
        """One controller update + one physics step toward (p_des, pd_des)."""
        qd = ctl.resolved_rate_velocity(
            p_des, pd_des=pd_des, method=args.method, kp_pos=args.vel_kp,
            gamma=args.gamma, damping=args.dls_lambda, q_nullspace=ctl.home_q,
        )
        ctl.apply_velocity(qd)
        ctl.step()

    with mujoco.viewer.launch_passive(
        ctl.model, ctl.data, key_callback=key_callback,
    ) as viewer:
        scn = viewer.user_scn
        n_static = args.n_waypoints
        scn.ngeom = n_static + 1 + args.trail_len   # waypoints + setpoint + trail

        # Static circle waypoints — render once.
        for i in range(n_static):
            phi = 2 * np.pi * i / n_static
            p = center + args.radius * (np.cos(phi) * e1 + np.sin(phi) * e2)
            draw_geom(scn, i, mujoco.mjtGeom.mjGEOM_SPHERE,
                      size=[0.005, 0, 0], pos=p, rgba=[0.6, 0.6, 0.6, 0.55])

        last_report = time.time()
        while viewer.is_running():
            now = time.time()
            if state["paused"]:
                state["wall0"] = now - (ctl.data.time - state["t0"])   # freeze the clock offset
            # Physics steps needed for sim time to catch up with the wall clock.
            behind = (now - state["wall0"]) - (ctl.data.time - state["t0"])
            n_steps = 0 if state["paused"] else int(np.clip(behind / sim_dt, 1, max_steps_per_frame))
            for _ in range(n_steps):
                t = ctl.data.time - state["t0"]
                p_des, pd_des = circle_target(t, center, e1, e2, args.radius, args.period)
                control_step(p_des, pd_des)
            t = ctl.data.time - state["t0"]
            p_des, pd_des = circle_target(t, center, e1, e2, args.radius, args.period)

            err = np.linalg.norm(p_des - ctl.ee_pos)
            err_window.append(err)
            trail.append(ctl.ee_pos.copy())

            # Live setpoint (green) and EE trail (red, fading).
            draw_geom(scn, n_static, mujoco.mjtGeom.mjGEOM_SPHERE,
                      size=[0.014, 0, 0], pos=p_des, rgba=[0.1, 0.9, 0.2, 0.9])
            for k in range(args.trail_len):
                if k < len(trail):
                    age = (len(trail) - 1 - k) / max(len(trail), 1)
                    rgba = [0.95, 0.2, 0.15, 0.9 * (1 - age)]
                    draw_geom(scn, n_static + 1 + k,
                              mujoco.mjtGeom.mjGEOM_SPHERE,
                              size=[0.004, 0, 0], pos=trail[k], rgba=rgba)
                else:
                    draw_geom(scn, n_static + 1 + k,
                              mujoco.mjtGeom.mjGEOM_SPHERE,
                              size=[0.0001, 0, 0], pos=[0, 0, -10],
                              rgba=[0, 0, 0, 0])

            viewer.sync()

            if now - last_report > 1.0 and len(err_window) > 50:
                rms = float(np.sqrt(np.mean(np.square(err_window))))
                peak = float(np.max(err_window))
                print(f"  tracking err  rms={rms*1000:6.2f} mm   "
                      f"peak={peak*1000:6.2f} mm   (window ~1 rev)")
                last_report = now


if __name__ == "__main__":
    main()
