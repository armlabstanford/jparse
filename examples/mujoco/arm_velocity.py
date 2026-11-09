"""
ArmVelocityController: a small joint-velocity control API for fixed-base arms
(Franka Panda, PUMA 560) in MuJoCo.

Design
------
* The arm's actuators are turned into joint velocity servos
  (tau = kv (qd_cmd - qd)), as on a velocity-interface robot.
* ``resolved_rate_velocity`` computes joint velocities from a Cartesian target
  through a generalised Jacobian inverse (J-PARSE, pseudo-inverse or damped
  least squares). ``apply_velocity`` sends them to the servos and feeds
  gravity, Coriolis and viscous friction forward.

Typical use
-----------
    ctl = ArmVelocityController(get_robot_spec("panda"))
    ctl.reset()
    while sim_running:
        qd = ctl.resolved_rate_velocity(target_xyz, method="jparse", q_nullspace=ctl.home_q)
        ctl.apply_velocity(qd)
        ctl.step()
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence

import mujoco
import numpy as np

from jparse_core import JParse


HOME_Q = np.array([0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785])

# Where robot models live. Inside the container these are /opt/...; natively,
# point MENAGERIE_DIR at a mujoco_menagerie checkout (e.g.
# ~/.cache/robot_descriptions/mujoco_menagerie) and MODELS_DIR at ./models.
MENAGERIE_DIR = Path(os.environ.get("MENAGERIE_DIR", "/opt/mujoco_menagerie"))
MODELS_DIR = Path(os.environ.get("MODELS_DIR", "/opt/models"))


@dataclass(frozen=True)
class RobotSpec:
    """Everything the controller needs to know about one arm."""
    name: str
    scene: Path                # scene without a target body
    scene_with_target: Path    # scene with the draggable 'target' mocap body
    joint_names: tuple[str, ...]
    ee_body: str
    home_q: np.ndarray
    kv: float = 50.0               # velocity-servo gain [Nm s/rad]; 0 keeps the gain in the model file


ROBOTS = {
    "panda": RobotSpec(
        name="panda",
        scene=MENAGERIE_DIR / "franka_emika_panda/scene.xml",
        scene_with_target=MENAGERIE_DIR / "franka_emika_panda/scene_with_target.xml",
        joint_names=tuple(f"joint{i}" for i in range(1, 8)),
        ee_body="hand",
        home_q=HOME_Q,
    ),
    # Unimation PUMA 560: 6-DoF, so a 6-DoF pose task leaves no null-space.
    # Home = elbow-up reach, EE ~(0.57, -0.15, 0.55) m, tool pointing down.
    "puma560": RobotSpec(
        name="puma560",
        scene=MODELS_DIR / "puma560/scene.xml",
        scene_with_target=MODELS_DIR / "puma560/scene_with_target.xml",
        joint_names=tuple(f"j{i}" for i in range(1, 7)),
        ee_body="link7",
        home_q=np.array([0.0, 0.7854, -0.1745, 0.0, 0.6109, 0.0]),
        kv=0.0,               # 0 = keep the kv baked into puma560.xml (100 / 10 per joint)
    ),
}


def get_robot_spec(name: str) -> RobotSpec:
    try:
        return ROBOTS[name]
    except KeyError:
        raise ValueError(f"unknown robot '{name}'; choose from {sorted(ROBOTS)}") from None


INVERSE_METHODS = ("jparse", "jparse_dc", "pinv", "dls")


def rotation_error(R_des: np.ndarray, R: np.ndarray) -> np.ndarray:
    """Small-angle rotation vector (world frame) taking R to R_des.

    vee((R_err - R_err^T)/2) with R_err = R_des R^T equals sin(theta)*axis ≈ theta*axis.
    """
    R_err = np.asarray(R_des) @ np.asarray(R).T
    return 0.5 * np.array([
        R_err[2, 1] - R_err[1, 2],
        R_err[0, 2] - R_err[2, 0],
        R_err[1, 0] - R_err[0, 1],
    ])


def jacobian_inverse(
    J: np.ndarray,
    method: str = "jparse",
    gamma: float = 0.1,
    damping: float = 0.1,
    M: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Generalised inverse of J (m x n) plus its null-space projector (n x n).

    * ``jparse``: J-PARSE (Jacobian Projection And Retaining Singular Elements),
      singular values below ``gamma * sigma_max`` are treated as singular. The
      singular-direction gain is left at 1, matching the paper's ROS
      implementation (jparse_cls.py, where the extra Kp_singular factor is
      commented out): the retained singular component is then continuous with
      the projected component at the gamma threshold.
    * ``jparse_dc``: dynamically consistent J-PARSE (needs the mass matrix
      ``M``). J-PARSE runs on the inertia-weighted Jacobian J~ = J L^-T
      (M = L L^T) and is mapped back with L^-T. Away from singularities this is
      the mass-weighted inverse M^-1 J^T (J M^-1 J^T)^-1. gamma is tested on
      J~, not on J.
    * ``pinv``: Moore-Penrose pseudo-inverse (blows up near singularities).
    * ``dls``: damped least squares J^T (J J^T + damping^2 I)^-1.
    """
    if method == "jparse":
        return JParse(gamma).compute(J, return_nullspace=True)
    if method == "jparse_dc":
        if M is None:
            raise ValueError("jparse_dc needs the mass matrix M")
        L = np.linalg.cholesky(M)
        J_tilde = np.linalg.solve(L, J.T).T
        X, N_tilde = JParse(gamma).compute(J_tilde, return_nullspace=True)
        # q = L^-T z maps the weighted coordinates z back to joints
        return np.linalg.solve(L.T, X), np.linalg.solve(L.T, N_tilde @ L.T)
    if method == "pinv":
        J_inv = np.linalg.pinv(J)
    elif method == "dls":
        J_inv = J.T @ np.linalg.inv(J @ J.T + damping**2 * np.eye(J.shape[0]))
    else:
        raise ValueError(f"unknown inverse method '{method}'; choose from {INVERSE_METHODS}")
    return J_inv, np.eye(J.shape[1]) - J_inv @ J


class ArmVelocityController:
    """Joint-velocity control API for any fixed-base arm described by a RobotSpec.

    The actuators become joint velocity servos (tau = kv (v_cmd - v)) and
    ``apply_velocity`` writes joint velocity commands (resolved-rate
    controllers, as on a velocity-interface robot).
    """

    def __init__(self, spec: RobotSpec, xml_path: str | Path | None = None) -> None:
        self.spec = spec
        self.home_q = np.asarray(spec.home_q, dtype=np.float64)
        arm_joint_names = spec.joint_names
        ee_body_name = spec.ee_body
        self.model = mujoco.MjModel.from_xml_path(str(xml_path or spec.scene_with_target))
        self.data = mujoco.MjData(self.model)

        self.arm_joint_names = list(arm_joint_names)
        self.n_arm = len(self.arm_joint_names)

        self.arm_dofs = np.array([self._joint_dof(n) for n in self.arm_joint_names])
        self.arm_qpos = np.array([self._joint_qpos(n) for n in self.arm_joint_names])
        # Menagerie convention: first n_arm actuators correspond to the arm joints.
        self.arm_actuators = np.arange(min(self.n_arm, self.model.nu))

        self.ee_body = self._body(ee_body_name)
        self.jnt_lo, self.jnt_hi = self._joint_limits()

        # For mjGAIN_FIXED + mjBIAS_AFFINE: u = gainprm[0]*ctrl + biasprm[0]
        #   + biasprm[1]*qpos + biasprm[2]*qvel.
        if len(self.arm_actuators) < self.n_arm:
            raise RuntimeError("the model needs one actuator per arm joint")
        # Turn every arm actuator into a velocity servo: u = kv*(ctrl - qvel).
        for a in self.arm_actuators:
            kv = spec.kv if spec.kv > 0 else float(self.model.actuator_gainprm[a, 0])
            self.model.actuator_gainprm[a, :] = 0.0
            self.model.actuator_biasprm[a, :] = 0.0
            self.model.actuator_gainprm[a, 0] = kv
            self.model.actuator_biasprm[a, 2] = -kv
            self.model.actuator_ctrllimited[a] = 0

    # ------------------------------------------------------------------ helpers
    def _joint(self, name: str) -> int:
        jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)
        if jid < 0:
            raise RuntimeError(f"joint '{name}' not found")
        return jid

    def _joint_dof(self, name: str) -> int:
        return int(self.model.jnt_dofadr[self._joint(name)])

    def _joint_qpos(self, name: str) -> int:
        return int(self.model.jnt_qposadr[self._joint(name)])

    def _body(self, name: str) -> int:
        bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, name)
        if bid < 0:
            raise RuntimeError(f"body '{name}' not found")
        return bid

    def _joint_limits(self):
        lo = np.full(self.n_arm, -np.inf)
        hi = np.full(self.n_arm, +np.inf)
        for i, n in enumerate(self.arm_joint_names):
            jid = self._joint(n)
            if self.model.jnt_limited[jid]:
                lo[i], hi[i] = self.model.jnt_range[jid]
        return lo, hi

    # ------------------------------------------------------------------ state
    def reset(self, q: Optional[np.ndarray] = None) -> None:
        if q is None:
            q = self.home_q
        self.data.qpos[self.arm_qpos] = q
        self.data.qvel[self.arm_dofs] = 0.0
        self.data.qfrc_applied[self.arm_dofs] = 0.0
        self.data.ctrl[self.arm_actuators] = 0.0
        mujoco.mj_forward(self.model, self.data)

    @property
    def q(self) -> np.ndarray:
        return self.data.qpos[self.arm_qpos].copy()

    @property
    def qdot(self) -> np.ndarray:
        return self.data.qvel[self.arm_dofs].copy()

    @property
    def ee_pos(self) -> np.ndarray:
        return self.data.xpos[self.ee_body].copy()

    @property
    def ee_rot(self) -> np.ndarray:
        return self.data.xmat[self.ee_body].reshape(3, 3).copy()

    def jacobian(self) -> np.ndarray:
        """6 x n_arm spatial Jacobian (linear stacked on angular) at the EE body."""
        jacp = np.zeros((3, self.model.nv))
        jacr = np.zeros((3, self.model.nv))
        mujoco.mj_jacBody(self.model, self.data, jacp, jacr, self.ee_body)
        return np.vstack([jacp, jacr])[:, self.arm_dofs]

    def mass_matrix(self) -> np.ndarray:
        """Mass matrix restricted to the arm DoFs (n_arm x n_arm)."""
        M_full = np.zeros((self.model.nv, self.model.nv))
        mujoco.mj_fullM(self.model, M_full, self.data.qM)
        return M_full[np.ix_(self.arm_dofs, self.arm_dofs)].copy()

    def coriolis_gravity(self) -> np.ndarray:
        """Gravity + coriolis + centrifugal torques for the arm (qfrc_bias)."""
        return self.data.qfrc_bias[self.arm_dofs].copy()

    # ---------------------------------------------------------------- velocity
    def apply_velocity(self, qd_cmd: np.ndarray, gravity_compensate: bool = True,
                       friction_compensate: bool = True) -> None:
        """Stage joint velocity commands for the velocity servos.

        Gravity/coriolis and the modelled viscous joint friction (dof_damping *
        qd_cmd) are fed forward on qfrc_applied so the proportional servos only
        have to track velocity, as a real velocity-interface arm's inner loop
        (with its integral action / friction model) would.
        """
        cmd = np.asarray(qd_cmd, dtype=np.float64)
        if cmd.shape != (self.n_arm,):
            raise ValueError(f"qd_cmd must be shape ({self.n_arm},), got {cmd.shape}")
        self.data.ctrl[self.arm_actuators] = cmd
        ff = self.coriolis_gravity() if gravity_compensate else np.zeros(self.n_arm)
        if friction_compensate:
            ff = ff + self.model.dof_damping[self.arm_dofs] * cmd
        self.data.qfrc_applied[self.arm_dofs] = ff

    def step(self, n_substeps: int = 1) -> None:
        """Advance the simulation."""
        for _ in range(n_substeps):
            mujoco.mj_step(self.model, self.data)

    # ----------------------------------------------------- high-level controllers
    def resolved_rate_velocity(
        self,
        p_des: np.ndarray,
        R_des: Optional[np.ndarray] = None,
        pd_des: Optional[np.ndarray] = None,
        wd_des: Optional[np.ndarray] = None,
        method: str = "jparse",
        kp_pos: float = 3.0,
        kp_rot: float = 3.0,
        gamma: float = 0.1,
        damping: float = 0.1,
        q_nullspace: Optional[np.ndarray] = None,
        kp_null: float = 1.0,
        max_pos_err: float = 0.05,
    ) -> np.ndarray:
        """Resolved-rate (joint velocity) control through a generalised Jacobian inverse.

        The paper's velocity-level controller (xArm / Kinova / PUMA experiments):

            e      = clamp(x_des - x, max_pos_err)               (position part, as in the paper)
            qd     = J# (Kp e + xd_des) + N kp_null (q_null - q)  [rad/s]

        with J# from ``method`` ("jparse", "pinv", "dls"); position-only when
        ``R_des`` is None, full 6-DoF pose otherwise. Feed the result to
        ``apply_velocity``.
        """
        p, R = self.ee_pos, self.ee_rot
        J = self.jacobian()
        if pd_des is None: pd_des = np.zeros(3)
        if wd_des is None: wd_des = np.zeros(3)

        e_pos = np.asarray(p_des) - p
        if max_pos_err is not None and np.linalg.norm(e_pos) > max_pos_err:
            e_pos = e_pos / np.linalg.norm(e_pos) * max_pos_err

        if R_des is None:
            J = J[:3]
            v_task = kp_pos * e_pos + np.asarray(pd_des)
        else:
            Kp = np.diag([kp_pos] * 3 + [kp_rot] * 3)
            e = np.concatenate([e_pos, rotation_error(R_des, R)])
            v_task = Kp @ e + np.concatenate([np.asarray(pd_des), np.asarray(wd_des)])

        J_inv, N = jacobian_inverse(J, method, gamma, damping, M=self.mass_matrix())
        qd = J_inv @ v_task
        if q_nullspace is not None:
            qd = qd + N @ (kp_null * (np.asarray(q_nullspace) - self.q))
        return qd

    def singularity_metrics(self, position_only: bool = False) -> tuple[float, float]:
        """(manipulability sqrt(det(J J^T)), inverse condition number sigma_min/sigma_max)."""
        J = self.jacobian()
        if position_only:
            J = J[:3]
        s = np.linalg.svd(J, compute_uv=False)
        return float(np.prod(s)), float(s[-1] / s[0])
