"""Ground-truth deceptive MuJoCo tabletop environments with synthetic sensor noise."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import mujoco
import numpy as np

MechanismName = Literal[
    "off_center_mass",
    "uneven_friction",
    "internal_pendulum",
    "elastic_tether",
    "compound_mass_friction",
    "pure_noise_rigid",
]
MECHANISM_NAMES: tuple[MechanismName, ...] = (
    "off_center_mass",
    "uneven_friction",
    "internal_pendulum",
)
STRESS_MECHANISM_NAMES: tuple[MechanismName, ...] = (
    "elastic_tether",
    "compound_mass_friction",
)


@dataclass(frozen=True)
class SensorNoiseConfig:
    """Realistic sensor corruption: Gaussian jitter + per-trial constant bias + slow linear drift."""

    pos_jitter_m: float = 0.0035
    tilt_jitter_rad: float = 0.025
    vel_jitter_mps: float = 0.030
    force_jitter_n: float = 0.22
    # Per-trial randomized constant bias (drawn fresh per poke so it cannot be memorized as physics)
    pos_bias_m: float = 0.0025
    tilt_bias_rad: float = 0.012
    force_bias_n: float = 0.15
    # Per-trial randomized slow linear drift per second (bias + drift * t)
    pos_drift_mps: float = 0.0020
    tilt_drift_radps: float = 0.010
    force_drift_nps: float = 0.12


@dataclass(frozen=True)
class ObjectSpec:
    """Observable outer geometry and nominal mass known to the Student Simulator (H0)."""

    name: str
    shape: Literal["box", "cylinder"]
    half_extents: tuple[float, float, float]  # (hx, hy, hz); for cylinder hx=hy=radius
    mass_kg: float
    base_friction: float = 0.20


@dataclass(frozen=True)
class PokeAction:
    """Safe diagnostic tabletop poke action."""

    kind: Literal["slow_slide", "high_tip", "push_and_stop"]
    force_n: float
    direction_rad: float
    height_frac: float  # 0.15 = near base, 0.85 = near top
    duration_s: float = 0.30

    def as_vector(self) -> np.ndarray:
        """Compact 6D numeric representation for neural baselines."""
        kind_id = {"slow_slide": 0.0, "high_tip": 1.0, "push_and_stop": 2.0}[self.kind]
        return np.array(
            [
                kind_id,
                self.force_n,
                math.cos(self.direction_rad),
                math.sin(self.direction_rad),
                self.height_frac,
                self.duration_s,
            ],
            dtype=np.float32,
        )


@dataclass(frozen=True)
class Trajectory:
    """Time-series observation returned by a single diagnostic poke."""

    t: np.ndarray  # (T,)
    pos: np.ndarray  # (T, 3)
    quat: np.ndarray  # (T, 4)
    tilt_rad: np.ndarray  # (T,)
    vel: np.ndarray  # (T, 3)
    contact_force: np.ndarray  # (T,)

    def state_matrix(self) -> np.ndarray:
        """Return unified (T, 8) state matrix: [x, y, z, tilt_rad, vx, vy, vz, contact_force]."""
        return np.column_stack([self.pos, self.tilt_rad, self.vel, self.contact_force])


@dataclass(frozen=True)
class HiddenPhysicsParams:
    """Internal ground-truth physics parameters hidden from the agents."""

    com_offset: tuple[float, float, float] = (0.0, 0.0, 0.0)
    # Spatially varying sticky friction patch on table
    use_friction_patch: bool = False
    patch_center_x: float = 0.0
    patch_center_y: float = 0.0
    patch_half_x: float = 0.08
    patch_half_y: float = 0.15
    patch_friction: float = 0.20
    # Internal moving weight (slosh proxy: damped internal pendulum/mass)
    use_internal_pendulum: bool = False
    internal_mass_ratio: float = 0.0  # fraction of total mass in internal pendulum
    internal_damping: float = 0.04
    # Out-of-library elastic tether pulling object back toward origin (x=0, y=0)
    use_elastic_tether: bool = False
    tether_stiffness: float = 0.0  # N/m
    tether_damping: float = 0.0  # N*s/m


def _box_inertia(mass: float, hx: float, hy: float, hz: float) -> tuple[float, float, float]:
    lx, ly, lz = 2.0 * hx, 2.0 * hy, 2.0 * hz
    return (
        mass * (ly * ly + lz * lz) / 12.0,
        mass * (lx * lx + lz * lz) / 12.0,
        mass * (lx * lx + ly * ly) / 12.0,
    )


def _cylinder_inertia(mass: float, r: float, hz: float) -> tuple[float, float, float]:
    h = 2.0 * hz
    ixy = mass * (3.0 * r * r + h * h) / 12.0
    iz = 0.5 * mass * r * r
    return (ixy, ixy, iz)


def build_tabletop_mjcf(spec: ObjectSpec, hidden: HiddenPhysicsParams) -> str:
    """Construct a numerically rock-solid MuJoCo XML for a tabletop trick object."""
    hx, hy, hz = spec.half_extents
    shell_mass = spec.mass_kg
    internal_mass = 0.0
    if hidden.use_internal_pendulum and hidden.internal_mass_ratio > 0.01:
        ratio = float(np.clip(hidden.internal_mass_ratio, 0.05, 0.70))
        internal_mass = spec.mass_kg * ratio
        shell_mass = spec.mass_kg * (1.0 - ratio)

    if spec.shape == "box":
        geom_xml = (
            f'<geom name="obj_geom" type="box" size="{hx:.4f} {hy:.4f} {hz:.4f}" '
            f'rgba="0.88 0.42 0.18 1" condim="3" '
            f'friction="{spec.base_friction:.4f} 0.005 0.0001" '
            f'solref="0.008 1.0" solimp="0.92 0.96 0.001"/>'
        )
        ix, iy, iz = _box_inertia(shell_mass, hx, hy, hz)
    else:
        geom_xml = (
            f'<geom name="obj_geom" type="cylinder" size="{hx:.4f} {hz:.4f}" '
            f'rgba="0.22 0.55 0.88 1" condim="3" '
            f'friction="{spec.base_friction:.4f} 0.005 0.0001" '
            f'solref="0.008 1.0" solimp="0.92 0.96 0.001"/>'
        )
        ix, iy, iz = _cylinder_inertia(shell_mass, hx, hz)

    cx, cy, cz = hidden.com_offset
    # Clamp CoM offset strictly inside object bounds for physical validity
    cx = float(np.clip(cx, -0.75 * hx, 0.75 * hx))
    cy = float(np.clip(cy, -0.75 * hy, 0.75 * hy))
    cz = float(np.clip(cz, -0.50 * hz, 0.50 * hz))

    pendulum_xml = ""
    if hidden.use_internal_pendulum and internal_mass > 1e-4:
        # Internal damped 2-DoF sliding/sloshing weight suspended inside container
        slide_lim_x = max(0.012, 0.65 * hx)
        slide_lim_y = max(0.012, 0.65 * hy)
        damping = float(np.clip(hidden.internal_damping, 0.005, 0.50))
        stiffness = 2.8 * internal_mass  # natural slosh frequency ~2.5-3.5 Hz
        pendulum_xml = f"""
      <body name="internal_slosh" pos="0 0 {0.15 * hz:.4f}">
        <joint name="slosh_x" type="slide" axis="1 0 0"
               range="{-slide_lim_x:.4f} {slide_lim_x:.4f}"
               stiffness="{stiffness:.4f}" damping="{damping:.4f}" limited="true"/>
        <joint name="slosh_y" type="slide" axis="0 1 0"
               range="{-slide_lim_y:.4f} {slide_lim_y:.4f}"
               stiffness="{stiffness:.4f}" damping="{damping:.4f}" limited="true"/>
        <inertial pos="0 0 0" mass="{internal_mass:.4f}" diaginertia="1e-4 1e-4 1e-4"/>
        <geom name="slosh_bob" type="sphere" size="0.012" rgba="0.9 0.2 0.2 0.5"
              contype="0" conaffinity="0"/>
      </body>"""

    return f"""<mujoco model="{spec.name}">
  <option timestep="0.002" gravity="0 0 -9.81" integrator="implicitfast"/>
  <worldbody>
    <geom name="table" type="plane" size="2.0 2.0 0.01"
          condim="3" friction="{spec.base_friction:.4f} 0.005 0.0001"
          solref="0.008 1.0" solimp="0.92 0.96 0.001"/>
    <body name="object" pos="0 0 {hz + 0.0005:.5f}">
      <joint name="obj_free" type="free"/>
      <inertial pos="{cx:.5f} {cy:.5f} {cz:.5f}" mass="{shell_mass:.4f}"
                diaginertia="{ix:.6f} {iy:.6f} {iz:.6f}"/>
      {geom_xml}
      {pendulum_xml}
    </body>
  </worldbody>
</mujoco>
"""


def _quat_tilt_rad(quat: np.ndarray) -> float:
    """Compute tilt angle (rad) between object local +Z axis and world +Z axis."""
    qw, qx, qy, qz = float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3])
    # Z-component of rotated (0, 0, 1) vector
    zz = 1.0 - 2.0 * (qx * qx + qy * qy)
    return float(math.acos(max(-1.0, min(1.0, zz))))


def simulate_poke(
    spec: ObjectSpec,
    hidden: HiddenPhysicsParams,
    action: PokeAction,
    *,
    total_s: float = 1.2,
    obs_fps: float = 50.0,
) -> Trajectory:
    """Run a clean deterministic MuJoCo rollout of ``action`` on ``(spec, hidden)``."""
    xml = build_tabletop_mjcf(spec, hidden)
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)

    obj_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "object")
    obj_geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "obj_geom")
    table_geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "table")

    # Settle for 10 steps before poke
    for _ in range(10):
        mujoco.mj_step(model, data)

    n_obs = round(total_s * obs_fps)
    dt_obs = 1.0 / obs_fps
    substeps = max(1, round(dt_obs / model.opt.timestep))

    t_arr = np.arange(n_obs, dtype=np.float64) * dt_obs
    pos_arr = np.zeros((n_obs, 3), dtype=np.float64)
    quat_arr = np.zeros((n_obs, 4), dtype=np.float64)
    tilt_arr = np.zeros(n_obs, dtype=np.float64)
    vel_arr = np.zeros((n_obs, 3), dtype=np.float64)
    cforce_arr = np.zeros(n_obs, dtype=np.float64)

    fx = action.force_n * math.cos(action.direction_rad)
    fy = action.force_n * math.sin(action.direction_rad)
    hz = spec.half_extents[2]
    # World-frame application height relative to object center
    z_offset = (2.0 * float(np.clip(action.height_frac, 0.05, 0.95)) - 1.0) * hz
    c_buf = np.zeros(6, dtype=np.float64)

    for i in range(n_obs):
        ti = t_arr[i]

        for s in range(substeps):
            t_curr = ti + s * model.opt.timestep
            obj_pos = data.xpos[obj_body_id]

            # Spatially varying table friction (pure physical transition, zero lip snag)
            if hidden.use_friction_patch:
                in_x = abs(float(obj_pos[0]) - hidden.patch_center_x) <= hidden.patch_half_x
                in_y = abs(float(obj_pos[1]) - hidden.patch_center_y) <= hidden.patch_half_y
                mu = hidden.patch_friction if (in_x and in_y) else spec.base_friction
                model.geom_friction[table_geom_id, 0] = mu
                model.geom_friction[obj_geom_id, 0] = mu

            # Apply diagnostic poke wrench to object body at configured height
            data.xfrc_applied[:] = 0.0
            f_total = np.zeros(3, dtype=np.float64)
            tau_total = np.zeros(3, dtype=np.float64)
            if t_curr < action.duration_s:
                if action.kind == "push_and_stop":
                    scale = 1.0 if t_curr < 0.75 * action.duration_s else -0.45
                else:
                    scale = 1.0
                f_poke = np.array([fx * scale, fy * scale, 0.0], dtype=np.float64)
                r_vec = np.array([0.0, 0.0, z_offset], dtype=np.float64)
                f_total += f_poke
                tau_total += np.cross(r_vec, f_poke)

            # Out-of-library invisible elastic tether pulling object back toward origin (0, 0)
            if hidden.use_elastic_tether and hidden.tether_stiffness > 0.0:
                vx_obj, vy_obj = float(data.qvel[0]), float(data.qvel[1])
                f_tether_x = -hidden.tether_stiffness * float(obj_pos[0]) - (
                    hidden.tether_damping * vx_obj
                )
                f_tether_y = -hidden.tether_stiffness * float(obj_pos[1]) - (
                    hidden.tether_damping * vy_obj
                )
                f_total[0] += f_tether_x
                f_total[1] += f_tether_y

            data.xfrc_applied[obj_body_id, :3] = f_total
            data.xfrc_applied[obj_body_id, 3:] = tau_total

            mujoco.mj_step(model, data)

        pos_arr[i] = data.xpos[obj_body_id]
        quat_arr[i] = data.xquat[obj_body_id]
        tilt_arr[i] = _quat_tilt_rad(quat_arr[i])
        vel_arr[i] = data.qvel[:3]

        total_cf = 0.0
        for c_idx in range(data.ncon):
            mujoco.mj_contactForce(model, data, c_idx, c_buf)
            total_cf += float(np.linalg.norm(c_buf[:3]))
        cforce_arr[i] = total_cf

    return Trajectory(
        t=t_arr,
        pos=pos_arr,
        quat=quat_arr,
        tilt_rad=tilt_arr,
        vel=vel_arr,
        contact_force=cforce_arr,
    )


class HiddenRealityEnv:
    """Ground-truth tabletop world with hidden physics and realistic sensor noise."""

    def __init__(
        self,
        mechanism: MechanismName,
        variant: Literal["discovery", "transfer"],
        spec: ObjectSpec,
        hidden: HiddenPhysicsParams,
        *,
        noise_scale: float = 1.0,
        noise_config: SensorNoiseConfig | None = None,
        seed: int = 42,
    ) -> None:
        self.mechanism = mechanism
        self.variant = variant
        self.spec = spec
        self._hidden = hidden
        self._noise_scale = noise_scale
        self._noise_cfg = noise_config or SensorNoiseConfig()
        self._rng = np.random.default_rng(seed)
        self.poke_count = 0

    def reset_seed(self, seed: int) -> None:
        self._rng = np.random.default_rng(seed)

    def step_poke(self, action: PokeAction, *, add_noise: bool = True) -> Trajectory:
        """Execute a diagnostic poke and return noisy (jitter + per-trial bias + linear drift) obs."""
        self.poke_count += 1
        clean = simulate_poke(self.spec, self._hidden, action)
        if not add_noise or self._noise_scale <= 0.0:
            return clean

        s = self._noise_scale
        nc = self._noise_cfg
        t = clean.t

        # Per-trial randomized constant bias + slow linear drift + per-sample Gaussian jitter
        pos_bias = self._rng.normal(0.0, nc.pos_bias_m * s, size=(1, 3))
        pos_drift = self._rng.normal(0.0, nc.pos_drift_mps * s, size=(1, 3)) * t[:, None]
        pos_jitter = self._rng.normal(0.0, nc.pos_jitter_m * s, size=clean.pos.shape)
        pos_noisy = clean.pos + pos_bias + pos_drift + pos_jitter

        tilt_bias = float(self._rng.normal(0.0, nc.tilt_bias_rad * s))
        tilt_drift = float(self._rng.normal(0.0, nc.tilt_drift_radps * s)) * t
        tilt_jitter = self._rng.normal(0.0, nc.tilt_jitter_rad * s, size=clean.tilt_rad.shape)
        tilt_noisy = np.maximum(0.0, clean.tilt_rad + tilt_bias + tilt_drift + tilt_jitter)

        vel_jitter = self._rng.normal(0.0, nc.vel_jitter_mps * s, size=clean.vel.shape)
        vel_noisy = clean.vel + vel_jitter

        cf_bias = float(self._rng.normal(0.0, nc.force_bias_n * s))
        cf_drift = float(self._rng.normal(0.0, nc.force_drift_nps * s)) * t
        cf_jitter = self._rng.normal(0.0, nc.force_jitter_n * s, size=clean.contact_force.shape)
        cf_noisy = np.maximum(0.0, clean.contact_force + cf_bias + cf_drift + cf_jitter)

        return Trajectory(
            t=clean.t,
            pos=pos_noisy,
            quat=clean.quat,
            tilt_rad=tilt_noisy,
            vel=vel_noisy,
            contact_force=cf_noisy,
        )


def make_hidden_env(
    mechanism: MechanismName,
    variant: Literal["discovery", "transfer"] = "discovery",
    *,
    noise_scale: float = 1.0,
    seed: int = 42,
) -> HiddenRealityEnv:
    """Factory returning the 6 benchmark worlds (3 mechanisms x Discovery / Transfer)."""
    if mechanism == "off_center_mass":
        if variant == "discovery":
            spec = ObjectSpec(
                name="cube_off_center_discovery",
                shape="box",
                half_extents=(0.05, 0.05, 0.05),
                mass_kg=0.50,
                base_friction=0.45,
            )
            hidden = HiddenPhysicsParams(com_offset=(0.030, 0.0, 0.0))
        else:
            spec = ObjectSpec(
                name="prism_off_center_transfer",
                shape="box",
                half_extents=(0.045, 0.055, 0.085),
                mass_kg=0.85,
                base_friction=0.45,
            )
            hidden = HiddenPhysicsParams(com_offset=(0.0, 0.030, 0.0))

    elif mechanism == "uneven_friction":
        if variant == "discovery":
            spec = ObjectSpec(
                name="cylinder_sticky_discovery",
                shape="cylinder",
                half_extents=(0.045, 0.045, 0.055),
                mass_kg=0.45,
                base_friction=0.16,
            )
            hidden = HiddenPhysicsParams(
                use_friction_patch=True,
                patch_center_x=0.16,
                patch_center_y=0.0,
                patch_half_x=0.09,
                patch_half_y=0.18,
                patch_friction=0.80,
            )
        else:
            spec = ObjectSpec(
                name="block_sticky_transfer",
                shape="box",
                half_extents=(0.055, 0.045, 0.042),
                mass_kg=0.68,
                base_friction=0.16,
            )
            hidden = HiddenPhysicsParams(
                use_friction_patch=True,
                patch_center_x=-0.18,
                patch_center_y=0.0,
                patch_half_x=0.09,
                patch_half_y=0.18,
                patch_friction=0.84,
            )

    elif mechanism == "internal_pendulum":
        if variant == "discovery":
            spec = ObjectSpec(
                name="bottle_slosh_discovery",
                shape="cylinder",
                half_extents=(0.045, 0.045, 0.090),
                mass_kg=0.60,
                base_friction=0.18,
            )
            hidden = HiddenPhysicsParams(
                use_internal_pendulum=True,
                internal_mass_ratio=0.45,
                internal_damping=0.025,
            )
        else:
            spec = ObjectSpec(
                name="container_slosh_transfer",
                shape="cylinder",
                half_extents=(0.060, 0.060, 0.085),
                mass_kg=0.95,
                base_friction=0.18,
            )
            hidden = HiddenPhysicsParams(
                use_internal_pendulum=True,
                internal_mass_ratio=0.52,
                internal_damping=0.040,
            )
    elif mechanism == "elastic_tether":
        if variant == "discovery":
            spec = ObjectSpec(
                name="block_elastic_tether_discovery",
                shape="box",
                half_extents=(0.05, 0.05, 0.05),
                mass_kg=0.50,
                base_friction=0.14,
            )
            hidden = HiddenPhysicsParams(
                use_elastic_tether=True,
                tether_stiffness=14.0,
                tether_damping=0.35,
            )
        else:
            spec = ObjectSpec(
                name="block_elastic_tether_transfer",
                shape="box",
                half_extents=(0.06, 0.05, 0.055),
                mass_kg=0.70,
                base_friction=0.14,
            )
            hidden = HiddenPhysicsParams(
                use_elastic_tether=True,
                tether_stiffness=18.0,
                tether_damping=0.45,
            )

    elif mechanism == "compound_mass_friction":
        if variant == "discovery":
            spec = ObjectSpec(
                name="block_compound_discovery",
                shape="box",
                half_extents=(0.05, 0.05, 0.05),
                mass_kg=0.50,
                base_friction=0.18,
            )
            hidden = HiddenPhysicsParams(
                com_offset=(0.028, 0.0, 0.0),
                use_friction_patch=True,
                patch_center_x=0.16,
                patch_center_y=0.0,
                patch_half_x=0.09,
                patch_half_y=0.18,
                patch_friction=0.80,
            )
        else:
            spec = ObjectSpec(
                name="prism_compound_transfer",
                shape="box",
                half_extents=(0.05, 0.055, 0.075),
                mass_kg=0.75,
                base_friction=0.18,
            )
            hidden = HiddenPhysicsParams(
                com_offset=(0.0, 0.028, 0.0),
                use_friction_patch=True,
                patch_center_x=-0.16,
                patch_center_y=0.0,
                patch_half_x=0.09,
                patch_half_y=0.18,
                patch_friction=0.82,
            )

    elif mechanism == "pure_noise_rigid":
        # Ground truth is pure uniform rigid body (H0) — tests anti-hallucination under noise/bias/drift
        spec = ObjectSpec(
            name=f"cube_pure_noise_{variant}",
            shape="box",
            half_extents=(0.05, 0.05, 0.05),
            mass_kg=0.50,
            base_friction=0.25,
        )
        hidden = HiddenPhysicsParams()
    else:
        raise ValueError(f"Unknown mechanism: {mechanism}")

    return HiddenRealityEnv(
        mechanism=mechanism,
        variant=variant,
        spec=spec,
        hidden=hidden,
        noise_scale=noise_scale,
        seed=seed,
    )


def sample_diagnostic_catalog() -> list[PokeAction]:
    """Curated pool of 24 diverse diagnostic pokes covering sliding, tipping, and slosh."""
    catalog: list[PokeAction] = []
    # 1. Slow base slides in 4 cardinal directions at 2 forces (probes uneven friction)
    for ang in (0.0, math.pi, math.pi / 2.0, -math.pi / 2.0):
        for force in (2.2, 3.6):
            catalog.append(
                PokeAction(
                    kind="slow_slide",
                    force_n=force,
                    direction_rad=ang,
                    height_frac=0.20,
                    duration_s=0.38,
                )
            )
    # 2. Gentle-to-firm high tips in 4 cardinal directions (includes 4.8N for heavier 0.85kg prism)
    for ang in (0.0, math.pi, math.pi / 2.0, -math.pi / 2.0):
        for force in (2.2, 4.8):
            catalog.append(
                PokeAction(
                    kind="high_tip",
                    force_n=force,
                    direction_rad=ang,
                    height_frac=0.88,
                    duration_s=0.35,
                )
            )
    # 3. Quick push-and-stop impulses in 4 directions at 2 forces (excites internal slosh)
    for ang in (0.0, math.pi, math.pi / 2.0, -math.pi / 2.0):
        for force in (2.6, 4.0):
            catalog.append(
                PokeAction(
                    kind="push_and_stop",
                    force_n=force,
                    direction_rad=ang,
                    height_frac=0.45,
                    duration_s=0.28,
                )
            )
    return catalog
