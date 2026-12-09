"""Baselines 1, 2, and 3: Fixed H0 Simulator, Random + Neural Residual, and Active + Neural Residual."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
import torch
from torch import nn

from envs.hidden_reality import HiddenRealityEnv, ObjectSpec, PokeAction, Trajectory
from envs.student_sim import STATE_WEIGHTS, HypothesisSpec, StudentSim


# Strict per-channel magnitude cap for BoundedResidualMLP:
# [pos_x, pos_y, pos_z (m), tilt (rad), vx, vy, vz (m/s), contact_force (N)]
DEFAULT_RESIDUAL_CAP = np.array([0.04, 0.04, 0.02, 0.12, 0.15, 0.15, 0.10, 0.80], dtype=np.float32)


class BaseAgent(ABC):
    """Common evaluation interface for all 4 benchmark baselines."""

    name: str

    @abstractmethod
    def discover(
        self,
        env: HiddenRealityEnv,
        catalog: list[PokeAction],
        *,
        budget: int = 10,
    ) -> None:
        """Interact with the Discovery Object for at most ``budget`` pokes."""

    @abstractmethod
    def predict(self, spec: ObjectSpec, action: PokeAction) -> Trajectory:
        """Predict trajectory for ``action`` on ``spec``."""

    @abstractmethod
    def adapt_transfer(
        self,
        spec: ObjectSpec,
        actions: list[PokeAction],
        targets: list[Trajectory],
    ) -> None:
        """Adapt to an unseen Transfer Object using a small number of adaptation pokes (e.g. 2)."""

    def select_transfer_pokes(
        self,
        spec: ObjectSpec,
        catalog: list[PokeAction],
        *,
        n_pokes: int = 2,
    ) -> list[PokeAction]:
        """Choose ``n_pokes`` adaptation pokes from ``catalog`` for an unseen Transfer Object."""
        rng = np.random.default_rng(77)
        idx = rng.choice(len(catalog), size=min(n_pokes, len(catalog)), replace=False)
        return [catalog[int(i)] for i in idx]


class FixedSimulatorAgent(BaseAgent):
    """Baseline 1: Bare-bones uniform rigid-body simulator (H0) with zero updates."""

    name = "1. Fixed Simulator (H0)"

    def __init__(self) -> None:
        self._sim = StudentSim()

    def discover(
        self,
        env: HiddenRealityEnv,
        catalog: list[PokeAction],
        *,
        budget: int = 10,
    ) -> None:
        # Fixed baseline performs no discovery updates.
        return None

    def predict(self, spec: ObjectSpec, action: PokeAction) -> Trajectory:
        return self._sim.simulate(spec, action, "H0_rigid")

    def adapt_transfer(
        self,
        spec: ObjectSpec,
        actions: list[PokeAction],
        targets: list[Trajectory],
    ) -> None:
        return None


def _build_mlp_inputs(h0_traj: Trajectory, action: PokeAction) -> np.ndarray:
    """Build (T, 15) input features: [h0_state(8), action_vec(6), t_norm(1)]."""
    h0_mat = h0_traj.state_matrix().astype(np.float32)
    t_len = h0_mat.shape[0]
    act_rep = np.repeat(action.as_vector()[None, :], t_len, axis=0)
    t_norm = (h0_traj.t / max(float(h0_traj.t[-1]), 1e-6)).astype(np.float32)[:, None]
    return np.concatenate([h0_mat, act_rep, t_norm], axis=1)


class ResidualMLP(nn.Module):
    """Lightweight CPU PyTorch MLP predicting trajectory residual (real - H0)."""

    def __init__(self, in_dim: int = 15, hidden_dim: int = 64, out_dim: int = 8) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, out_dim),
        )
        self.register_buffer("x_mean", torch.zeros(in_dim, dtype=torch.float32))
        self.register_buffer("x_std", torch.ones(in_dim, dtype=torch.float32))

    def set_norm(self, mean: np.ndarray, std: np.ndarray) -> None:
        self.x_mean.copy_(torch.as_tensor(mean, dtype=torch.float32))
        self.x_std.copy_(torch.as_tensor(np.maximum(std, 1e-4), dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net((x - self.x_mean) / self.x_std)


class BoundedResidualMLP(nn.Module):
    """Small tanh-bounded MLP that learns only the leftover 10-20% unmodeled physics residual.

    Guarantees:
    1. Strict elementwise magnitude bound: ``|delta| <= cap`` via ``cap * tanh(...)``.
    2. Zero-safe outside its active regime: ``delta == 0.0`` whenever ``active_gate == 0.0``.
    """

    def __init__(
        self,
        in_dim: int = 15,
        hidden_dim: int = 40,
        out_dim: int = 8,
        cap: np.ndarray | None = None,
    ) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, out_dim),
        )
        cap_arr = DEFAULT_RESIDUAL_CAP if cap is None else np.asarray(cap, dtype=np.float32)
        self.register_buffer("cap", torch.as_tensor(cap_arr, dtype=torch.float32))
        self.register_buffer("x_mean", torch.zeros(in_dim, dtype=torch.float32))
        self.register_buffer("x_std", torch.ones(in_dim, dtype=torch.float32))

    def set_norm(self, mean: np.ndarray, std: np.ndarray) -> None:
        self.x_mean.copy_(torch.as_tensor(mean, dtype=torch.float32))
        self.x_std.copy_(torch.as_tensor(np.maximum(std, 1e-4), dtype=torch.float32))

    def forward(self, x: torch.Tensor, active_gate: torch.Tensor) -> torch.Tensor:
        """Predict strictly bounded residual gated by ``active_gate`` (0.0 outside active regime)."""
        raw = self.cap * torch.tanh(self.net((x - self.x_mean) / self.x_std))
        return raw * active_gate.unsqueeze(-1)


def _compute_active_regime_gate(base_traj: Trajectory) -> np.ndarray:
    """Return 1.0 during active motion/contact dynamics and 0.0 when object is static/quiescent."""
    speed = np.linalg.norm(base_traj.vel, axis=1)
    active = (speed > 0.015) | (base_traj.tilt_rad > 0.03)
    return active.astype(np.float32)


def train_bounded_residual(
    sim: StudentSim,
    spec: ObjectSpec,
    base_hypothesis: HypothesisSpec,
    base_params: np.ndarray,
    actions: list[PokeAction],
    targets: list[Trajectory],
    *,
    cap: np.ndarray | None = None,
    epochs: int = 120,
    lr: float = 3e-3,
    seed: int = 42,
) -> BoundedResidualMLP:
    """Train a BoundedResidualMLP strictly on the leftover discrepancy ``real - base_physics``."""
    torch.manual_seed(seed)
    xs: list[np.ndarray] = []
    gs: list[np.ndarray] = []
    ys: list[np.ndarray] = []
    for action, target in zip(actions, targets, strict=True):
        base = sim.simulate(spec, action, base_hypothesis, base_params)
        xs.append(_build_mlp_inputs(base, action))
        gs.append(_compute_active_regime_gate(base))
        ys.append((target.state_matrix() - base.state_matrix()).astype(np.float32))

    x_all = np.concatenate(xs, axis=0)
    g_all = np.concatenate(gs, axis=0)
    y_all = np.concatenate(ys, axis=0)

    model = BoundedResidualMLP(cap=cap)
    model.set_norm(x_all.mean(axis=0), x_all.std(axis=0))

    x_t = torch.from_numpy(x_all)
    g_t = torch.from_numpy(g_all)
    y_t = torch.from_numpy(y_all)
    w_t = torch.as_tensor(STATE_WEIGHTS, dtype=torch.float32)
    mask_t = g_t.unsqueeze(-1)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=5e-3)
    model.train()
    for _ in range(epochs):
        opt.zero_grad()
        pred = model(x_t, g_t)
        err = ((pred - y_t) * w_t) ** 2 * mask_t
        loss = err.sum() / torch.clamp(mask_t.sum(), min=1.0)
        loss.backward()
        opt.step()

    model.eval()
    return model


def predict_with_bounded_residual(
    sim: StudentSim,
    model: BoundedResidualMLP,
    spec: ObjectSpec,
    base_hypothesis: HypothesisSpec,
    base_params: np.ndarray,
    action: PokeAction,
) -> tuple[Trajectory, np.ndarray]:
    """Apply BoundedResidualMLP on top of fitted physical model and return ``(traj, delta)``."""
    base = sim.simulate(spec, action, base_hypothesis, base_params)
    x_np = _build_mlp_inputs(base, action)
    g_np = _compute_active_regime_gate(base)
    with torch.no_grad():
        delta = model(torch.from_numpy(x_np), torch.from_numpy(g_np)).numpy().astype(np.float64)
    corrected = base.state_matrix() + delta
    traj = Trajectory(
        t=base.t,
        pos=corrected[:, 0:3],
        quat=base.quat,
        tilt_rad=np.maximum(0.0, corrected[:, 3]),
        vel=corrected[:, 4:7],
        contact_force=np.maximum(0.0, corrected[:, 7]),
    )
    return traj, delta


def train_residual_mlp(
    sim: StudentSim,
    spec: ObjectSpec,
    actions: list[PokeAction],
    targets: list[Trajectory],
    *,
    epochs: int = 140,
    lr: float = 4e-3,
    seed: int = 42,
    init_model: ResidualMLP | None = None,
) -> ResidualMLP:
    """Train (or fine-tune) a small ResidualMLP on ``real - H0`` trajectory errors."""
    torch.manual_seed(seed)
    xs: list[np.ndarray] = []
    ys: list[np.ndarray] = []
    for action, target in zip(actions, targets, strict=True):
        h0 = sim.simulate(spec, action, "H0_rigid")
        xs.append(_build_mlp_inputs(h0, action))
        ys.append((target.state_matrix() - h0.state_matrix()).astype(np.float32))

    x_all = np.concatenate(xs, axis=0)
    y_all = np.concatenate(ys, axis=0)

    if init_model is None:
        model = ResidualMLP()
        model.set_norm(x_all.mean(axis=0), x_all.std(axis=0))
    else:
        model = init_model

    x_t = torch.from_numpy(x_all)
    y_t = torch.from_numpy(y_all)
    w_t = torch.as_tensor(STATE_WEIGHTS, dtype=torch.float32)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-3)
    model.train()
    for _ in range(epochs):
        opt.zero_grad()
        pred = model(x_t)
        loss = torch.mean(((pred - y_t) * w_t) ** 2)
        loss.backward()
        opt.step()

    model.eval()
    return model


def predict_with_residual(
    sim: StudentSim,
    model: ResidualMLP,
    spec: ObjectSpec,
    action: PokeAction,
) -> Trajectory:
    """Apply trained ResidualMLP correction on top of H0 trajectory."""
    h0 = sim.simulate(spec, action, "H0_rigid")
    x_np = _build_mlp_inputs(h0, action)
    with torch.no_grad():
        delta = model(torch.from_numpy(x_np)).numpy().astype(np.float64)
    corrected = h0.state_matrix() + delta
    return Trajectory(
        t=h0.t,
        pos=corrected[:, 0:3],
        quat=h0.quat,
        tilt_rad=np.maximum(0.0, corrected[:, 3]),
        vel=corrected[:, 4:7],
        contact_force=np.maximum(0.0, corrected[:, 7]),
    )


class RandomNeuralResidualAgent(BaseAgent):
    """Baseline 2: 10 random pokes + small PyTorch MLP residual corrector."""

    name = "2. Random Pokes + Neural Residual"

    def __init__(self, *, seed: int = 42) -> None:
        self._seed = seed
        self._sim = StudentSim()
        self._model: ResidualMLP | None = None

    def discover(
        self,
        env: HiddenRealityEnv,
        catalog: list[PokeAction],
        *,
        budget: int = 10,
    ) -> None:
        rng = np.random.default_rng(self._seed)
        indices = rng.choice(len(catalog), size=min(budget, len(catalog)), replace=False)
        actions = [catalog[int(i)] for i in indices]
        targets = [env.step_poke(a, add_noise=True) for a in actions]
        self._model = train_residual_mlp(
            self._sim, env.spec, actions, targets, epochs=140, seed=self._seed
        )

    def predict(self, spec: ObjectSpec, action: PokeAction) -> Trajectory:
        if self._model is None:
            return self._sim.simulate(spec, action, "H0_rigid")
        return predict_with_residual(self._sim, self._model, spec, action)

    def adapt_transfer(
        self,
        spec: ObjectSpec,
        actions: list[PokeAction],
        targets: list[Trajectory],
    ) -> None:
        if not actions:
            return
        self._model = train_residual_mlp(
            self._sim,
            spec,
            actions,
            targets,
            epochs=70,
            lr=3e-3,
            seed=self._seed + 100,
            init_model=self._model,
        )


class ActiveNeuralResidualAgent(BaseAgent):
    """Baseline 3: 10 active pokes chosen by 3-model ensemble disagreement + MLP residual."""

    name = "3. Active Pokes + Neural Residual"

    def __init__(self, *, seed: int = 42, ensemble_size: int = 3) -> None:
        self._seed = seed
        self._ensemble_size = ensemble_size
        self._sim = StudentSim()
        self._model: ResidualMLP | None = None

    def discover(
        self,
        env: HiddenRealityEnv,
        catalog: list[PokeAction],
        *,
        budget: int = 10,
    ) -> None:
        rng = np.random.default_rng(self._seed)
        used: set[int] = set()
        actions: list[PokeAction] = []
        targets: list[Trajectory] = []

        # 3 initial seed pokes (1 per kind if available)
        init_indices = [0, min(8, len(catalog) - 1), min(16, len(catalog) - 1)]
        for idx in init_indices[: min(3, budget)]:
            used.add(idx)
            a = catalog[idx]
            actions.append(a)
            targets.append(env.step_poke(a, add_noise=True))

        # Precompute H0 features for catalog to keep active acquisition fast on CPU
        cat_inputs = [
            _build_mlp_inputs(self._sim.simulate(env.spec, a, "H0_rigid"), a) for a in catalog
        ]

        while len(actions) < budget and len(used) < len(catalog):
            ensemble: list[ResidualMLP] = []
            for m_idx in range(self._ensemble_size):
                # Bootstrap resample collected pokes for genuine ensemble diversity
                boot = rng.choice(len(actions), size=len(actions), replace=True)
                b_act = [actions[int(k)] for k in boot]
                b_tgt = [targets[int(k)] for k in boot]
                ensemble.append(
                    train_residual_mlp(
                        self._sim,
                        env.spec,
                        b_act,
                        b_tgt,
                        epochs=65,
                        seed=self._seed + len(actions) * 10 + m_idx,
                    )
                )

            # Pick unseen catalog poke with maximum weighted ensemble disagreement
            best_idx = -1
            best_score = -1.0
            for idx in range(len(catalog)):
                if idx in used:
                    continue
                x_t = torch.from_numpy(cat_inputs[idx])
                with torch.no_grad():
                    preds = np.stack([m(x_t).numpy() * STATE_WEIGHTS for m in ensemble], axis=0)
                disagreement = float(np.mean(np.var(preds, axis=0)))
                if disagreement > best_score:
                    best_score = disagreement
                    best_idx = idx

            used.add(best_idx)
            a = catalog[best_idx]
            actions.append(a)
            targets.append(env.step_poke(a, add_noise=True))

        self._model = train_residual_mlp(
            self._sim, env.spec, actions, targets, epochs=140, seed=self._seed + 999
        )

    def predict(self, spec: ObjectSpec, action: PokeAction) -> Trajectory:
        if self._model is None:
            return self._sim.simulate(spec, action, "H0_rigid")
        return predict_with_residual(self._sim, self._model, spec, action)

    def adapt_transfer(
        self,
        spec: ObjectSpec,
        actions: list[PokeAction],
        targets: list[Trajectory],
    ) -> None:
        if not actions:
            return
        self._model = train_residual_mlp(
            self._sim,
            spec,
            actions,
            targets,
            epochs=70,
            lr=3e-3,
            seed=self._seed + 200,
            init_model=self._model,
        )
