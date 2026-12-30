"""Pieces 1, 2, 3, and 5a: Pure-Python trainable Looped MoE + Dense Twins ("Village AI v4").

Key v4 upgrades (zero oracle cheats during training/runtime):
- Optional Pre-RMSNorm (`use_rmsnorm=True`) inside each loop block for stable multi-lap depth.
- True mini-batch Switch-style load balancing (`batch_balance=True` in `fit()`) so individual
  examples can specialize strongly into huts while batches stay balanced overall.
- AdamW decoupled weight decay + cosine LR schedule in `fit()`.
- Self-supervised halting: halt head learns from the model's OWN correctness & confidence
  at each lap (never from hand-labeled `target_lap`).
- Uncertainty-gated router diversity: encourages switching huts on Lap r only when the
  model is still uncertain after Lap r-1 (never from hand-labeled `tier >= 2`).
- Exact `param_count()`, `tie_weights`, and `use_campfire` toggles for honest ablations.
- Backwards-compatible JSON checkpointing (`schema_version=4`, loads v3 checkpoints).

Note: `Example.tier` is strictly for post-hoc evaluation reporting — never seen by the
model during training or inference.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Any

TRAIT_NAMES = [
    "feathers",
    "swims",
    "flies",
    "runs_on_land",
    "fins",
    "roots",
    "leaves",
    "red",
    "origin_afghan",
    "tiny",
    "heavy",
    "multi_step",
]

HUT_NAMES = ["Bird Hut", "Fish Hut", "Plant Hut", "Land Hut"]

CLASS_NAMES = [
    "simple_land_insect",
    "flying_bird",
    "standard_fish",
    "normal_plant",
    "swimming_bird",
    "running_bird",
    "heavy_semi_aquatic",
    "special_plant_query",
]

# Archetype definitions: (name, base traits, class_id, eval_tier 1..3)
# eval_tier is ONLY for evaluation breakdowns (easy vs cross-hut vs hard).
ARCHETYPES: list[tuple[str, list[float], int, int]] = [
    ("ant", [0.0, 0.0, 0.0, 0.9, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0], 0, 1),
    ("beetle", [0.0, 0.0, 0.2, 0.85, 0.0, 0.0, 0.0, 0.0, 0.0, 0.95, 0.0, 0.0], 0, 1),
    ("eagle", [1.0, 0.0, 1.0, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.2, 0.0], 1, 1),
    ("sparrow", [1.0, 0.0, 0.95, 0.2, 0.0, 0.0, 0.0, 0.0, 0.0, 0.7, 0.0, 0.0], 1, 1),
    ("salmon", [0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.2, 0.0, 0.0, 0.1, 0.0], 2, 1),
    ("trout", [0.0, 1.0, 0.0, 0.0, 0.95, 0.0, 0.0, 0.0, 0.0, 0.2, 0.1, 0.0], 2, 1),
    ("oak", [0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.8, 0.0], 3, 1),
    ("grass", [0.0, 0.0, 0.0, 0.0, 0.0, 0.9, 1.0, 0.0, 0.0, 0.4, 0.0, 0.0], 3, 1),
    # Cross-hut boundary examples
    ("penguin", [1.0, 0.95, 0.0, 0.35, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.4, 0.4], 4, 2),
    ("puffin", [0.95, 0.85, 0.45, 0.2, 0.0, 0.0, 0.0, 0.1, 0.0, 0.3, 0.1, 0.4], 4, 2),
    ("ostrich", [1.0, 0.0, 0.0, 0.95, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.65, 0.4], 5, 2),
    ("emu", [0.95, 0.0, 0.0, 0.9, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.55, 0.35], 5, 2),
    # Hard multi-trait / multi-step examples
    ("hippopotamus", [0.0, 0.8, 0.0, 0.8, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.9], 6, 3),
    ("walrus", [0.0, 0.9, 0.0, 0.55, 0.3, 0.0, 0.0, 0.0, 0.0, 0.0, 0.95, 0.85], 6, 3),
    ("red_afghan_apple", [0.0, 0.0, 0.0, 0.0, 0.0, 0.3, 0.6, 1.0, 1.0, 0.1, 0.0, 1.0], 7, 3),
    ("venus_flytrap", [0.0, 0.0, 0.0, 0.15, 0.0, 0.85, 0.9, 0.4, 0.0, 0.2, 0.0, 0.95], 7, 3),
]


@dataclass
class Example:
    name: str
    x: list[float]
    label: int
    tier: int  # Evaluation-only bucket (never read by training/inference!)


@dataclass
class InferenceTrace:
    query_name: str
    predicted_label: int
    predicted_class: str
    true_label: int | None
    correct: bool | None
    confidence: float
    laps_used: int
    lap1_confidence: float = 0.0
    lap1_entropy: float = 0.0
    lap_routes: list[list[tuple[str, float]]] = field(default_factory=list)
    lap_gates: list[dict[str, float]] = field(default_factory=list)
    lap_halt_probs: list[float] = field(default_factory=list)
    lap_campfire_norm: list[float] = field(default_factory=list)
    latent_delta_norms: list[float] = field(default_factory=list)
    switched_expert_between_laps: bool = False


def _sigmoid(z: float) -> float:
    if z >= 0:
        ez = math.exp(-z)
        return 1.0 / (1.0 + ez)
    ez = math.exp(z)
    return ez / (1.0 + ez)


def _softmax(logits: list[float], temp: float = 1.0) -> list[float]:
    inv_t = 1.0 / max(temp, 1e-4)
    scaled = [v * inv_t for v in logits]
    m = max(scaled)
    exps = [math.exp(v - m) for v in scaled]
    s = sum(exps) or 1e-12
    return [v / s for v in exps]


def _entropy(probs: list[float]) -> float:
    return -sum(p * math.log(max(p, 1e-12)) for p in probs)


def _matvec(w: list[list[float]], x: list[float], b: list[float]) -> list[float]:
    out = []
    for row, bi in zip(w, b):
        acc = bi
        for wij, xj in zip(row, x):
            acc += wij * xj
        out.append(acc)
    return out


def _dot(a: list[float], b: list[float]) -> float:
    return sum(ai * bi for ai, bi in zip(a, b))


def _l2_norm(v: list[float]) -> float:
    return math.sqrt(sum(vi * vi for vi in v))


def _rmsnorm(v: list[float], gamma: list[float], eps: float = 1e-5) -> tuple[list[float], float]:
    ms = sum(vi * vi for vi in v) / max(1, len(v))
    inv = 1.0 / math.sqrt(ms + eps)
    return [gi * vi * inv for vi, gi in zip(v, gamma)], inv


def build_dataset(
    samples_per_archetype: int = 16,
    noise_std: float = 0.11,
    seed: int = 7,
) -> tuple[list[Example], list[Example]]:
    """Build deterministic train/test splits of easy, cross-hut, and hard examples."""
    rng = random.Random(seed)
    train: list[Example] = []
    test: list[Example] = []
    for name, base, label, tier in ARCHETYPES:
        for i in range(samples_per_archetype):
            noisy = [max(0.0, min(1.0, v + rng.gauss(0.0, noise_std))) for v in base]
            ex = Example(name=name, x=noisy, label=label, tier=tier)
            if i % 4 == 0:
                test.append(ex)
            else:
                train.append(ex)
    rng.shuffle(train)
    rng.shuffle(test)
    return train, test


def archetype_vector(name: str) -> Example:
    """Return the clean canonical vector for a named archetype."""
    for a_name, base, label, tier in ARCHETYPES:
        if a_name == name:
            return Example(name=a_name, x=list(base), label=label, tier=tier)
    raise KeyError(f"Unknown archetype: {name}")


class VillageLoopedMoE:
    """Trainable Looped MoE with zero oracle cheats, plus untied/dense baseline support.

    Set:
    - `max_loops=1` (with `n_experts=0` or normal) for a parameter-matched 1-pass baseline.
    - `tie_weights=False` for a compute-matched unlooped stack (`max_loops` unique blocks!).
    - `use_campfire=False` to ablate the always-on shared expert.
    - `use_rmsnorm=True` to apply Pre-RMSNorm inside each loop iteration.
    """

    def __init__(
        self,
        d_in: int = len(TRAIT_NAMES),
        d_model: int = 10,
        n_experts: int = 4,
        n_classes: int = len(CLASS_NAMES),
        max_loops: int = 4,
        top_k: int = 2,
        per_loop_router: bool = True,
        tie_weights: bool = True,
        use_campfire: bool = True,
        use_rmsnorm: bool = False,
        diversity_weight: float = 0.25,
        load_balance_weight: float = 0.08,
        halt_conf_target: float = 0.72,
        router_temp: float = 0.85,
        res_scale: float = 0.5,
        input_inject: float = 0.35,
        seed: int = 42,
    ) -> None:
        self.d_in = d_in
        self.d_model = d_model
        self.n_experts = n_experts
        self.n_classes = n_classes
        self.max_loops = max_loops
        self.top_k = min(top_k, n_experts) if n_experts > 0 else 0
        self.per_loop_router = per_loop_router
        self.tie_weights = tie_weights
        self.use_campfire = use_campfire
        self.use_rmsnorm = use_rmsnorm
        self.diversity_weight = diversity_weight
        self.load_balance_weight = load_balance_weight
        self.halt_conf_target = halt_conf_target
        self.router_temp = router_temp
        self.res_scale = res_scale
        self.input_inject = input_inject

        rng = random.Random(seed)
        self.params: dict[str, list[Any]] = {}

        def init_mat(rows: int, cols: int, scale: float | None = None) -> list[list[float]]:
            s = scale if scale is not None else math.sqrt(1.0 / cols)
            return [[rng.gauss(0.0, s) for _ in range(cols)] for _ in range(rows)]

        def init_vec(n: int, fill: float = 0.0) -> list[float]:
            return [fill for _ in range(n)]

        # Prelude: input trait doors -> hidden state h0
        self.params["W_pre"] = init_mat(d_model, d_in)
        self.params["b_pre"] = init_vec(d_model)

        # Number of distinct parameter blocks (1 when looped/weight-tied; max_loops when untied!)
        n_blocks = 1 if tie_weights else max_loops

        if use_rmsnorm:
            for b in range(n_blocks):
                self.params[f"g_norm_b{b}"] = init_vec(d_model, 1.0)

        if use_campfire:
            for b in range(n_blocks):
                self.params[f"W_sh_b{b}"] = init_mat(d_model, d_model, 0.35)
                self.params[f"b_sh_b{b}"] = init_vec(d_model)
                self.params[f"W_sh_g_b{b}"] = init_mat(d_model, d_model, 0.25)
                self.params[f"b_sh_g_b{b}"] = init_vec(d_model, 0.5)

        for b in range(n_blocks):
            for e in range(n_experts):
                self.params[f"W_e{e}_b{b}"] = init_mat(d_model, d_model, 0.35)
                self.params[f"b_e{e}_b{b}"] = init_vec(d_model)
                self.params[f"W_g{e}_b{b}"] = init_mat(d_model, d_model, 0.25)
                self.params[f"b_g{e}_b{b}"] = init_vec(d_model, 0.2)

        if n_experts > 0:
            n_routers = max_loops if (per_loop_router or not tie_weights) else 1
            for r in range(n_routers):
                self.params[f"W_r{r}"] = init_mat(n_experts, d_model, 0.4)
                self.params[f"b_r{r}"] = init_vec(n_experts)

        # Gear Shift / Halting Head
        self.params["W_halt"] = init_mat(1, d_model, 0.3)
        self.params["b_halt"] = init_vec(1, 0.0)

        # Coda: hidden state -> class logits
        self.params["W_coda"] = init_mat(n_classes, d_model)
        self.params["b_coda"] = init_vec(n_classes)

        # Adam state
        self._m: dict[str, Any] = {k: self._zeros_like(v) for k, v in self.params.items()}
        self._v: dict[str, Any] = {k: self._zeros_like(v) for k, v in self.params.items()}
        self._step = 0

    def param_count(self) -> int:
        total = 0
        for val in self.params.values():
            if val and isinstance(val[0], list):
                total += sum(len(row) for row in val)
            else:
                total += len(val)
        return total

    def approx_bytes_fp32(self) -> int:
        return self.param_count() * 4

    def _zeros_like(self, val: Any) -> Any:
        if isinstance(val[0], list):
            return [[0.0] * len(row) for row in val]
        return [0.0] * len(val)

    def _router_key(self, lap: int) -> int:
        return lap if (self.per_loop_router or not self.tie_weights) else 0

    def _block_key(self, lap: int) -> int:
        return 0 if self.tie_weights else lap

    def forward_with_cache(
        self,
        x: list[float],
        num_loops: int | None = None,
        sparse_topk: bool = False,
    ) -> dict[str, Any]:
        loops = self.max_loops if num_loops is None else max(1, min(self.max_loops, num_loops))
        z_pre = _matvec(self.params["W_pre"], x, self.params["b_pre"])
        h0 = [math.tanh(v) for v in z_pre]

        h_states: list[list[float]] = [h0]
        lap_caches: list[dict[str, Any]] = []
        logits_per_lap: list[list[float]] = []
        halt_probs: list[float] = []

        h = h0
        for r in range(loops):
            bk = self._block_key(r)
            rk = self._router_key(r)
            h_raw = [hi + self.input_inject * h0i for hi, h0i in zip(h, h0)]
            if self.use_rmsnorm:
                h_in, norm_inv = _rmsnorm(h_raw, self.params[f"g_norm_b{bk}"])
            else:
                h_in = h_raw
                norm_inv = 0.0

            mixed = [0.0] * self.d_model
            sh_cand: list[float] = []
            sh_gate: list[float] = []
            sh_out: list[float] = []
            campfire_norm = 0.0

            if self.use_campfire:
                sh_z = _matvec(self.params[f"W_sh_b{bk}"], h_in, self.params[f"b_sh_b{bk}"])
                sh_cand = [math.tanh(v) for v in sh_z]
                sh_gz = _matvec(self.params[f"W_sh_g_b{bk}"], h_in, self.params[f"b_sh_g_b{bk}"])
                sh_gate = [_sigmoid(v) for v in sh_gz]
                sh_out = [g * c for g, c in zip(sh_gate, sh_cand)]
                campfire_norm = _l2_norm(sh_out)
                for i in range(self.d_model):
                    mixed[i] += 0.5 * sh_out[i]

            r_probs_full: list[float] = []
            route_w: list[float] = []
            e_cands: list[list[float]] = []
            e_gates: list[list[float]] = []
            e_outs: list[list[float]] = []

            if self.n_experts > 0:
                r_logits = _matvec(self.params[f"W_r{rk}"], h_in, self.params[f"b_r{rk}"])
                r_probs_full = _softmax(r_logits, temp=self.router_temp)

                if sparse_topk:
                    top_idx = sorted(range(self.n_experts), key=lambda i: -r_probs_full[i])[: self.top_k]
                    top_sum = sum(r_probs_full[i] for i in top_idx) or 1e-12
                    route_w = [r_probs_full[i] / top_sum if i in top_idx else 0.0 for i in range(self.n_experts)]
                else:
                    route_w = r_probs_full

                for e in range(self.n_experts):
                    if route_w[e] == 0.0:
                        e_cands.append([])
                        e_gates.append([])
                        e_outs.append([])
                        continue
                    cz = _matvec(self.params[f"W_e{e}_b{bk}"], h_in, self.params[f"b_e{e}_b{bk}"])
                    cand = [math.tanh(v) for v in cz]
                    gz = _matvec(self.params[f"W_g{e}_b{bk}"], h_in, self.params[f"b_g{e}_b{bk}"])
                    gate = [_sigmoid(v) for v in gz]
                    out = [g * c for g, c in zip(gate, cand)]
                    e_cands.append(cand)
                    e_gates.append(gate)
                    e_outs.append(out)
                    we = route_w[e]
                    for i in range(self.d_model):
                        mixed[i] += we * out[i]

            h_next = [h[i] + self.res_scale * mixed[i] for i in range(self.d_model)]
            halt_z = _matvec(self.params["W_halt"], h_next, self.params["b_halt"])[0]
            halt_p = _sigmoid(halt_z)
            c_logits = _matvec(self.params["W_coda"], h_next, self.params["b_coda"])

            h_states.append(h_next)
            halt_probs.append(halt_p)
            logits_per_lap.append(c_logits)
            lap_caches.append(
                {
                    "bk": bk,
                    "rk": rk,
                    "h_raw": h_raw,
                    "norm_inv": norm_inv,
                    "h_in": h_in,
                    "r_probs": r_probs_full,
                    "route_w": route_w,
                    "sh_cand": sh_cand,
                    "sh_gate": sh_gate,
                    "campfire_norm": campfire_norm,
                    "e_cands": e_cands,
                    "e_gates": e_gates,
                    "e_outs": e_outs,
                    "halt_p": halt_p,
                    "c_logits": c_logits,
                }
            )
            h = h_next

        return {
            "x": x,
            "h0": h0,
            "h_states": h_states,
            "lap_caches": lap_caches,
            "logits_per_lap": logits_per_lap,
            "halt_probs": halt_probs,
        }

    def loss_and_grads(
        self,
        ex: Example,
        grads: dict[str, Any] | None = None,
        balance_target: list[float] | None = None,
        batch_avg_routes: list[list[float]] | None = None,
    ) -> tuple[float, dict[str, Any], list[list[float]]]:
        """Compute exact analytical loss & accumulate gradients (zero oracle tier/lap labels).

        When `batch_avg_routes` (`[loops][n_experts]`) is provided by `fit()`, load balancing
        penalizes the mini-batch average routing share rather than each example individually,
        allowing individual queries to specialize strongly into huts.

        Returns `(loss, grads, router_probs_per_lap)`.
        """
        if grads is None:
            grads = {k: self._zeros_like(v) for k, v in self.params.items()}

        cache = self.forward_with_cache(ex.x, num_loops=self.max_loops, sparse_topk=False)
        d = self.d_model
        loops = len(cache["lap_caches"])
        total_loss = 0.0

        # Precompute per-lap class probabilities (exact grad flows through uncertainty gate).
        lap_cls_probs = [_softmax(lc["c_logits"]) for lc in cache["lap_caches"]]
        dr_probs_extra: list[list[float]] = [[0.0] * self.n_experts for _ in range(loops)]
        d_logits_extra: list[list[float]] = [[0.0] * self.n_classes for _ in range(loops)]

        # Uncertainty-gated router diversity (NO oracle `ex.tier` check!):
        # Encourages lap r to visit a different hut when lap r-1 isn't yet confident.
        if self.n_experts > 1 and (self.per_loop_router or not self.tie_weights) and self.diversity_weight > 0.0:
            for r in range(1, loops):
                prev_cls = lap_cls_probs[r - 1]
                max_k = max(range(self.n_classes), key=lambda k: prev_cls[k])
                p_max = prev_cls[max_k]
                uncertainty = 1.0 - p_max
                eff_w = self.diversity_weight * (0.3 + 0.7 * uncertainty)
                p_prev = cache["lap_caches"][r - 1]["r_probs"]
                p_curr = cache["lap_caches"][r]["r_probs"]
                overlap = _dot(p_prev, p_curr)
                total_loss += eff_w * overlap
                for e in range(self.n_experts):
                    dr_probs_extra[r - 1][e] += eff_w * p_curr[e]
                    dr_probs_extra[r][e] += eff_w * p_prev[e]
                # Exact gradient of eff_w * overlap wrt prev_cls logits via max probability p_max.
                d_pmax = -0.7 * self.diversity_weight * overlap
                for k in range(self.n_classes):
                    d_logits_extra[r - 1][k] += d_pmax * p_max * ((1.0 if k == max_k else 0.0) - prev_cls[k])

        # Switch-Transformer style load balancing toward uniform expert utilization (1/n_experts).
        if self.n_experts > 1 and self.load_balance_weight > 0.0:
            target = balance_target if balance_target is not None else [1.0 / self.n_experts] * self.n_experts
            for r in range(loops):
                if batch_avg_routes is not None:
                    p_ref = batch_avg_routes[r]
                    for e in range(self.n_experts):
                        diff = p_ref[e] - target[e]
                        total_loss += 0.5 * self.load_balance_weight * diff * diff
                        dr_probs_extra[r][e] += self.load_balance_weight * diff
                else:
                    p = cache["lap_caches"][r]["r_probs"]
                    for e in range(self.n_experts):
                        diff = p[e] - target[e]
                        total_loss += 0.5 * self.load_balance_weight * diff * diff
                        dr_probs_extra[r][e] += self.load_balance_weight * diff

        dh_next = [0.0] * d
        dh0_acc = [0.0] * d

        for r in range(loops - 1, -1, -1):
            lc = cache["lap_caches"][r]
            bk = lc["bk"]
            rk = lc["rk"]
            h_next = cache["h_states"][r + 1]
            h_in = lc["h_in"]

            # Weight later laps more heavily so the model refines representations progressively.
            ce_w = 1.0 if r == loops - 1 else (0.35 + 0.15 * r)
            probs = lap_cls_probs[r]
            total_loss += ce_w * (-math.log(max(probs[ex.label], 1e-12)))
            d_logits = [
                ce_w * (probs[k] - (1.0 if k == ex.label else 0.0)) + d_logits_extra[r][k]
                for k in range(self.n_classes)
            ]

            for k in range(self.n_classes):
                dk = d_logits[k]
                grads["b_coda"][k] += dk
                row_g = grads["W_coda"][k]
                row_w = self.params["W_coda"][k]
                for i in range(d):
                    row_g[i] += dk * h_next[i]
                    dh_next[i] += dk * row_w[i]

            # Self-supervised halting target (NO oracle `target_lap`!):
            # Learn to exit when THIS lap is already right and confident.
            pred_k = max(range(self.n_classes), key=lambda k: probs[k])
            halt_target = 1.0 if (pred_k == ex.label and probs[pred_k] >= self.halt_conf_target) else 0.0
            hp = max(1e-7, min(1.0 - 1e-7, lc["halt_p"]))
            halt_w = 0.4
            total_loss += halt_w * (-(halt_target * math.log(hp) + (1.0 - halt_target) * math.log(1.0 - hp)))
            d_halt_z = halt_w * (hp - halt_target)
            grads["b_halt"][0] += d_halt_z
            for i in range(d):
                grads["W_halt"][0][i] += d_halt_z * h_next[i]
                dh_next[i] += d_halt_z * self.params["W_halt"][0][i]

            d_mixed = [self.res_scale * g for g in dh_next]
            dh_in = [0.0] * d

            if self.use_campfire:
                sh_cand = lc["sh_cand"]
                sh_gate = lc["sh_gate"]
                w_sh = self.params[f"W_sh_b{bk}"]
                w_sh_g = self.params[f"W_sh_g_b{bk}"]
                g_sh = grads[f"W_sh_b{bk}"]
                g_sh_g = grads[f"W_sh_g_b{bk}"]
                gb_sh = grads[f"b_sh_b{bk}"]
                gb_sh_g = grads[f"b_sh_g_b{bk}"]
                for i in range(d):
                    d_sh_out = 0.5 * d_mixed[i]
                    d_cz = d_sh_out * sh_gate[i] * (1.0 - sh_cand[i] * sh_cand[i])
                    d_gz = d_sh_out * sh_cand[i] * sh_gate[i] * (1.0 - sh_gate[i])
                    gb_sh[i] += d_cz
                    gb_sh_g[i] += d_gz
                    wc_row = w_sh[i]
                    wg_row = w_sh_g[i]
                    gc_row = g_sh[i]
                    gg_row = g_sh_g[i]
                    for j in range(d):
                        hj = h_in[j]
                        gc_row[j] += d_cz * hj
                        gg_row[j] += d_gz * hj
                        dh_in[j] += d_cz * wc_row[j] + d_gz * wg_row[j]

            if self.n_experts > 0:
                r_probs = lc["r_probs"]
                dr_probs = list(dr_probs_extra[r])
                for e in range(self.n_experts):
                    we = r_probs[e]
                    e_out = lc["e_outs"][e]
                    e_cand = lc["e_cands"][e]
                    e_gate = lc["e_gates"][e]
                    dr_probs[e] += _dot(d_mixed, e_out)

                    w_e_mat = self.params[f"W_e{e}_b{bk}"]
                    w_g_mat = self.params[f"W_g{e}_b{bk}"]
                    g_e_mat = grads[f"W_e{e}_b{bk}"]
                    g_g_mat = grads[f"W_g{e}_b{bk}"]
                    g_eb = grads[f"b_e{e}_b{bk}"]
                    g_gb = grads[f"b_g{e}_b{bk}"]
                    for i in range(d):
                        d_eo = we * d_mixed[i]
                        ci = e_cand[i]
                        gi = e_gate[i]
                        d_cz = d_eo * gi * (1.0 - ci * ci)
                        d_gz = d_eo * ci * gi * (1.0 - gi)
                        g_eb[i] += d_cz
                        g_gb[i] += d_gz
                        wc_row = w_e_mat[i]
                        wg_row = w_g_mat[i]
                        gc_row = g_e_mat[i]
                        gg_row = g_g_mat[i]
                        for j in range(d):
                            hj = h_in[j]
                            gc_row[j] += d_cz * hj
                            gg_row[j] += d_gz * hj
                            dh_in[j] += d_cz * wc_row[j] + d_gz * wg_row[j]

                # Temperature-scaled softmax backward: d_logit_e = (1/T) * p_e * (dr_e - sum p_k dr_k)
                inv_t = 1.0 / max(self.router_temp, 1e-4)
                dot_p_dr = _dot(r_probs, dr_probs)
                w_r = self.params[f"W_r{rk}"]
                g_r = grads[f"W_r{rk}"]
                g_rb = grads[f"b_r{rk}"]
                for e in range(self.n_experts):
                    d_rz = inv_t * r_probs[e] * (dr_probs[e] - dot_p_dr)
                    g_rb[e] += d_rz
                    row_w = w_r[e]
                    row_g = g_r[e]
                    for j in range(d):
                        row_g[j] += d_rz * h_in[j]
                        dh_in[j] += d_rz * row_w[j]

            if self.use_rmsnorm:
                h_raw = lc["h_raw"]
                inv = lc["norm_inv"]
                gn = self.params[f"g_norm_b{bk}"]
                gg = grads[f"g_norm_b{bk}"]
                for i in range(d):
                    gg[i] += dh_in[i] * h_raw[i] * inv
                dot_gh = sum(dh_in[i] * gn[i] * h_raw[i] for i in range(d))
                c = inv * inv * inv / max(1, d)
                dh_raw = [dh_in[i] * gn[i] * inv - h_raw[i] * dot_gh * c for i in range(d)]
            else:
                dh_raw = dh_in

            for j in range(d):
                dh_next[j] = dh_next[j] + dh_raw[j]
                dh0_acc[j] += self.input_inject * dh_raw[j]

        dh0 = [dh_next[i] + dh0_acc[i] for i in range(d)]
        h0 = cache["h0"]
        x = cache["x"]
        for i in range(d):
            dz = dh0[i] * (1.0 - h0[i] * h0[i])
            grads["b_pre"][i] += dz
            row_g = grads["W_pre"][i]
            for j in range(self.d_in):
                row_g[j] += dz * x[j]

        return total_loss, grads, [lc["r_probs"] for lc in cache["lap_caches"]]

    def _adam_step(
        self,
        grads: dict[str, Any],
        batch_size: int,
        lr: float,
        clip_norm: float | None = 5.0,
        weight_decay: float = 0.0,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
    ) -> None:
        self._step += 1
        b1_corr = 1.0 - beta1 ** self._step
        b2_corr = 1.0 - beta2 ** self._step
        inv_b = 1.0 / max(1, batch_size)

        clip_scale = 1.0
        if clip_norm is not None and clip_norm > 0.0:
            sq = 0.0
            for g in grads.values():
                if isinstance(g[0], list):
                    for row in g:
                        for v in row:
                            sv = v * inv_b
                            sq += sv * sv
                else:
                    for v in g:
                        sv = v * inv_b
                        sq += sv * sv
            norm = math.sqrt(sq)
            if norm > clip_norm:
                clip_scale = clip_norm / (norm + 1e-12)

        eff_scale = inv_b * clip_scale
        wd_factor = 1.0 - lr * weight_decay if weight_decay > 0.0 else 1.0
        for k, param in self.params.items():
            g = grads[k]
            m = self._m[k]
            v = self._v[k]
            if isinstance(param[0], list):
                for i in range(len(param)):
                    pi, gi, mi, vi = param[i], g[i], m[i], v[i]
                    for j in range(len(pi)):
                        gij = gi[j] * eff_scale
                        mi[j] = beta1 * mi[j] + (1.0 - beta1) * gij
                        vi[j] = beta2 * vi[j] + (1.0 - beta2) * (gij * gij)
                        m_hat = mi[j] / b1_corr
                        v_hat = vi[j] / b2_corr
                        pi[j] = pi[j] * wd_factor - lr * m_hat / (math.sqrt(v_hat) + eps)
            else:
                for i in range(len(param)):
                    gi = g[i] * eff_scale
                    m[i] = beta1 * m[i] + (1.0 - beta1) * gi
                    v[i] = beta2 * v[i] + (1.0 - beta2) * (gi * gi)
                    m_hat = m[i] / b1_corr
                    v_hat = v[i] / b2_corr
                    param[i] -= lr * m_hat / (math.sqrt(v_hat) + eps)

    def fit(
        self,
        train_data: list[Example],
        epochs: int = 28,
        batch_size: int = 16,
        lr: float = 0.032,
        clip_norm: float | None = 5.0,
        weight_decay: float = 0.0,
        cosine_lr: bool = False,
        batch_balance: bool = False,
        seed: int = 123,
    ) -> list[float]:
        """Train with mini-batch Adam/AdamW, optional cosine LR, and batch-level Switch load balancing."""
        rng = random.Random(seed)
        history: list[float] = []
        data = list(train_data)
        for ep in range(epochs):
            rng.shuffle(data)
            if cosine_lr and epochs > 1:
                cur_lr = lr * (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * ep / epochs)))
            else:
                cur_lr = lr
            epoch_loss = 0.0
            for start in range(0, len(data), batch_size):
                batch = data[start : start + batch_size]
                batch_avg_routes: list[list[float]] | None = None
                if batch_balance and self.n_experts > 1 and self.load_balance_weight > 0.0:
                    acc = [[0.0] * self.n_experts for _ in range(self.max_loops)]
                    for ex in batch:
                        c = self.forward_with_cache(ex.x, num_loops=self.max_loops, sparse_topk=False)
                        for r, lc in enumerate(c["lap_caches"]):
                            for e, pe in enumerate(lc["r_probs"]):
                                acc[r][e] += pe
                    inv_bs = 1.0 / max(1, len(batch))
                    batch_avg_routes = [[v * inv_bs for v in row] for row in acc]

                grads = {k: self._zeros_like(v) for k, v in self.params.items()}
                for ex in batch:
                    loss, grads, _ = self.loss_and_grads(ex, grads, batch_avg_routes=batch_avg_routes)
                    epoch_loss += loss
                self._adam_step(
                    grads,
                    len(batch),
                    lr=cur_lr,
                    clip_norm=clip_norm,
                    weight_decay=weight_decay,
                )
            history.append(epoch_loss / max(1, len(data)))
        return history

    def infer(
        self,
        x: list[float],
        query_name: str = "query",
        true_label: int | None = None,
        halt_threshold: float = 0.65,
        forced_loops: int | None = None,
        sparse_topk: bool = True,
    ) -> InferenceTrace:
        """Run inference with sparse top-k huts and optional self-halting early exit."""
        max_run = self.max_loops if forced_loops is None else max(1, min(self.max_loops, forced_loops))
        cache = self.forward_with_cache(x, num_loops=max_run, sparse_topk=sparse_topk)

        chosen_lap = max_run
        lap_routes: list[list[tuple[str, float]]] = []
        lap_gates: list[dict[str, float]] = []
        lap_halt_probs: list[float] = []
        lap_campfire_norm: list[float] = []
        latent_delta_norms: list[float] = []

        lap1_probs = _softmax(cache["logits_per_lap"][0])
        lap1_conf = round(max(lap1_probs), 4)
        lap1_ent = round(_entropy(lap1_probs), 4)

        for r in range(max_run):
            lc = cache["lap_caches"][r]
            h_prev = cache["h_states"][r]
            h_curr = cache["h_states"][r + 1]
            delta = [hc - hp for hc, hp in zip(h_curr, h_prev)]
            latent_delta_norms.append(round(_l2_norm(delta), 3))

            rw = lc["route_w"]
            active = sorted(
                [(HUT_NAMES[e], round(rw[e], 3)) for e in range(self.n_experts) if rw[e] > 0.0],
                key=lambda pair: -pair[1],
            )
            lap_routes.append(active)
            gate_summary: dict[str, float] = {}
            for e in range(self.n_experts):
                if lc["e_gates"][e]:
                    gate_summary[HUT_NAMES[e]] = round(sum(lc["e_gates"][e]) / len(lc["e_gates"][e]), 3)
            lap_gates.append(gate_summary)
            lap_campfire_norm.append(round(lc["campfire_norm"], 3))
            hp = lc["halt_p"]
            lap_halt_probs.append(round(hp, 3))
            if forced_loops is None and hp >= halt_threshold:
                chosen_lap = r + 1
                break

        final_logits = cache["logits_per_lap"][chosen_lap - 1]
        probs = _softmax(final_logits)
        pred = max(range(self.n_classes), key=lambda k: probs[k])
        pred_name = CLASS_NAMES[pred] if (self.n_classes == len(CLASS_NAMES)) else f"node_{pred}"

        switched = False
        if len(lap_routes) >= 2 and lap_routes[0] and lap_routes[1]:
            switched = lap_routes[0][0][0] != lap_routes[1][0][0]

        return InferenceTrace(
            query_name=query_name,
            predicted_label=pred,
            predicted_class=pred_name,
            true_label=true_label,
            correct=(pred == true_label) if true_label is not None else None,
            confidence=round(probs[pred], 4),
            laps_used=chosen_lap,
            lap1_confidence=lap1_conf,
            lap1_entropy=lap1_ent,
            lap_routes=lap_routes,
            lap_gates=lap_gates,
            lap_halt_probs=lap_halt_probs,
            lap_campfire_norm=lap_campfire_norm,
            latent_delta_norms=latent_delta_norms,
            switched_expert_between_laps=switched,
        )

    def evaluate(
        self,
        dataset: list[Example],
        halt_threshold: float = 0.65,
        forced_loops: int | None = None,
        sparse_topk: bool = True,
    ) -> dict[str, Any]:
        """Compute accuracy, avg laps, hut usage balance, and cross-hut switch rate."""
        total = len(dataset)
        correct = 0
        total_laps = 0
        switch_eligible = 0
        switched = 0
        by_tier: dict[int, list[tuple[bool, int]]] = {}
        hut_counts = {name: 0 for name in HUT_NAMES}

        for ex in dataset:
            tr = self.infer(
                ex.x,
                query_name=ex.name,
                true_label=ex.label,
                halt_threshold=halt_threshold,
                forced_loops=forced_loops,
                sparse_topk=sparse_topk,
            )
            ok = bool(tr.correct)
            correct += int(ok)
            total_laps += tr.laps_used
            by_tier.setdefault(ex.tier, []).append((ok, tr.laps_used))
            for route in tr.lap_routes:
                if route:
                    hut_counts[route[0][0]] += 1
            if tr.laps_used >= 2 and self.n_experts > 1:
                switch_eligible += 1
                switched += int(tr.switched_expert_between_laps)

        tier_summary = {
            str(t): {
                "accuracy": round(sum(1 for ok, _ in vals if ok) / len(vals), 4),
                "avg_laps": round(sum(lp for _, lp in vals) / len(vals), 3),
                "count": len(vals),
            }
            for t, vals in sorted(by_tier.items())
        }

        total_picks = sum(hut_counts.values()) or 1
        hut_share = {k: round(v / total_picks, 3) for k, v in hut_counts.items()}

        return {
            "params": self.param_count(),
            "approx_kb_fp32": round(self.approx_bytes_fp32() / 1024, 2),
            "accuracy": round(correct / max(1, total), 4),
            "avg_laps": round(total_laps / max(1, total), 3),
            "cross_hut_switch_rate": round(switched / max(1, switch_eligible), 4),
            "switch_eligible": switch_eligible,
            "hut_share": hut_share,
            "by_tier": tier_summary,
        }

    def save_json(self, path: str) -> None:
        """Persist model hyperparameters and weights to a versioned JSON checkpoint."""
        import json
        from pathlib import Path

        payload = {
            "schema_version": 4,
            "model_type": "VillageLoopedMoE",
            "config": {
                "d_in": self.d_in,
                "d_model": self.d_model,
                "n_experts": self.n_experts,
                "n_classes": self.n_classes,
                "max_loops": self.max_loops,
                "top_k": self.top_k,
                "per_loop_router": self.per_loop_router,
                "tie_weights": self.tie_weights,
                "use_campfire": self.use_campfire,
                "use_rmsnorm": self.use_rmsnorm,
                "diversity_weight": self.diversity_weight,
                "load_balance_weight": self.load_balance_weight,
                "halt_conf_target": self.halt_conf_target,
                "router_temp": self.router_temp,
                "res_scale": self.res_scale,
                "input_inject": self.input_inject,
            },
            "params": self.params,
        }
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(payload), encoding="utf-8")

    @classmethod
    def load_json(cls, path: str) -> "VillageLoopedMoE":
        """Load a model checkpoint saved by `save_json` (compatible with v3 and v4 schemas)."""
        import json
        from pathlib import Path

        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        cfg = dict(payload["config"])
        cfg.setdefault("use_rmsnorm", False)
        model = cls(**cfg)
        if set(payload["params"].keys()) != set(model.params.keys()):
            missing = sorted(set(model.params.keys()) - set(payload["params"].keys()))
            extra = sorted(set(payload["params"].keys()) - set(model.params.keys()))
            raise ValueError(f"Checkpoint parameter mismatch (missing={missing}, extra={extra})")
        model.params = payload["params"]
        return model
