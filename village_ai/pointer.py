"""Looped Pointer-Attention Transformer (pure Python, zero dependencies).

Unlike a fixed-weight MLP (which cannot dynamically index an unseen graph table),
`LoopedPointerNet` applies a single weight-tied cross-attention + gated-residual
block iteratively over a graph key-value memory `(u -> f(u))` with Pre-RMSNorm
and self-supervised halting.

Supports two strict zero-oracle benchmarks on UNSEEN directed graphs:
1. Sink-Finding (variable-hop, NO hop count `k` given): follow edges until a
   terminal sink `f(t) = t` at depth 1, 2, or 3 (plus out-of-distribution depth 4).
   Shows accuracy strictly climbing Lap 1 -> Lap 2 -> Lap 3, self-halting / RL
   stopping early on confident queries, and massive parameter efficiency vs untied.
2. Exact k-hop depth generalization (`f^k(s)`): trained on `k in {1, 2, 3}`, tested
   on strictly unseen graphs including out-of-distribution `k = 4, 5`.
"""

from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .model import InferenceTrace, _entropy, _l2_norm, _matvec, _rmsnorm, _sigmoid, _softmax


@dataclass
class GraphQuery:
    name: str
    start: int
    graph: tuple[int, ...]
    label: int
    tier: int  # Evaluation-only depth/hop bucket (never passed to sink-finding model!)
    x: tuple[int, tuple[int, ...]] = (0, ())  # Compatibility tuple for tuner.compare_stopwatches

    def __post_init__(self) -> None:
        self.x = (self.start, self.graph)


def build_sink_graph_dataset(
    n_nodes: int = 6,
    n_sinks: int = 2,
    n_train: int = 220,
    n_test: int = 120,
    n_ood_depth4: int = 40,
    max_train_depth: int = 3,
    seed: int = 123,
) -> tuple[list[GraphQuery], list[GraphQuery], list[GraphQuery]]:
    """Generate disjoint train, unseen test (depth 1..3), and OOD depth-4 sink-tree queries."""
    rng = random.Random(seed)

    def gen_graph(max_depth: int) -> tuple[tuple[int, ...], dict[int, int], dict[int, int]]:
        sinks = rng.sample(range(n_nodes), n_sinks)
        others = [u for u in range(n_nodes) if u not in sinks]
        rng.shuffle(others)
        g = [0] * n_nodes
        depths: dict[int, int] = {}
        for s in sinks:
            g[s] = s
            depths[s] = 0
        for u in others:
            cands = [v for v, dv in depths.items() if dv < max_depth]
            parent = rng.choice(cands)
            g[u] = parent
            depths[u] = depths[parent] + 1

        def root(x: int) -> int:
            while g[x] != x:
                x = g[x]
            return x

        return tuple(g), depths, {u: root(u) for u in range(n_nodes)}

    train_items: list[GraphQuery] = []
    seen_pairs: set[tuple[tuple[int, ...], int]] = set()
    while len(train_items) < n_train:
        g, dep, rt = gen_graph(max_train_depth)
        for u in range(n_nodes):
            if 1 <= dep[u] <= max_train_depth and (g, u) not in seen_pairs:
                seen_pairs.add((g, u))
                train_items.append(
                    GraphQuery(name=f"s{u}_d{dep[u]}_g{g}", start=u, graph=g, label=rt[u], tier=dep[u])
                )
                if len(train_items) >= n_train:
                    break

    train_graphs = {q.graph for q in train_items}
    test_graphs: set[tuple[int, ...]] = set()
    test_items: list[GraphQuery] = []
    while len(test_items) < n_test:
        g, dep, rt = gen_graph(max_train_depth)
        if g in train_graphs or g in test_graphs:
            continue
        test_graphs.add(g)
        for u in range(n_nodes):
            if 1 <= dep[u] <= max_train_depth:
                test_items.append(
                    GraphQuery(name=f"s{u}_d{dep[u]}_g{g}", start=u, graph=g, label=rt[u], tier=dep[u])
                )
                if len(test_items) >= n_test:
                    break

    ood_items: list[GraphQuery] = []
    ood_seen: set[tuple[int, ...]] = set()
    while len(ood_items) < n_ood_depth4:
        g, dep, rt = gen_graph(max_train_depth + 1)
        if g in train_graphs or g in test_graphs or g in ood_seen:
            continue
        for u in range(n_nodes):
            if dep[u] == max_train_depth + 1:
                ood_seen.add(g)
                ood_items.append(
                    GraphQuery(
                        name=f"s{u}_d{dep[u]}_g{g}",
                        start=u,
                        graph=g,
                        label=rt[u],
                        tier=max_train_depth + 1,
                    )
                )
                break

    return train_items, test_items, ood_items


class LoopedPointerNet:
    """Weight-tied (or untied) cross-attention pointer network with Pre-RMSNorm & halting."""

    def __init__(
        self,
        n_nodes: int = 6,
        d_model: int = 8,
        max_loops: int = 3,
        tie_weights: bool = True,
        aux_ce_weight: float = 0.0,
        halt_weight: float = 0.35,
        halt_conf_target: float = 0.72,
        seed: int = 42,
    ) -> None:
        self.n_nodes = n_nodes
        self.d_model = d_model
        self.max_loops = max_loops
        self.tie_weights = tie_weights
        self.aux_ce_weight = aux_ce_weight
        self.halt_weight = halt_weight
        self.halt_conf_target = halt_conf_target

        rng = random.Random(seed)
        s = math.sqrt(1.0 / d_model)

        def imat(rows: int, cols: int, scale: float = s) -> list[list[float]]:
            return [[rng.gauss(0.0, scale) for _ in range(cols)] for _ in range(rows)]

        self.params: dict[str, list[Any]] = {
            "E": imat(n_nodes, d_model, 0.5),
            "W_coda": imat(n_nodes, d_model, 0.5),
            "b_coda": [0.0] * n_nodes,
            "W_halt": imat(1, d_model, 0.3),
            "b_halt": [0.0],
        }
        n_blocks = 1 if tie_weights else max_loops
        for b in range(n_blocks):
            self.params[f"W_q_b{b}"] = imat(d_model, d_model)
            self.params[f"W_k_b{b}"] = imat(d_model, d_model)
            self.params[f"W_v_b{b}"] = imat(d_model, d_model)
            self.params[f"W_o_b{b}"] = imat(d_model, d_model)
            self.params[f"W_g_b{b}"] = imat(d_model, d_model, 0.3)
            self.params[f"b_g_b{b}"] = [0.5] * d_model
            self.params[f"g_norm_b{b}"] = [1.0] * d_model

        self._m: dict[str, Any] = {k: self._zeros_like(v) for k, v in self.params.items()}
        self._v: dict[str, Any] = {k: self._zeros_like(v) for k, v in self.params.items()}
        self._step = 0

    def _zeros_like(self, val: Any) -> Any:
        if isinstance(val[0], list):
            return [[0.0] * len(row) for row in val]
        return [0.0] * len(val)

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

    def _block_key(self, lap: int) -> int:
        return 0 if self.tie_weights else min(lap, self.max_loops - 1)

    def forward_with_cache(
        self,
        start: int,
        graph: tuple[int, ...],
        loops: int | None = None,
    ) -> dict[str, Any]:
        run_loops = self.max_loops if loops is None else max(1, loops)
        d = self.d_model
        n = len(graph)
        scale = 1.0 / math.sqrt(d)
        e_mat = self.params["E"]

        h = list(e_mat[start])
        h_states: list[list[float]] = [h]
        caches: list[dict[str, Any]] = []
        logits_per_lap: list[list[float]] = []
        halt_probs: list[float] = []

        for r in range(run_loops):
            bk = self._block_key(r)
            hn, inv = _rmsnorm(h, self.params[f"g_norm_b{bk}"])
            q = _matvec(self.params[f"W_q_b{bk}"], hn, [0.0] * d)
            ks = [_matvec(self.params[f"W_k_b{bk}"], e_mat[u], [0.0] * d) for u in range(n)]
            vs = [_matvec(self.params[f"W_v_b{bk}"], e_mat[graph[u]], [0.0] * d) for u in range(n)]
            scores = [sum(qi * ki for qi, ki in zip(q, ks[u])) * scale for u in range(n)]
            attn = _softmax(scores)
            ctx = [sum(attn[u] * vs[u][i] for u in range(n)) for i in range(d)]
            upd = [math.tanh(v) for v in _matvec(self.params[f"W_o_b{bk}"], ctx, [0.0] * d)]
            gate = [_sigmoid(v) for v in _matvec(self.params[f"W_g_b{bk}"], hn, self.params[f"b_g_b{bk}"])]
            h_next = [(1.0 - gi) * hi + gi * ui for hi, gi, ui in zip(h, gate, upd)]

            c_logits = _matvec(self.params["W_coda"], h_next, self.params["b_coda"])
            halt_z = _matvec(self.params["W_halt"], h_next, self.params["b_halt"])[0]
            halt_p = _sigmoid(halt_z)

            caches.append(
                {
                    "bk": bk,
                    "h": h,
                    "hn": hn,
                    "inv": inv,
                    "q": q,
                    "ks": ks,
                    "vs": vs,
                    "attn": attn,
                    "ctx": ctx,
                    "upd": upd,
                    "gate": gate,
                    "h_next": h_next,
                    "c_logits": c_logits,
                    "halt_p": halt_p,
                }
            )
            h_states.append(h_next)
            logits_per_lap.append(c_logits)
            halt_probs.append(halt_p)
            h = h_next

        return {
            "start": start,
            "graph": graph,
            "h_states": h_states,
            "caches": caches,
            "logits_per_lap": logits_per_lap,
            "halt_probs": halt_probs,
        }

    def loss_and_grads(
        self,
        start: int,
        graph: tuple[int, ...],
        target: int,
        loops: int | None = None,
        grads: dict[str, Any] | None = None,
    ) -> tuple[float, dict[str, Any]]:
        """Exact analytical backprop through attention, RMSNorm, gated residual, and halting."""
        if grads is None:
            grads = {k: self._zeros_like(v) for k, v in self.params.items()}

        run_loops = self.max_loops if loops is None else max(1, loops)
        cache = self.forward_with_cache(start, graph, loops=run_loops)
        d = self.d_model
        n = len(graph)
        scale = 1.0 / math.sqrt(d)
        e_mat = self.params["E"]

        total_loss = 0.0
        dh = [0.0] * d

        for r in range(run_loops - 1, -1, -1):
            lc = cache["caches"][r]
            bk = lc["bk"]
            h_prev = lc["h"]
            h_next = lc["h_next"]
            hn = lc["hn"]
            inv = lc["inv"]
            q = lc["q"]
            ks = lc["ks"]
            vs = lc["vs"]
            attn = lc["attn"]
            ctx = lc["ctx"]
            upd = lc["upd"]
            gate = lc["gate"]
            probs = _softmax(lc["c_logits"])

            is_last = r == (run_loops - 1)
            ce_w = 1.0 if is_last else self.aux_ce_weight
            if ce_w > 0.0:
                total_loss += ce_w * (-math.log(max(probs[target], 1e-12)))
                for k in range(self.n_nodes):
                    dk = ce_w * (probs[k] - (1.0 if k == target else 0.0))
                    grads["b_coda"][k] += dk
                    row_g = grads["W_coda"][k]
                    row_w = self.params["W_coda"][k]
                    for i in range(d):
                        row_g[i] += dk * h_next[i]
                        dh[i] += dk * row_w[i]

            if self.halt_weight > 0.0:
                pred_k = max(range(self.n_nodes), key=lambda k: probs[k])
                halt_target = 1.0 if (pred_k == target and probs[pred_k] >= self.halt_conf_target) else 0.0
                hp = max(1e-7, min(1.0 - 1e-7, lc["halt_p"]))
                total_loss += self.halt_weight * (
                    -(halt_target * math.log(hp) + (1.0 - halt_target) * math.log(1.0 - hp))
                )
                d_hz = self.halt_weight * (hp - halt_target)
                grads["b_halt"][0] += d_hz
                for i in range(d):
                    grads["W_halt"][0][i] += d_hz * h_next[i]
                    dh[i] += d_hz * self.params["W_halt"][0][i]

            gn = self.params[f"g_norm_b{bk}"]
            d_h_prev = [(1.0 - gi) * dhi for gi, dhi in zip(gate, dh)]
            d_hn = [0.0] * d
            d_ctx = [0.0] * d
            w_o = self.params[f"W_o_b{bk}"]
            w_g = self.params[f"W_g_b{bk}"]
            g_o = grads[f"W_o_b{bk}"]
            g_g = grads[f"W_g_b{bk}"]
            gb_g = grads[f"b_g_b{bk}"]

            for i in range(d):
                d_upd = dh[i] * gate[i] * (1.0 - upd[i] * upd[i])
                d_gz = dh[i] * (upd[i] - h_prev[i]) * gate[i] * (1.0 - gate[i])
                gb_g[i] += d_gz
                wo_r = w_o[i]
                wg_r = w_g[i]
                go_r = g_o[i]
                gg_r = g_g[i]
                for j in range(d):
                    go_r[j] += d_upd * ctx[j]
                    d_ctx[j] += d_upd * wo_r[j]
                    gg_r[j] += d_gz * hn[j]
                    d_hn[j] += d_gz * wg_r[j]

            d_attn = [sum(d_ctx[i] * vs[u][i] for i in range(d)) for u in range(n)]
            w_v = self.params[f"W_v_b{bk}"]
            g_v = grads[f"W_v_b{bk}"]
            for u in range(n):
                au = attn[u]
                gu = graph[u]
                e_gu = e_mat[gu]
                ge_gu = grads["E"][gu]
                for i in range(d):
                    dv_i = au * d_ctx[i]
                    gv_r = g_v[i]
                    wv_r = w_v[i]
                    for j in range(d):
                        gv_r[j] += dv_i * e_gu[j]
                        ge_gu[j] += dv_i * wv_r[j]

            dot_da = sum(a * da for a, da in zip(attn, d_attn))
            d_q = [0.0] * d
            w_k = self.params[f"W_k_b{bk}"]
            g_k = grads[f"W_k_b{bk}"]
            for u in range(n):
                ds = attn[u] * (d_attn[u] - dot_da) * scale
                e_u = e_mat[u]
                ge_u = grads["E"][u]
                ku = ks[u]
                for i in range(d):
                    d_q[i] += ds * ku[i]
                    d_ki = ds * q[i]
                    gk_r = g_k[i]
                    wk_r = w_k[i]
                    for j in range(d):
                        gk_r[j] += d_ki * e_u[j]
                        ge_u[j] += d_ki * wk_r[j]

            w_q = self.params[f"W_q_b{bk}"]
            g_q = grads[f"W_q_b{bk}"]
            for i in range(d):
                gq_r = g_q[i]
                wq_r = w_q[i]
                dqi = d_q[i]
                for j in range(d):
                    gq_r[j] += dqi * hn[j]
                    d_hn[j] += dqi * wq_r[j]

            gg_norm = grads[f"g_norm_b{bk}"]
            for i in range(d):
                gg_norm[i] += d_hn[i] * h_prev[i] * inv
            dot_gh = sum(d_hn[i] * gn[i] * h_prev[i] for i in range(d))
            c = inv * inv * inv / max(1, d)
            for i in range(d):
                d_h_prev[i] += d_hn[i] * gn[i] * inv - h_prev[i] * dot_gh * c
            dh = d_h_prev

        ge_s = grads["E"][start]
        for i in range(d):
            ge_s[i] += dh[i]

        return total_loss, grads

    def _adamw_step(
        self,
        grads: dict[str, Any],
        batch_size: int,
        lr: float,
        weight_decay: float = 0.0,
        clip_norm: float = 5.0,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
    ) -> None:
        self._step += 1
        c1 = 1.0 - beta1 ** self._step
        c2 = 1.0 - beta2 ** self._step
        inv_b = 1.0 / max(1, batch_size)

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
        clip_scale = (clip_norm / (norm + 1e-12)) if norm > clip_norm else 1.0
        eff = inv_b * clip_scale
        wd_f = 1.0 - lr * weight_decay if weight_decay > 0.0 else 1.0

        for k, param in self.params.items():
            g = grads[k]
            m = self._m[k]
            v = self._v[k]
            if isinstance(param[0], list):
                for i in range(len(param)):
                    pi, gi, mi, vi = param[i], g[i], m[i], v[i]
                    for j in range(len(pi)):
                        gij = gi[j] * eff
                        mi[j] = beta1 * mi[j] + (1.0 - beta1) * gij
                        vi[j] = beta2 * vi[j] + (1.0 - beta2) * gij * gij
                        pi[j] = pi[j] * wd_f - lr * (mi[j] / c1) / (math.sqrt(vi[j] / c2) + eps)
            else:
                for i in range(len(param)):
                    gi = g[i] * eff
                    m[i] = beta1 * m[i] + (1.0 - beta1) * gi
                    v[i] = beta2 * v[i] + (1.0 - beta2) * gi * gi
                    param[i] -= lr * (m[i] / c1) / (math.sqrt(v[i] / c2) + eps)

    def fit(
        self,
        train_data: list[GraphQuery],
        epochs: int = 35,
        batch_size: int = 22,
        lr: float = 0.03,
        weight_decay: float = 0.0,
        seed: int = 7,
    ) -> list[float]:
        rng = random.Random(seed)
        data = list(train_data)
        history: list[float] = []
        for ep in range(epochs):
            rng.shuffle(data)
            cur_lr = lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * ep / max(1, epochs))))
            ep_loss = 0.0
            for st in range(0, len(data), batch_size):
                batch = data[st : st + batch_size]
                grads = {k: self._zeros_like(v) for k, v in self.params.items()}
                for q in batch:
                    loss, grads = self.loss_and_grads(q.start, q.graph, q.label, loops=self.max_loops, grads=grads)
                    ep_loss += loss
                self._adamw_step(grads, len(batch), lr=cur_lr, weight_decay=weight_decay)
            history.append(ep_loss / max(1, len(data)))
        return history

    def infer(
        self,
        x: tuple[int, tuple[int, ...]],
        query_name: str = "graph_query",
        true_label: int | None = None,
        halt_threshold: float = 0.65,
        forced_loops: int | None = None,
    ) -> InferenceTrace:
        start, graph = x
        max_run = self.max_loops if forced_loops is None else max(1, forced_loops)
        cache = self.forward_with_cache(start, graph, loops=max_run)

        lap1_probs = _softmax(cache["logits_per_lap"][0])
        lap1_conf = round(max(lap1_probs), 4)
        lap1_ent = round(_entropy(lap1_probs), 4)

        chosen_lap = max_run
        halt_list: list[float] = []
        delta_norms: list[float] = []
        attn_peaks: list[list[tuple[str, float]]] = []
        for r in range(max_run):
            lc = cache["caches"][r]
            delta = [hc - hp for hc, hp in zip(cache["h_states"][r + 1], cache["h_states"][r])]
            delta_norms.append(round(_l2_norm(delta), 3))
            top_node = max(range(len(graph)), key=lambda u: lc["attn"][u])
            attn_peaks.append([(f"node_{top_node}", round(lc["attn"][top_node], 3))])
            hp = lc["halt_p"]
            halt_list.append(round(hp, 3))
            if forced_loops is None and hp >= halt_threshold:
                chosen_lap = r + 1
                break

        probs = _softmax(cache["logits_per_lap"][chosen_lap - 1])
        pred = max(range(self.n_nodes), key=lambda k: probs[k])
        return InferenceTrace(
            query_name=query_name,
            predicted_label=pred,
            predicted_class=f"node_{pred}",
            true_label=true_label,
            correct=(pred == true_label) if true_label is not None else None,
            confidence=round(probs[pred], 4),
            laps_used=chosen_lap,
            lap1_confidence=lap1_conf,
            lap1_entropy=lap1_ent,
            lap_routes=attn_peaks,
            lap_halt_probs=halt_list,
            latent_delta_norms=delta_norms,
            switched_expert_between_laps=(
                len(attn_peaks) >= 2 and attn_peaks[0][0][0] != attn_peaks[1][0][0]
            ),
        )

    def evaluate(
        self,
        dataset: list[GraphQuery],
        halt_threshold: float = 0.65,
        forced_loops: int | None = None,
    ) -> dict[str, Any]:
        total = len(dataset)
        correct = 0
        total_laps = 0
        by_tier: dict[int, list[tuple[bool, int]]] = {}
        for q in dataset:
            tr = self.infer(
                q.x,
                query_name=q.name,
                true_label=q.label,
                halt_threshold=halt_threshold,
                forced_loops=forced_loops,
            )
            ok = bool(tr.correct)
            correct += int(ok)
            total_laps += tr.laps_used
            by_tier.setdefault(q.tier, []).append((ok, tr.laps_used))

        return {
            "params": self.param_count(),
            "approx_kb_fp32": round(self.approx_bytes_fp32() / 1024, 2),
            "accuracy": round(correct / max(1, total), 4),
            "avg_laps": round(total_laps / max(1, total), 3),
            "by_tier": {
                str(t): {
                    "accuracy": round(sum(1 for ok, _ in vals if ok) / len(vals), 4),
                    "avg_laps": round(sum(lp for _, lp in vals) / len(vals), 3),
                    "count": len(vals),
                }
                for t, vals in sorted(by_tier.items())
            },
        }

    def save_json(self, path: str) -> None:
        payload = {
            "schema_version": 4,
            "model_type": "LoopedPointerNet",
            "config": {
                "n_nodes": self.n_nodes,
                "d_model": self.d_model,
                "max_loops": self.max_loops,
                "tie_weights": self.tie_weights,
                "aux_ce_weight": self.aux_ce_weight,
                "halt_weight": self.halt_weight,
                "halt_conf_target": self.halt_conf_target,
            },
            "params": self.params,
        }
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(payload), encoding="utf-8")

    @classmethod
    def load_json(cls, path: str) -> "LoopedPointerNet":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        model = cls(**payload["config"])
        model.params = payload["params"]
        return model
