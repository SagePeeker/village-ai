"""Optional PyTorch Drop-In Bridge (lazy import — keeps core package zero-dependency).

Researchers or ML engineers with PyTorch installed can drop these three building blocks
straight into a Transformer training script:
- `build_looped_block(block, max_loops=4, input_inject=0.35)` -> Huginn/Ouro-style looped wrapper
- `build_q_exit_gate(d_model)`                                -> learned halting gate (Q-exit style)
- `switch_load_balance_loss(router_probs)`                    -> mini-batch Switch balancing loss

When PyTorch is NOT installed, importing this module succeeds cleanly and calling any
factory raises an actionable `ImportError` explaining `pip install "village-ai[torch]"`.
"""

from __future__ import annotations

from typing import Any


def _require_torch() -> Any:
    try:
        import torch
    except ImportError as exc:
        raise ImportError(
            "PyTorch is optional and not installed. Install it via: "
            'pip install "village-ai[torch]"'
        ) from exc
    return torch


def is_torch_available() -> bool:
    """Return True if PyTorch can be imported in this environment."""
    try:
        import torch  # noqa: F401
    except ImportError:
        return False
    return True


def build_looped_block(core: Any, max_loops: int = 4, input_inject: float = 0.35) -> Any:
    """Wrap any PyTorch `nn.Module` (`core(h) -> h_delta`) as a weight-tied looped block."""
    torch = _require_torch()
    nn = torch.nn

    class LoopedCoreWrapper(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.core = core
            self.max_loops = max_loops
            self.input_inject = input_inject

        def forward(self, h0: Any, num_loops: int | None = None, return_all: bool = False) -> Any:
            steps = self.max_loops if num_loops is None else max(1, int(num_loops))
            h = h0
            states = []
            for _ in range(steps):
                h_in = h + self.input_inject * h0
                h = h + self.core(h_in)
                if return_all:
                    states.append(h)
            return states if return_all else h

    return LoopedCoreWrapper()


def build_q_exit_gate(d_model: int) -> Any:
    """Return a PyTorch module predicting per-step exit probability p_exit in (0, 1)."""
    torch = _require_torch()
    nn = torch.nn

    class QExitGate(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.proj = nn.Linear(d_model, 1)

        def forward(self, h: Any) -> Any:
            return torch.sigmoid(self.proj(h)).squeeze(-1)

    return QExitGate()


def switch_load_balance_loss(router_probs: Any) -> Any:
    """Compute mini-batch Switch-style load balancing loss `E * sum_e mean_b(p_e)^2 - 1`."""
    torch = _require_torch()
    mean_p = router_probs.mean(dim=tuple(range(router_probs.ndim - 1)))
    n_experts = mean_p.shape[-1]
    return n_experts * torch.sum(mean_p * mean_p) - 1.0
