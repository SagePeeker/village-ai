# Village AI v2 (Zero-Oracle Edition)

A zero-dependency pure-Python prototype connecting all 7 pieces of a modern looped AI stack — upgraded in v2 to remove every oracle shortcut (`tier` / `target_lap` labels are strictly evaluation-only).

## What Changed in v2
- **Self-supervised halting (`village_ai/model.py`)** — The Gear Shift head learns from the model's own correctness and confidence at each lap, never from hand-labeled `target_lap`.
- **Uncertainty-gated diversity + load balancing (`village_ai/model.py`)** — Router diversity is weighted by prediction uncertainty (exact analytical gradient verified via finite differences) alongside Switch-style load balancing across all 4 huts.
- **Dense Twin baselines & campfire ablation (`village_ai/model.py`)** — Compares Looped MoE against a parameter-matched 1-pass baseline (`1,373` params), a compute-matched 4-unique-block untied stack (`4,805` params), a Lazy Boss shared-router baseline, and a no-campfire ablation.
- **Unified natural-language pipeline (`village_ai/pipeline.py`)** — Cave Wall RAG feeds retrieved trait hints back into sparse prompts (with a vague-prompt rescue ablation), auto-parses apple checklist filters, and runs interactively via `--ask`.
- **Pressure-aware autoscaling + SLO tracking (`village_ai/scheduler.py`)** — Adds queue-wait autoscaling, bidirectional 1-lap tail stealing, and `slo_violations` accounting.
- **Zero-oracle Stopwatch RL + threshold autotuner (`village_ai/tuner.py`)** — Bandit observes only **Lap-1 confidence buckets** (`high`, `mid`, `low`), plus grid-searches autoscaling thresholds alongside hut layout placement.

## Run

```bash
python3 -m unittest discover -s tests -v
python3 demo.py
python3 demo.py --ask "find 1 red Afghan apple out of 10"
```

Latest measured output is saved to `results/last_run.json`.
