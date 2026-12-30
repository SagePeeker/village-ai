# Plain-English Guide: How Village AI Compares to Other AI Models

## First: the honest size check

Right now, Village AI's built-in neural models are **tiny micro-prototypes** (447 to 1,505 numbers/weights — smaller than a small image file).

Commercial chatbots and coding models like **ChatGPT, Gemini, Claude, DeepSeek, Llama, GLM-5.4, or Ouro** have **billions to trillions of weights** trained on huge GPU clusters for millions of dollars.

- **Can Village AI beat them at writing essays, coding apps, or chatting?** **No.**
- **What IS Village AI good for?** It is a **cost-saving wrapper/gateway** you put *in front of* big models (vLLM, SGLang, Ollama, APIs), **plus** a tiny crystal-clear proof of *why* looped-depth AI architectures beat stacked layers on memory and surprise deeper problems.

---

## What our benchmark names mean (in everyday English)

| Benchmark Name | Simple Name | Real-World Equivalent | Size / Memory | Good At | Bad At |
|---|---|---|---|---|---|
| `dense_1pass` | **One Quick Glance** | Tiny 1-layer model that reads once and guesses | 447 weights (1×) | Very fast and cheap | Fails multi-step chains (2–4 steps) |
| `untied_3block` | **3 Separate Workers in a Line** | Classic stacked model (GPT / Llama / Claude style) | 1,119 weights (**2.5×**) | Strong on step counts it trained on (1–3 steps) | Needs 2.5× memory; crashes when a surprise **4th step** shows up |
| `looped_1block` | **1 Smart Worker Running Laps** | **Looped Transformers** (Universal Transformer, **Huginn-3.5B**, **Ouro 1.4B/2.6B**, **GLM-5.4**, **Inkling 2 Mini**, **SenseNova-Loop-9B**) | 447 weights (1×) | Same tiny memory, solves **new deeper problems** by taking extra laps | Slower if forced to always run max laps |
| `looped_adaptive_rl` | **Same Worker + Speedometer** | **Adaptive-depth / Q-exit** models (**Ouro Q-exit**, **Mixture-of-Recursions**) | 447 weights + confidence bandit | Stops early when confident; thinks longer only when unsure | Under-thinks if speed penalty is too harsh |
| `pressure_aware_autoscaling` | **Smart Kitchen Dispatcher** | **Continuous Batching** engines (**vLLM**, **SGLang**, **TensorRT-LLM**) | Zero-dep gateway + scheduler | Eliminates idle wait slots; cheap lane steals final-lap tails | Real GPU deployments also need KV-cache paging (PagedAttention) |

---

## How this compares to real 2025–2026 Looped LLMs

| Real Model | Creator / Year | Stored Size | Core Idea |
|---|---|---|---|
| **Universal Transformer** | Google (2018/2019) | Research scale | Original idea of looping one shared Transformer block |
| **Huginn-3.5B** | Geiping et al. (Feb 2025) | 3.5B params (800B tokens) | Loops a 4-layer core with **input injection** each pass (same idea as `VillageLoopedMoE`!) |
| **Ouro (LoopLM)** | Zhu et al. (Oct 2025) | 1.4B & 2.6B (7.7T tokens) | Learns when to stop looping via cumulative exit probability (`Q-exit`) |
| **GLM-5.4 / Inkling 2 Mini / SenseNova-Loop-9B** | Z.ai / Thinking Machines / SenseNova (Nov 2026) | 3.4B–9B+ stored (e.g. Inkling 2 Mini: 3.4B stored → 5.4B effective) | Production looped transformers trading extra thinking steps for lower weight memory |
| **Village AI Gateway (`v0.5.0`)** | This repo (Dec 2026) | Gateway: 0 external deps; toy nets: 447–1,505 params | **Wraps any of the above** with caching, exact math/filter offloading, fast/deep routing, tenant budgets, and Prometheus metrics |
