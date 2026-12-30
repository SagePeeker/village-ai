"""Online Learned Complexity Router (`village_ai/router.py`).

Replaces dumb keyword-only routing with a lightweight, zero-dependency logistic
regression router that:
1. Extracts structural, logic, negation, multi-step, and hashed n-gram features
   (so tricky everyday-word questions are spotted even without words like "debug" or "prove").
2. Ships pre-warmed on a small starter set (strictly disjoint from the held-out
   evaluation benchmark in `replay.py`).
3. Learns continuously from REAL feedback via `POST /v1/feedback` (`needs_deep=True/False`)
   and persists its weights so improvements survive restarts.
"""

from __future__ import annotations

import hashlib
import math
import re
import threading
from typing import Any

# Hash space for lexical unigrams/bigrams (compact, fast, zero dependencies).
HASH_BUCKETS = 256

_WORD_RE = re.compile(r"[a-z0-9']+")

_LOGIC_WORDS = frozenset({
    "if", "unless", "except", "however", "although", "neither", "both", "either",
    "each", "every", "per", "always", "never", "only", "different", "same",
    "compare", "difference", "between", "twice", "half", "remaining", "left",
    "older", "younger", "before", "after", "brother", "sister", "brothers", "sisters",
    "father", "mother", "son", "daughter", "share", "split", "total", "instead",
    "wrong", "mistake", "broken", "fails", "failing", "slow", "crash", "crashes",
    "stuck", "freeze", "freezes", "weird", "strange", "unexpected", "missing",
    "mismatch", "contradict", "conflict", "versus", "vs", "rather", "whether",
})
_CAUSAL_WORDS = frozenset({
    "why", "because", "reason", "cause", "causes", "explain", "decide", "choose",
    "should", "would", "could", "better", "worse", "best", "tradeoff", "risk",
    "plan", "strategy", "design", "fix", "solve", "figure", "help", "analyze",
})
_STEP_WORDS = frozenset({
    "first", "second", "third", "then", "next", "finally", "step", "steps",
    "order", "sequence", "also", "plus", "while", "meanwhile", "together",
})
_HARD_TECH_WORDS = frozenset({
    "prove", "proof", "derive", "theorem", "architect", "refactor", "debug",
    "optimize", "algorithm", "security", "audit", "sql", "traceback", "exception",
    "concurrent", "deadlock", "distributed", "database", "query", "latency",
    "memory", "leak", "regex", "api", "docker", "kubernetes", "thread", "async",
    "python", "javascript", "typescript", "rust", "java", "error", "bug",
})
_GREETING_ONLY = re.compile(
    r"^(?:hi|hello|hey|yo|thanks|thank\s+you|thx|ok|okay|yes|no|bye|good\s+(?:morning|afternoon|evening)|ant|eagle|oak|salmon|cat|dog)[\s.!?]*$",
    re.IGNORECASE,
)

# Starter calibration examples (STRICTLY disjoint from `replay.py` evaluation suite!).
_STARTER_EXAMPLES: list[tuple[str, int]] = [
    # Easy (0)
    ("hi", 0),
    ("hello there", 0),
    ("thanks for your help", 0),
    ("what time is it in paris", 0),
    ("what is the capital of japan", 0),
    ("how do you spell necessary", 0),
    ("translate good morning to spanish", 0),
    ("say hello in french", 0),
    ("who wrote hamlet", 0),
    ("name three primary colors", 0),
    ("what color is the sky", 0),
    ("how many days are in a week", 0),
    ("define photosynthesis briefly", 0),
    ("give me a short synonym for happy", 0),
    ("what does http stand for", 0),
    ("what is water made of", 0),
    ("list four seasons", 0),
    ("what is the largest ocean", 0),
    ("turn this into uppercase hello world", 0),
    ("tell me a quick fun fact about cats", 0),
    ("what is my order status", 0),
    ("where is the reset password button", 0),
    ("is the store open on sunday", 0),
    ("shorten this sentence please", 0),
    ("greeting message for new user", 0),
    ("ant", 0),
    ("eagle", 0),
    ("penguin", 0),
    ("what year was python created", 0),
    ("who painted the mona lisa", 0),
    # Polite long easy examples (teaches router NOT to confuse politeness/length with difficulty!)
    ("hi there, could you please tell me the current timezone offset for tokyo city today", 0),
    ("hello assistant, I was wondering if you could quickly spell out the word rhythm for me", 0),
    ("thank you so much for yesterday, where do I click to download my monthly invoice copy", 0),
    ("hey friend, can you write a cheerful short welcome line for our new newsletter readers", 0),
    ("good afternoon, could you kindly share a quick synonym for the word fast please", 0),
    ("please remind me which planet is closest to the sun in our solar system right now", 0),
    ("hey team, can someone quickly translate where is the train station into german for me", 0),
    ("hello, I just need the opening hours for the library branch on market street please", 0),
    # Short tricky / causal / logic examples (teaches router NOT to miss short hard prompts!)
    ("why is ice slippery", 1),
    ("why does metal feel colder than wood", 1),
    ("if x beats y and y beats z does x beat z", 1),
    ("three cats three mice three minutes how", 1),
    ("can two odd numbers add to odd", 1),
    ("why do mirrors flip left and right", 1),
    ("is a square always a rectangle why", 1),
    ("how can someone born in december have winter in june", 1),
    ("split five apples among two dads two sons", 1),
    ("why does sky look red at sunset", 1),
    ("if none are blue can some be blue", 1),
    ("what makes bread rise in the oven", 1),
    # Hard / tricky everyday wording (1)
    ("I have three sisters and each brother has two sisters, how many kids are in the family", 1),
    ("my app works fine on my laptop yet crashes only after two users click save together", 1),
    ("if the red house is left of the green one and neither is on the end where is blue", 1),
    ("we changed nothing since yesterday but customers suddenly see double charges on checkout", 1),
    ("a farmer needs to cross a river with a fox chicken and grain without leaving bad pairs", 1),
    ("explain why two teams keeping separate copies of the same list keep overwriting each other", 1),
    ("my script prints the right total for small lists then goes completely wrong once items repeat", 1),
    ("compare keeping one cheap helper vs three specialists when surprise extra steps appear", 1),
    ("help me figure out whether renting or buying saves more if interest rates rise next year", 1),
    ("why does my battery drop faster overnight even though I turned off every background app", 1),
    ("first refund the tax then discount the subtotal unless the coupon already applied", 1),
    ("a train leaves before the bus arrives yet both reach town at the same time how", 1),
    ("trace why login succeeds on phone wifi yet fails every time someone switches to office network", 1),
    ("prove that you cannot cover a chessboard missing opposite corners with dominoes", 1),
    ("debug this concurrent deadlock in my worker pool step by step", 1),
    ("refactor this sql query so it stops timing out on large customer tables", 1),
    ("design a safe backup plan when the main server freezes mid payment", 1),
    ("how should we split expenses fairly if one friend leaves early and never ate dinner", 1),
    ("my laptop fan spins loud while idle and gets worse whenever I unplug the charger why", 1),
    ("our invoices match the bank on monday but disagree every friday after payroll runs", 1),
    ("write a short plan to move users off the old database without downtime or lost messages", 1),
    ("```python\ndef f(xs):\n    return xs.sort()\n```\nwhy does this return none", 1),
    ("two clocks drift apart by five minutes each hour when will they show the same time again", 1),
    ("what is the real risk of letting users type raw formulas directly into a server calculator", 1),
    ("if every box labeled mixed is wrong and you pick one fruit how do you fix all three labels", 1),
    ("we added more workers to speed things up yet orders now take longer to finish why", 1),
    ("check which assumption breaks first if traffic triples right during our night backup window", 1),
    ("review this cancellation policy for loopholes where someone gets both a refund and free access", 1),
]


def _sigmoid(z: float) -> float:
    if z >= 0.0:
        ez = math.exp(-min(z, 60.0))
        return 1.0 / (1.0 + ez)
    ez = math.exp(max(z, -60.0))
    return ez / (1.0 + ez)


def _hash_idx(token: str) -> int:
    digest = hashlib.blake2b(token.encode("utf-8"), digest_size=2).digest()
    return int.from_bytes(digest, "little") % HASH_BUCKETS


def extract_features(prompt: str) -> dict[str, float]:
    """Extract interpretable structural cues + compact hashed word/bigram features."""
    low = prompt.lower().strip()
    words = _WORD_RE.findall(low)
    n_words = len(words)
    feats: dict[str, float] = {}

    if _GREETING_ONLY.match(low):
        feats["is_greeting"] = 1.0

    # Length & multi-clause structure
    feats["len_words_norm"] = min(1.0, n_words / 28.0)
    feats["len_long"] = 1.0 if n_words >= 12 else 0.0
    feats["len_very_long"] = 1.0 if n_words >= 30 else 0.0
    feats["q_marks"] = min(1.0, prompt.count("?") / 2.0)
    feats["newlines"] = min(1.0, prompt.count("\n") / 3.0)
    feats["numbers"] = min(1.0, len(re.findall(r"\d+", low)) / 3.0)
    feats["has_code"] = 1.0 if ("```" in prompt or "def " in low or "class " in low or "select " in low) else 0.0
    feats["commas"] = min(1.0, prompt.count(",") / 3.0)

    # Everyday logic / negation / reasoning / step cues (catches non-technical hard prompts!)
    wset = set(words)
    logic_hits = len(wset & _LOGIC_WORDS)
    causal_hits = len(wset & _CAUSAL_WORDS)
    step_hits = len(wset & _STEP_WORDS)
    tech_hits = len(wset & _HARD_TECH_WORDS)

    feats["logic_cnt"] = min(1.0, logic_hits / 2.0)
    feats["causal_cnt"] = min(1.0, causal_hits / 2.0)
    feats["step_cnt"] = min(1.0, step_hits / 2.0)
    feats["tech_cnt"] = min(1.0, tech_hits / 2.0)
    feats["logic_x_long"] = 1.0 if (logic_hits >= 1 and n_words >= 9) else 0.0
    feats["causal_x_long"] = 1.0 if (causal_hits >= 1 and n_words >= 9) else 0.0
    feats["multi_question"] = 1.0 if (prompt.count("?") >= 2 or ("how" in wset and causal_hits >= 1)) else 0.0

    # Hashed lexical features (so online feedback adapts to buyer-specific vocabulary!)
    for w in wset:
        key = f"h:{_hash_idx(w)}"
        feats[key] = min(1.0, feats.get(key, 0.0) + 0.35)
    for i in range(len(words) - 1):
        bg = f"{words[i]}_{words[i + 1]}"
        key = f"hb:{_hash_idx(bg)}"
        feats[key] = min(1.0, feats.get(key, 0.0) + 0.25)
    return feats


class LearnedComplexityRouter:
    """Thread-safe online logistic regression router with starter calibration + feedback updates."""

    def __init__(self, l2: float = 0.01, seed_warmup: bool = True) -> None:
        self.l2 = l2
        self._lock = threading.Lock()
        self.weights: dict[str, float] = {
            "is_greeting": -1.8,
            "logic_cnt": 1.2,
            "causal_cnt": 0.9,
            "step_cnt": 0.7,
            "tech_cnt": 1.6,
            "has_code": 2.0,
            "logic_x_any": 1.1,
            "causal_x_any": 0.9,
            "len_very_long": 0.4,
        }
        self.bias: float = -1.1
        self.feedback_updates: int = 0
        if seed_warmup:
            self._warmup(_STARTER_EXAMPLES)

    def _predict_unlocked(self, feats: dict[str, float]) -> float:
        z = self.bias
        for k, v in feats.items():
            w = self.weights.get(k)
            if w is not None:
                z += w * v
        return _sigmoid(z)

    def _warmup(self, examples: list[tuple[str, int]], epochs: int = 24, lr: float = 0.22) -> None:
        feat_rows = [(extract_features(p), y) for p, y in examples]
        for ep in range(epochs):
            cur_lr = lr / (1.0 + 0.04 * ep)
            for feats, y in feat_rows:
                pred = self._predict_unlocked(feats)
                err = pred - float(y)
                self.bias -= cur_lr * err
                for k, v in feats.items():
                    old_w = self.weights.get(k, 0.0)
                    scale = 0.35 if k.startswith(("h:", "hb:")) else 1.0
                    self.weights[k] = old_w - cur_lr * (err * v * scale + self.l2 * old_w)

    def score(self, prompt: str) -> float:
        """Return calibrated probability in [0.0, 1.0] that `prompt` needs the Deep lane."""
        feats = extract_features(prompt)
        with self._lock:
            return round(self._predict_unlocked(feats), 4)

    def update(self, prompt: str, needs_deep: bool, lr: float = 0.35, repeat: int = 1) -> float:
        """Online SGD update from real feedback (`needs_deep=True` means fast failed/was too weak)."""
        feats = extract_features(prompt)
        target = 1.0 if needs_deep else 0.0
        with self._lock:
            for _ in range(max(1, min(repeat, 10))):
                pred = self._predict_unlocked(feats)
                err = pred - target
                self.bias -= lr * err
                for k, v in feats.items():
                    old_w = self.weights.get(k, 0.0)
                    self.weights[k] = old_w - lr * (err * v + self.l2 * old_w)
                self.feedback_updates += 1
            return round(self._predict_unlocked(feats), 4)

    def export_state(self) -> dict[str, Any]:
        with self._lock:
            return {
                "bias": round(self.bias, 6),
                "weights": {k: round(v, 6) for k, v in self.weights.items() if abs(v) >= 1e-4},
                "feedback_updates": self.feedback_updates,
            }

    def load_state(self, state: dict[str, Any]) -> None:
        with self._lock:
            self.bias = float(state.get("bias", self.bias))
            self.weights = {str(k): float(v) for k, v in dict(state.get("weights", {})).items()}
            self.feedback_updates = int(state.get("feedback_updates", 0))
