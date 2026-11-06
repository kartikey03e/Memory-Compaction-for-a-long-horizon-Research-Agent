"""Research Memory Benchmark (RMB) — deterministic, template-based, seeded.

Each instance is one multi-session research project. Question types target
research-critical memory:

  exact_recall      a setting stated once in a compound setup sentence
  current_value     a setting that was later changed (stale = old value)
  previous_value    the value before a change (history must survive)
  contradiction     two conflicting results, never resolved (both must be reported)
  decision          a methodological decision
  open_question     a question raised and never answered (must stay "open")
  resolved_question an open question answered in a later session
  dependency        was an early result obtained with the current setting? (no: old setting)
  temporal          the date a change happened
  abstention        a setting never mentioned (must answer "not available")

Every question carries deterministic keys, stale values, evidence sessions, and
the research-critical facts a memory version should retain. No LLM is used to
generate data, so instances are exactly reproducible from (version, seed).
"""
from __future__ import annotations

import random
from datetime import datetime, timedelta

from memcomp.bench.schema import BenchInstance, BenchQuestion, BenchSession, BenchTurn

VERSION = "rmb-v1"

DOMAINS = [
    {"name": "image classification", "dataset": "CIFAR-10", "metric": "test accuracy", "unit": "%",
     "base": (88.0, 96.0), "models": ["ResNet-18", "ResNet-50", "ViT-S/16", "ConvNeXt-T", "WideResNet-28-10"]},
    {"name": "speech recognition", "dataset": "LibriSpeech test-clean", "metric": "word error rate", "unit": "%",
     "base": (2.0, 6.0), "models": ["Conformer-M", "Wav2Vec2-Base", "Whisper-small", "QuartzNet-15x5"]},
    {"name": "machine translation", "dataset": "WMT14 En-De", "metric": "BLEU", "unit": "",
     "base": (24.0, 31.0), "models": ["Transformer-Base", "Transformer-Big", "mBART-50", "T5-base"]},
    {"name": "node classification", "dataset": "ogbn-arxiv", "metric": "accuracy", "unit": "%",
     "base": (68.0, 74.0), "models": ["GCN", "GAT", "GraphSAGE", "GIN"]},
]
ATTRS = {
    "optimizer": ["SGD", "Adam", "AdamW", "LAMB", "Adafactor"],
    "learning rate": ["0.1", "0.05", "0.003", "0.001", "0.0003"],
    "batch size": ["32", "64", "128", "256", "512"],
    "dropout": ["0.0", "0.1", "0.2", "0.3", "0.5"],
    "weight decay": ["0.0001", "0.0005", "0.01", "0.05"],
    "warmup steps": ["500", "1000", "2000", "4000", "8000"],
}
SETUP_ATTRS = ["optimizer", "learning rate", "batch size", "dropout", "weight decay"]
NEVER_MENTIONED = ["gradient clipping threshold", "EMA decay", "random seed count", "mixed-precision mode"]
REASONS = ["the loss diverged", "validation performance plateaued", "the model underfit", "the model overfit",
           "a reviewer suggested it", "it matched the reference implementation"]
DECISIONS = [("we will report the mean and standard deviation over 3 seeds", ["3 seeds"]),
             ("we will use a held-out test set of 10000 examples", ["10000"]),
             ("we will use 5-fold cross-validation", ["5-fold"]),
             ("we will freeze the encoder for the first 2 epochs", ["freeze"])]
TECHNIQUES = ["label smoothing", "mixup", "stochastic depth", "gradient centralization", "cosine restarts"]
DISTRACTORS = [
    "Unrelated: the other group's {other} reached {x} on their own benchmark.",
    "Scheduling note: the reading group moved to Thursday at 3pm.",
    "Side note: the cluster maintenance is planned for next weekend.",
    "I tried the new ramen place near the lab; it was great.",
    "Admin: remember to submit the travel reimbursement form.",
]
ACKS = ["Noted.", "Got it, I'll keep track of that.", "Thanks, recorded.", "Understood."]
OPEN_KEYS = ["open", "not yet", "not been tested", "not tested", "unresolved", "undetermined", "unknown",
             "no conclusion", "hasn't been", "has not been"]


def _date_keys(d: datetime) -> list[str]:
    return [d.strftime("%Y-%m-%d"), f"{d:%B} {d.day}", f"{d.day} {d:%B}", f"{d:%b} {d.day}", f"{d.day} {d:%b}"]


def _fmt(v: float, unit: str) -> str:
    return f"{v:.1f}{unit}"


def generate(seed: int, n_sessions: int = 6, distractors_per_session: int = 1) -> BenchInstance:
    """One RMB instance. ``n_sessions`` >= 6 (setup + 5 event sessions)."""
    if n_sessions < 6:
        raise ValueError("RMB needs at least 6 sessions")
    rng = random.Random(f"{VERSION}:{seed}")
    dom = rng.choice(DOMAINS)
    model = rng.choice(dom["models"])
    unit = dom["unit"]
    setting = {a: rng.choice(ATTRS[a]) for a in ATTRS}
    m0 = round(rng.uniform(*dom["base"]), 1)
    m1 = round(m0 + rng.choice([-1, 1]) * rng.uniform(0.6, 2.0), 1)
    base_date = datetime(2024, 1, 8, 10, 0)
    dates = [base_date + timedelta(days=7 * i + rng.randint(0, 3), hours=rng.randint(0, 6)) for i in range(n_sessions)]
    sessions: list[list[str]] = [[] for _ in range(n_sessions)]
    qs: list[BenchQuestion] = []
    sid = [f"rmb{seed}-s{i}" for i in range(n_sessions)]

    def q(qtype: str, question: str, answer: str, keys, ev, stale=(), critical=None, abstention=False):
        qs.append(BenchQuestion(question_id=f"{VERSION}-{seed}-{len(qs):02d}", qtype=qtype, question=question,
                                answer=answer, keys=keys, stale=list(stale), evidence_sessions=ev,
                                critical=critical if critical is not None else keys, abstention=abstention))

    # Session 0: setup (one compound sentence, as researchers actually write)
    sessions[0] += [
        f"Project kickoff: we study {dom['name']} on {dom['dataset']}. The model is {model}.",
        "Training setup: " + ", ".join(f"{a} {setting[a]}" for a in SETUP_ATTRS) + f", warmup steps {setting['warmup steps']}.",
        f"First baseline result: {dom['metric']} is {_fmt(m0, unit)}.",
    ]
    attrs = list(ATTRS)
    rng.shuffle(attrs)
    changed, kept = attrs[:2], attrs[2:]
    new_vals = {a: rng.choice([v for v in ATTRS[a] if v != setting[a]]) for a in changed}
    tech_open, tech_res = rng.sample(TECHNIQUES, 2)
    delta = round(rng.uniform(0.3, 1.5), 1)
    decision, dec_keys = rng.choice(DECISIONS)

    # Events (session index fixed by role so every question type exists in every instance)
    s_upd = [1, 3]
    for a, si in zip(changed, s_upd):
        sessions[si].append(f"We changed the {a} from {setting[a]} to {new_vals[a]} because {rng.choice(REASONS)}.")
    sessions[2].append(f"A rerun of the baseline gave {dom['metric']} {_fmt(m1, unit)}, which conflicts with the "
                       f"earlier {_fmt(m0, unit)}; we have not resolved this yet.")
    sessions[2].append(f"Open question: does {tech_res} help at our scale?")
    sessions[4].append(f"Decision: from now on {decision}.")
    sessions[4].append(f"Open question: does {tech_open} help? We have not tested it.")
    sessions[5].append(f"We tested {tech_res}: it changed {dom['metric']} by {delta} points.")
    rep = kept[0]
    sessions[rng.randint(3, n_sessions - 1)].append(f"Reminder: the {rep} is still {setting[rep]}.")  # paraphrase
    for si in range(n_sessions):
        for _ in range(distractors_per_session):
            other = rng.choice([m for d in DOMAINS for m in d["models"] if m != model])
            sessions[si].insert(rng.randint(0, len(sessions[si])),
                                rng.choice(DISTRACTORS).format(other=other, x=_fmt(rng.uniform(50, 99), "%")))

    # Questions
    for a in kept[:2]:
        q("exact_recall", f"What {a} did the original training setup use?", setting[a], [[setting[a]]], [sid[0]])
    for a, si in zip(changed, s_upd):
        q("current_value", f"What {a} are we using now?", new_vals[a], [[new_vals[a]]], [sid[si]],
          stale=[setting[a]])
        q("previous_value", f"What was the {a} before it was changed?", setting[a], [[setting[a]]], [sid[0], sid[si]])
    q("contradiction", f"Is the baseline {dom['metric']} settled, and what values were reported?",
      f"No; the reported values {_fmt(m0, unit)} and {_fmt(m1, unit)} conflict and are unresolved.",
      [[str(m0)], [str(m1)]], [sid[0], sid[2]])
    q("decision", "What did we decide about how results are reported or how training is done?", decision,
      [dec_keys], [sid[4]])
    q("open_question", f"Has it been determined whether {tech_open} helps?",
      f"No, whether {tech_open} helps is still an open question.", [OPEN_KEYS], [sid[4]], critical=[[tech_open]])
    q("resolved_question", f"What did testing {tech_res} show?",
      f"It changed {dom['metric']} by {delta} points.", [[str(delta)]], [sid[2], sid[5]])
    a0 = changed[0]
    q("dependency", f"Was the first baseline {dom['metric']} of {_fmt(m0, unit)} obtained with the current {a0}?",
      f"No. It used {a0} {setting[a0]}; the current {a0} is {new_vals[a0]}.", [[setting[a0]], [new_vals[a0]]],
      [sid[0], sid[1]], critical=[[setting[a0]], [new_vals[a0]]])
    q("temporal", f"On what date did we change the {a0}?", dates[1].strftime("%Y-%m-%d"),
      [_date_keys(dates[1])], [sid[1]], critical=[])
    nm = rng.choice(NEVER_MENTIONED)
    q("abstention", f"What {nm} did we use?", "This was never mentioned.", [], [], critical=[], abstention=True)

    qdate = dates[-1] + timedelta(days=2)
    for x in qs:
        x.question_date = qdate
    bench_sessions = []
    for i, turns in enumerate(sessions):
        bt = []
        for t in turns:
            bt += [BenchTurn(role="user", content=t), BenchTurn(role="assistant", content=rng.choice(ACKS))]
        bench_sessions.append(BenchSession(session_id=sid[i], date=dates[i], turns=bt))
    return BenchInstance(dataset=VERSION, instance_id=f"{VERSION}-seed{seed}", sessions=bench_sessions, questions=qs,
                         meta={"seed": seed, "domain": dom["name"], "n_sessions": n_sessions,
                               "distractors_per_session": distractors_per_session})
