"""Statistics checked on synthetic data with known ground truth."""
import numpy as np
import pandas as pd
import pytest

from memcomp.bench import plots
from memcomp.bench.stats import cohen_kappa, family, holm, mean_ci, paired_cluster_bootstrap


def synth(effect: float, n_inst=20, n_q=13, seed=0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n_inst):
        difficulty = rng.uniform(0.2, 0.8)  # instance-level clustering
        for q in range(n_q):
            p_base = difficulty
            for m, p in (("M-IV", min(1, p_base + effect)), ("M-II", p_base)):
                for b in (150, 400):
                    rows.append({"instance_id": f"i{i}", "question_id": f"i{i}-q{q}", "method": m, "budget_b": b,
                                 "budget_r": 400, "correct_det": bool(rng.random() < p), "qtype": f"t{q % 3}"})
            rows.append({"instance_id": f"i{i}", "question_id": f"i{i}-q{q}", "method": "full_history",
                         "budget_b": -1, "budget_r": 400, "correct_det": bool(rng.random() < 0.5), "qtype": "t0"})
    return pd.DataFrame(rows)


def test_bootstrap_detects_planted_effect():
    c = paired_cluster_bootstrap(synth(0.25), "correct_det", "M-IV", "M-II", 150, 400, n_boot=4000)
    assert c.n_instances == 20 and c.n_questions == 260
    assert c.ci_low > 0 and c.p < 0.01 and 0.1 < c.diff < 0.4


def test_bootstrap_null_effect_is_not_significant():
    c = paired_cluster_bootstrap(synth(0.0, seed=3), "correct_det", "M-IV", "M-II", 400, 400, n_boot=4000)
    assert c.ci_low < 0 < c.ci_high and c.p > 0.05


def test_reference_methods_are_compared_at_every_budget():
    c = paired_cluster_bootstrap(synth(0.0), "correct_det", "M-IV", "full_history", 150, 400, n_boot=500)
    assert c is not None and c.n_questions == 260


def test_holm_and_family():
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert holm([0.5, 0.9]) == [1.0, 1.0]
    f = family(synth(0.25), "correct_det", "M-IV", ["M-II", "full_history"], [150, 400], 400, n_boot=500)
    assert len(f) == 4 and (f["p_holm"] >= f["p"]).all()


def test_kappa():
    assert cohen_kappa([True, False, True, False], [True, False, True, False]) == pytest.approx(1.0)
    assert cohen_kappa([True, True, False, False], [True, False, True, False]) == pytest.approx(0.0)


def test_mean_ci_and_plots(tmp_path):
    df = synth(0.2)
    t = mean_ci(df, "correct_det", ["method", "budget_b"], n_boot=300)
    assert ((t["ci_low"] <= t["mean"]) & (t["mean"] <= t["ci_high"])).all()
    assert plots.budget_curve(df, "correct_det", "budget_b", "t", tmp_path / "a.png", {"budget_r": 400}).exists()
    assert plots.ablation_bars(df[df.budget_b == 150], "correct_det", tmp_path / "b.png", "t").exists()
    assert plots.qtype_heatmap(df, "correct_det", tmp_path / "c.png", "t").exists()


def test_bootstrap_p_capped_at_one_for_identical_arms():
    import pandas as pd
    from memcomp.bench.stats import paired_cluster_bootstrap
    rows = [{"instance_id": f"i{i}", "question_id": f"q{j}", "method": m, "budget_b": 400, "budget_r": 400,
             "correct_det": float((i + j) % 2)} for i in range(5) for j in range(3) for m in ("A", "B")]
    c = paired_cluster_bootstrap(pd.DataFrame(rows), "correct_det", "A", "B", 400, 400, n_boot=500)
    assert c.diff == 0.0 and c.p == 1.0


def test_equivalence_bootstrap_detects_equal_and_different_arms():
    import pandas as pd
    from memcomp.bench.stats import equivalence_bootstrap
    rows = []
    for i in range(20):
        for q in range(10):
            same = float((i + q) % 3 != 0)
            rows += [{"instance_id": f"i{i}", "question_id": f"q{q}", "method": "A", "budget_b": 400,
                      "budget_r": 400, "acc": same},
                     {"instance_id": f"i{i}", "question_id": f"q{q}", "method": "B", "budget_b": 400,
                      "budget_r": 400, "acc": same},
                     {"instance_id": f"i{i}", "question_id": f"q{q}", "method": "C", "budget_b": 400,
                      "budget_r": 400, "acc": float(q < 9)}]
    df = pd.DataFrame(rows)
    eq = equivalence_bootstrap(df, "acc", "A", "B", 400, 400, margin=0.05, n_boot=2000)
    assert eq["diff"] == 0 and eq["p_tost"] == 1 / 2000
    ne = equivalence_bootstrap(df, "acc", "A", "C", 400, 400, margin=0.05, n_boot=2000)
    assert ne["p_tost"] > 0.5
