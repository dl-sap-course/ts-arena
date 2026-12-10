"""Composite scores: reference invariance, failure penalty, ties."""

import math

import numpy as np

from tsarena import score

TASKS = [("r1", "regular", False), ("r2", "regular", False), ("i1", "irregular", False),
         ("i2", "irregular", False), ("b1", "regular", True)]


def _rows(rng, fail=()):
    return [{"task_id": t, "regime": g, "bridge": b, "wql_mean": None if t in fail else float(rng.uniform(0.1, 1.0))}
            for t, g, b in TASKS]


def _refs(rng):
    return {t: {"sota": float(rng.uniform(0.1, 1)), "const": float(rng.uniform(0.1, 1))} for t, _, _ in TASKS}


def test_bridge_counts_in_both_and_c_formula():
    rows = [{"task_id": "r1", "regime": "regular", "bridge": False, "wql_mean": 2.0},
            {"task_id": "i1", "regime": "irregular", "bridge": False, "wql_mean": 8.0},
            {"task_id": "b1", "regime": "regular", "bridge": True, "wql_mean": 4.0}]
    refs = {t: {"sota": 1.0, "const": 2.0} for t in ("r1", "i1", "b1")}
    a = score.aggregate(rows, refs)
    assert math.isclose(a["R_sota"], math.sqrt(8)) and math.isclose(a["I_sota"], math.sqrt(32))
    assert math.isclose(a["C_sota"], math.sqrt(a["R_sota"] * a["I_sota"]))
    assert math.isclose(a["C_const"], a["C_sota"] / 2)


def test_ranking_by_c_invariant_to_reference():
    rng = np.random.default_rng(0)
    for _ in range(50):
        refs = _refs(rng)
        teams = [_rows(rng, fail=("i2",) if k == 0 else ()) for k in range(6)]
        agg = [score.aggregate(r, refs) for r in teams]
        assert np.argsort([a["C_sota"] for a in agg]).tolist() == np.argsort([a["C_const"] for a in agg]).tolist()
        # ratio between the two references is the same constant for every team
        ratio = [a["C_sota"] / a["C_const"] for a in agg]
        np.testing.assert_allclose(ratio, ratio[0], rtol=1e-10)


def test_geometric_final_invariant_arithmetic_not():
    rng = np.random.default_rng(1)
    flips = 0
    for _ in range(300):
        n = 6
        ch, cp = rng.uniform(0.5, 2, n), rng.uniform(0.5, 2, n)
        kh, kp = rng.uniform(0.2, 5), rng.uniform(0.2, 5)  # another reference rescales each part
        g1 = [score.final_score(a, b) for a, b in zip(ch, cp)]
        g2 = [score.final_score(a * kh, b * kp) for a, b in zip(ch, cp)]
        assert np.argsort(g1).tolist() == np.argsort(g2).tolist()
        a1 = [score.final_score_arithmetic(a, b) for a, b in zip(ch, cp)]
        a2 = [score.final_score_arithmetic(a * kh, b * kp) for a, b in zip(ch, cp)]
        flips += np.argsort(a1).tolist() != np.argsort(a2).tolist()
    assert flips > 0  # the arithmetic mix would depend on the reference
    assert math.isclose(score.final_score(2.0, 1.0), 2.0**0.7)


def test_failed_task_penalty():
    refs = {"r1": {"sota": 0.5, "const": 1.0}, "i1": {"sota": 0.5, "const": 1.0}}
    ok = [{"task_id": "r1", "regime": "regular", "bridge": False, "wql_mean": 1.5},
          {"task_id": "i1", "regime": "irregular", "bridge": False, "wql_mean": 0.6}]
    fail = [dict(ok[0], wql_mean=None), ok[1]]
    a, f = score.aggregate(ok, refs), score.aggregate(fail, refs)
    assert f["s_const"]["r1"] == 2.0 and f["s_sota"]["r1"] == 4.0
    # worse than the constant forecast (1.5 > 1.0) still beats crashing
    assert a["C_sota"] < f["C_sota"]
    assert math.isfinite(f["C_const"])


def test_ties_broken_by_efficiency():
    e = [{"team": "a", "log_c": [0.10, 0.12, 0.08], "ms_per_window": 5.0, "params": 1e6},
         {"team": "b", "log_c": [0.11, 0.09, 0.10], "ms_per_window": 2.0, "params": 2e6},
         {"team": "c", "log_c": [0.50, 0.52, 0.51], "ms_per_window": 1.0, "params": 1e5}]
    out = score.rank_with_ties(e)
    assert [x["team"] for x in out] == ["b", "a", "c"]
    assert [x["rank"] for x in out] == [1, 1, 3]
    assert out[0]["tied"] and not out[2]["tied"]
    assert not score.tied([0.1, 0.1], [0.5, 0.5])


def test_tasks_of_one_dataset_are_averaged_first():
    from tsarena.score import aggregate, task_group

    assert task_group("ltsf_etth1_336_720") == "ltsf_etth1"
    assert task_group("ltsf/demo2024/192-336") == "ltsf/demo2024"
    assert task_group("p3_ushcn") == "p3_ushcn" and task_group("p3/demo") == "p3/demo"
    # four ETTh1 combos at ratio 0.5 and one ETTm1 task at 2.0: per dataset first -> R = sqrt(0.5 * 2) = 1
    rows = [{"task_id": f"ltsf_etth1_{L}_{H}", "regime": "regular", "wql_mean": 0.5}
            for L in (96, 336) for H in (96, 720)]
    rows += [{"task_id": "ltsf_ettm1_96_96", "regime": "regular", "wql_mean": 2.0},
             {"task_id": "p3_ushcn", "regime": "irregular", "wql_mean": 1.0}]
    refs = {r["task_id"]: {"sota": 1.0, "const": 1.0} for r in rows}
    out = aggregate(rows, refs)
    assert abs(out["R_sota"] - 1.0) < 1e-12 and abs(out["I_sota"] - 1.0) < 1e-12
