"""Verify unique-ID top-K overlap from existing account rankings."""
import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from dataset import DEFAULT_DATA, load_data
from ranking import rank_period


METHODS = ("MATLAB_MST", "equal_weight", "entropy")
CUTOFFS = (50, 100, 150, 200, 250, 300)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--run-dir", type=Path, default=Path(__file__).resolve().parent / "outputs" / "proposed_full")
    args = parser.parse_args()
    data = load_data(args.data_dir)
    config = json.loads((args.run_dir / "config.json").read_text())
    reference = set(map(int, data.sir[:300]))
    assert len(reference) == 300
    eligible = set(range(1, data.num_users + 1))
    rows, comparisons, evidence = [], [], []
    for period in (1, 2, 3):
        ranks = pd.read_csv(args.run_dir / f"rankings_{period}.csv")
        filtered = data.transactions[(data.transactions[:, 3] <= period) &
                                     (data.labels[data.transactions[:, 2] - 1] == 1)]
        mask = np.isin(data.transactions[:, 2], np.flatnonzero(data.labels == 1) + 1)
        mask &= data.transactions[:, 3] <= period
        np.testing.assert_array_equal(filtered, data.transactions[mask])
        base, _, stats = rank_period(data.transactions, data.labels, data.num_users,
                                     period, np.random.default_rng(config["seed"]))
        indicators = pd.read_csv(args.run_dir / f"indicators_{period}.csv").sort_values("UserID")
        names = ["in_degree", "out_degree", "pagerank", "betweenness", "reach"]
        norm = indicators[[name + "_normalized" for name in names]].values
        weights = pd.read_csv(args.run_dir / f"weights_{period}.csv")
        expected = dict(equal_weight=norm.mean(1), entropy=norm @ weights.weight.values)
        for method in METHODS:
            group = ranks[ranks.method == method].sort_values("rank")
            unique = group.drop_duplicates("UserID", keep="first")
            assert len(group) == len(unique) == data.num_users
            assert set(unique.UserID) == eligible
            order = unique.UserID.astype(int).to_numpy()
            if method == "MATLAB_MST":
                np.testing.assert_array_equal(order, base)
            else:
                np.testing.assert_allclose(group.sort_values("UserID").score, expected[method],
                                           atol=1e-12, rtol=1e-10)
            for k in CUTOFFS:
                if k > len(order):
                    continue
                selected = order[:k]
                assert len(set(selected)) == k
                matching = sorted(set(map(int, selected)) & reference)
                hits = len(matching)
                rows.append(dict(period=period, k=k, method=method, hits=hits,
                                 precision=hits / k, recall=hits / len(reference),
                                 top_k_unique_accounts=k, reference_users=len(reference),
                                 hit_UserIDs=" ".join(map(str, matching))))
        self_count = int(np.sum(filtered[:, 0] == filtered[:, 1]))
        evidence.append(dict(period=period, filtered_transactions=len(filtered),
                             eligible_accounts=len(eligible), reference_users=300,
                             same_true_rumor_filter=True, same_eligible_ID_set=True,
                             duplicate_ranked_IDs=0,
                             filtered_transaction_sha256=hashlib.sha256(filtered.tobytes()).hexdigest(),
                             self_interactions=self_count,
                             mst_root_accounts=stats["root_tree_users"],
                             graph_detail="Directed equal/entropy exclude self-interactions. MST retains them in target totals; loops cannot enter its tree."))
        # Period 1/K=50 must pass before moving to the remaining periods.
        if period == 1:
            print(pd.DataFrame([r for r in rows if r["k"] == 50])[["method","hits","precision","recall"]].to_string(index=False))
            print("Period 1/K=50 unique-ID, reference, filter and eligibility checks passed.")
    metrics = pd.DataFrame(rows)
    for period in (1, 2, 3):
        for k in CUTOFFS:
            group = metrics[(metrics.period == period) & (metrics.k == k)].set_index("method")
            for baseline in ("MATLAB_MST", "equal_weight"):
                p_delta = float(group.loc["entropy", "precision"] - group.loc[baseline, "precision"])
                r_delta = float(group.loc["entropy", "recall"] - group.loc[baseline, "recall"])
                comparisons.append(dict(period=period, k=k, baseline=baseline,
                                        precision_difference_pp=100 * p_delta, recall_difference_pp=100 * r_delta,
                                        outcome="win" if p_delta > 1e-12 else "loss" if p_delta < -1e-12 else "tie"))
    differences = pd.DataFrame(comparisons)
    counts = differences.groupby(["baseline", "outcome"]).size().unstack(fill_value=0)
    counts = counts.reindex(columns=["win", "tie", "loss"], fill_value=0)
    out = Path(__file__).resolve().parent / "outputs" / ("overlap_verification_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    out.mkdir()
    metrics.to_csv(out / "overlap_metrics.csv", index=False)
    differences.to_csv(out / "entropy_differences.csv", index=False)
    counts.to_csv(out / "wins_ties_losses.csv")
    pd.DataFrame(evidence).to_csv(out / "filter_and_account_checks.csv", index=False)
    print(metrics.pivot(index=["period","k"], columns="method", values="hits").to_string())
    print(counts.to_string())
    print("Saved:", out)


if __name__ == "__main__":
    main()

