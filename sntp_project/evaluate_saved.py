"""Audit saved proposed-method results against real inputs without retraining models."""
import argparse
import hashlib
import json
import platform
import shutil
import threading
import time
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import psutil
import torch
from scipy.stats import spearmanr
from sklearn.metrics import (
    accuracy_score, confusion_matrix, f1_score, precision_score,
    recall_score, roc_auc_score, roc_curve,
)
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits

from classifiers import make_cnn
from dataset import DEFAULT_DATA, load_data
from proposed_experiment import entropy, probability, simulate
from ranking import rank_period
from report import save


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def close(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=1e-8, atol=1e-10, equal_nan=True)


def audit_classifiers(source, out, data, seed):
    splits = pd.read_csv(source / "splits.csv")
    assert splits.MessageID.is_unique and set(splits.MessageID) == set(range(1, len(data.labels) + 1))
    ids = np.arange(len(data.labels))
    train, rest = train_test_split(ids, test_size=.3, stratify=data.labels, random_state=seed)
    valid, test = train_test_split(rest, test_size=.5, stratify=data.labels[rest], random_state=seed)
    for name, indices in (("train", train), ("validation", valid), ("test", test)):
        np.testing.assert_array_equal(splits.loc[splits.split == name, "MessageID"], indices + 1)
    predictions = pd.read_csv(source / "predictions.csv")
    saved = pd.read_csv(source / "classification_metrics.csv").set_index("model")
    names = ["CNN", "Logistic Regression", "Random Forest", "SVM", "KNN"]
    assert set(predictions.model) == set(names)
    rows = []
    fig, axes = plt.subplots(1, 5, figsize=(17, 3), constrained_layout=True)
    roc_fig, roc_ax = plt.subplots(figsize=(6, 5))
    for ax, name in zip(axes, names):
        subset = predictions[predictions.model == name]
        assert subset.MessageID.is_unique
        np.testing.assert_array_equal(subset.MessageID, test + 1)
        y = data.labels[subset.MessageID.values - 1]
        np.testing.assert_array_equal(subset.label, y)
        score = subset.score.values
        assert np.isfinite(score).all()
        pred = (score >= (0 if name == "SVM" else .5)).astype(int)
        np.testing.assert_array_equal(subset.prediction, pred)
        cm = confusion_matrix(y, pred, labels=[0, 1])
        row = dict(model=name, accuracy=accuracy_score(y, pred),
                   precision=precision_score(y, pred, zero_division=0),
                   recall=recall_score(y, pred), f1=f1_score(y, pred),
                   macro_f1=f1_score(y, pred, average="macro"),
                   roc_auc=roc_auc_score(y, score),
                   tn=int(cm[0, 0]), fp=int(cm[0, 1]), fn=int(cm[1, 0]), tp=int(cm[1, 1]))
        for key, value in row.items():
            if key != "model":
                close(saved.loc[name, key], value)
        rows.append(row)
        ax.imshow(cm, cmap="Blues")
        for (i, j), count in np.ndenumerate(cm):
            ax.text(j, i, str(count), ha="center", va="center")
        ax.set(title=name, xlabel="Predicted [0 authentic, 1 rumor]", ylabel="True", xticks=[0, 1], yticks=[0, 1])
        fpr, tpr, _ = roc_curve(y, score)
        roc_ax.plot(fpr, tpr, label=f"{name} {row['roc_auc']:.4f}")
    pd.DataFrame(rows).to_csv(out / "classification_metrics.csv", index=False)
    save(fig, out / "confusion_matrices.png")
    roc_ax.set(xlabel="False positive rate", ylabel="True positive rate", title="Held-out rumor scores")
    roc_ax.legend()
    save(roc_fig, out / "roc.png")

    selection = pd.read_csv(source / "model_selection.csv")
    chosen = []
    for name, group in selection.groupby("model", sort=False):
        winner = group.iloc[int(np.argmax(group.validation_macro_f1.values))]
        chosen.append(dict(model=name, candidate=int(winner.candidate),
                           validation_macro_f1=winner.validation_macro_f1, parameters=winner.parameters))
    pd.DataFrame(chosen).to_csv(out / "selected_models.csv", index=False)
    history = pd.read_csv(source / "cnn_validation.csv")
    checkpoint = make_cnn()
    checkpoint.load_state_dict(torch.load(source / "cnn.pt", map_location="cpu", weights_only=True))
    cnn = predictions[predictions.model == "CNN"]
    close(probability(checkpoint, data.vectors[test]), cnn.score)
    best_epoch = int(history.iloc[int(np.argmax(history.validation_macro_f1))].epoch)

    background_ids = pd.read_csv(source / "background.csv").MessageID.values
    assert len(np.unique(background_ids)) == len(background_ids)
    assert set(background_ids) <= set(train + 1)
    background = np.load(source / "shap_background.npy")
    np.testing.assert_array_equal(background, data.vectors[background_ids - 1])
    expected_base = float(probability(checkpoint, background).mean())
    shap_values = pd.read_csv(source / "shap_values.csv")
    coverage = []
    for y, pred, category in ((1, 1, "TP"), (0, 0, "TN"), (0, 1, "FP"), (1, 0, "FN")):
        available = cnn[(cnn.label == y) & (cnn.prediction == pred)]
        explained = shap_values[shap_values.category == category].MessageID.unique()
        assert set(explained) <= set(available.MessageID)
        assert len(explained) > 0 if len(available) else len(explained) == 0
        coverage.append(dict(category=category, available=len(available), explained=len(explained)))
    pd.DataFrame(coverage).to_csv(out / "shap_coverage.csv", index=False)
    checks = []
    groups = list(shap_values.groupby("MessageID", sort=False))
    fig, axes = plt.subplots(len(groups), 1, figsize=(10, 3 * len(groups)), squeeze=False, constrained_layout=True)
    for ax, (message, group) in zip(axes.flat, groups):
        assert message in set(test + 1)
        group = group.sort_values("dimension")
        np.testing.assert_array_equal(group.dimension, np.arange(1, 301))
        close(group.value, data.vectors[message - 1])
        score = float(cnn.loc[cnn.MessageID == message, "score"].iloc[0])
        # Float32 CNN inference can differ slightly between single and batched calls.
        np.testing.assert_allclose(group.rumor_probability, score, rtol=1e-6, atol=1e-7)
        np.testing.assert_allclose(group.base_value, expected_base, atol=1e-6)
        residual = float(group.base_value.iloc[0] + group.shap.sum() - score)
        assert abs(residual) < 1e-5
        top = group.iloc[np.argsort(np.abs(group.shap.values))[-12:]]
        ax.barh(top.dimension.astype(str), top.shap)
        ax.set(title=f"MessageID {message}, {group.category.iloc[0]}, rumor probability {score:.5f}",
               xlabel="SHAP contribution to rumor probability", ylabel="GloVe embedding dimension")
        checks.append(dict(MessageID=message, category=group.category.iloc[0], probability=score,
                           base_value=expected_base, additivity_residual=residual))
    save(fig, out / "shap_examples.png")
    pd.DataFrame(checks).to_csv(out / "shap_verification.csv", index=False)
    return dict(train=len(train), validation=len(valid), test=len(test), selected_cnn_epoch=best_epoch,
                classical_fit_evidence="Current source fits pipelines on train only and selects by validation macro-F1; classical fitted models were not serialized.",
                cnn_checkpoint_scores_verified=True, shap_background_training_only=True)


def audit_graphs(source, out, data, config):
    seed = config["seed"]
    saved_rates = pd.read_csv(source / "ranking_metrics.csv")
    saved_rho = pd.read_csv(source / "spearman.csv")
    all_rates, correlations, inventory, timing, all_trials = [], [], [], [], []
    names = ["in_degree", "out_degree", "pagerank", "betweenness", "reach"]
    for period in (1, 2, 3):
        started = time.perf_counter()
        samples = [psutil.Process().memory_info().rss]
        stop = threading.Event()
        def sample():
            while not stop.wait(.02):
                samples.append(psutil.Process().memory_info().rss)
        worker = threading.Thread(target=sample, daemon=True)
        worker.start()
        try:
            tx = data.transactions
            selected = tx[(tx[:, 3] <= period) & (data.labels[tx[:, 2] - 1] == 1)]
            graph = nx.DiGraph()
            graph.add_nodes_from(range(1, data.num_users + 1))
            pairs, counts = np.unique(selected[:, [1, 0]], axis=0, return_counts=True)
            for (target, source_id), count in zip(pairs, counts):
                if target != source_id:
                    graph.add_edge(int(target), int(source_id), weight=int(count), cost=1 / int(count))
            built = time.perf_counter()
            pr = nx.pagerank(graph, alpha=.85, weight="weight")
            bc = nx.betweenness_centrality(graph, k=config["betweenness_pivots"],
                                            weight="cost", seed=seed, normalized=True)
            matrix = np.array([[graph.in_degree(u), graph.out_degree(u), pr[u], bc[u], graph.out_degree(u)] for u in graph])
            saved_indicators = pd.read_csv(source / f"indicators_{period}.csv").sort_values("UserID")
            np.testing.assert_array_equal(saved_indicators.UserID, np.arange(1, data.num_users + 1))
            close(saved_indicators[names].values, matrix)
            normalized, entropy_values, weights = entropy(matrix)
            stored_weights = pd.read_csv(source / f"weights_{period}.csv")
            np.testing.assert_array_equal(stored_weights.indicator, names)
            close(stored_weights.entropy, entropy_values)
            close(stored_weights.weight, weights)
            close(saved_indicators[[name + "_normalized" for name in names]], normalized)
            assert np.array_equal(matrix[:, 1], matrix[:, 4])
            reduced, _, ablation_weights = entropy(matrix[:, :4])
            close(stored_weights.ablation_weight, np.r_[ablation_weights, 0])
            original_order, original_scores, stats = rank_period(
                data.transactions, data.labels, data.num_users, period, np.random.default_rng(seed))
            expected = {name: normalized[:, i] for i, name in enumerate(names)}
            expected.update(equal_weight=normalized.mean(1), entropy=normalized @ weights,
                            entropy_no_reach=reduced @ ablation_weights, MATLAB_MST=original_scores)
            saved_ranks = pd.read_csv(source / f"rankings_{period}.csv")
            assert set(saved_ranks.method) == set(expected)
            orders = {}
            for name, group in saved_ranks.groupby("method", sort=False):
                group = group.sort_values("rank")
                order = group.UserID.values.astype(int)
                np.testing.assert_array_equal(group["rank"], np.arange(1, data.num_users + 1))
                np.testing.assert_array_equal(np.sort(order), np.arange(1, data.num_users + 1))
                score_by_id = group.sort_values("UserID").score.values
                close(score_by_id, expected[name])
                # Verify saved order using serialized scores to preserve their exact ties.
                np.testing.assert_array_equal(order, np.argsort(-score_by_id, kind="stable") + 1)
                if name == "MATLAB_MST":
                    np.testing.assert_array_equal(order, original_order)
                orders[name] = order
                position = np.empty(data.num_users)
                position[order - 1] = np.arange(data.num_users)
                reference_position = np.empty(data.num_users)
                reference_position[data.sir - 1] = np.arange(data.num_users)
                rho = float(spearmanr(position, reference_position).statistic)
                close(saved_rho.loc[(saved_rho.period == period) & (saved_rho.method == name), "spearman"], rho)
                correlations.append(dict(period=period, method=name, common_users=data.num_users, spearman=rho))
                for k in (50, 100, 150, 200, 250, 300):
                    hits = len(set(order[:k]) & set(data.sir[:300]))
                    row = dict(period=period, method=name, k=k, hits=hits,
                               precision=hits / k, recall=hits / 300, f1=2 * hits / (k + 300))
                    previous = saved_rates[(saved_rates.period == period) & (saved_rates.method == name) & (saved_rates.k == k)]
                    assert len(previous) == 1
                    for metric in ("hits", "precision", "recall", "f1"):
                        close(previous[metric], row[metric])
                    all_rates.append(row)
            ranked = time.perf_counter()
            trials = simulate(graph, orders, seed, config["sir_trials"])
            recomputed = pd.DataFrame([dict(period=period, **r) for r in trials])
            saved_trials = pd.read_csv(source / "sir_trials.csv")
            subset = saved_trials[saved_trials.period == period]
            keys = ["period", "method", "k", "trial"]
            merged = recomputed.merge(subset, on=keys, suffixes=("_new", "_saved"), validate="one_to_one")
            assert len(merged) == len(recomputed) == len(subset)
            np.testing.assert_array_equal(merged.infected_new, merged.infected_saved)
            close(merged.fraction_new, merged.fraction_saved)
            all_trials.extend(recomputed.to_dict("records"))
            inventory.append(dict(period=period, eligible_accounts=data.num_users,
                                  rumor_transactions=len(selected), directed_edges=graph.number_of_edges(),
                                  self_interactions_excluded=int(np.sum(selected[:, 0] == selected[:, 1])),
                                  mst_root_users=stats["root_tree_users"]))
            timing.append(dict(period=period, construction_seconds=built-started,
                               indicator_and_ranking_verification_seconds=ranked-built,
                               sir_verification_seconds=time.perf_counter()-ranked,
                               peak_process_rss_bytes=max(samples)))
        finally:
            stop.set()
            worker.join()
        print(f"Verified period {period}: all indicators, nine rankings, six cutoffs and paired SIR trials.", flush=True)
    rates = pd.DataFrame(all_rates)
    rates.to_csv(out / "ranking_metrics.csv", index=False)
    pd.DataFrame(correlations).to_csv(out / "spearman.csv", index=False)
    pd.DataFrame(inventory).to_csv(out / "graph_inventory.csv", index=False)
    pd.DataFrame(timing).to_csv(out / "audit_resources.csv", index=False)
    trials = pd.DataFrame(all_trials)
    trials.to_csv(out / "sir_trials_verified.csv", index=False)
    trials.groupby(["period", "method", "k"]).infected.agg(["mean", "std", "count"]).reset_index().to_csv(out / "sir_summary.csv", index=False)
    deltas = []
    for _, proposed in rates[rates.method == "entropy"].iterrows():
        for baseline in ("MATLAB_MST", "equal_weight"):
            base = rates[(rates.period == proposed.period) & (rates.k == proposed.k) & (rates.method == baseline)].iloc[0]
            for metric in ("precision", "recall"):
                difference = float(proposed[metric] - base[metric])
                deltas.append(dict(period=int(proposed.period), k=int(proposed.k), baseline=baseline,
                                   metric=metric, entropy=float(proposed[metric]), baseline_value=float(base[metric]),
                                   difference_percentage_points=100*difference,
                                   outcome="win" if difference > 1e-12 else "loss" if difference < -1e-12 else "tie",
                                   interpretation="exploratory cutoff"))
    delta = pd.DataFrame(deltas)
    delta.to_csv(out / "entropy_differences.csv", index=False)
    counts = delta.groupby(["baseline", "metric", "outcome"]).size().unstack(fill_value=0).reindex(columns=["win", "tie", "loss"], fill_value=0)
    counts.to_csv(out / "entropy_win_tie_loss.csv")
    delta.groupby(["period", "baseline", "metric", "outcome"]).size().rename("cutoffs").reset_index().to_csv(out / "entropy_outcomes_per_period.csv", index=False)
    for metric in ("precision", "recall"):
        fig, axes = plt.subplots(1, 3, figsize=(16, 5), constrained_layout=True)
        for period, ax in enumerate(axes, 1):
            for name, group in rates[rates.period == period].groupby("method", sort=False):
                ax.plot(group.k, group[metric], marker=".", label=name)
            ax.set(title=f"PeriodID <= {period}", xlabel="K", ylabel=metric.title() + "@K")
        axes[-1].legend(fontsize=7)
        save(fig, out / (metric + "_all_methods.png"))
    fig, axes = plt.subplots(2, 3, figsize=(14, 7), constrained_layout=True)
    for row, metric in enumerate(("precision", "recall")):
        for period in (1, 2, 3):
            ax = axes[row, period-1]
            for name, group in delta[(delta.period == period) & (delta.metric == metric)].groupby("baseline"):
                ax.plot(group.k, group.difference_percentage_points, marker="o", label=name)
            ax.axhline(0, color="grey", linestyle=":")
            ax.set(title=f"PeriodID <= {period}", xlabel="K", ylabel=f"Entropy minus baseline {metric} (pp)")
            ax.legend(fontsize=8)
    save(fig, out / "entropy_differences.png")
    return rates, delta, counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--run-dir", type=Path, default=Path(__file__).resolve().parent / "outputs" / "proposed_full")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    source = args.run_dir.resolve()
    config = json.loads((source / "config.json").read_text())
    assert config["smoke"] is False, "This audit requires the full saved experiment."
    assert config["sir_beta"] == .1 and config["sir_gamma"] == 1 and config["sir_seed_sizes"] == [10, 50]
    out = args.output_dir or Path(__file__).resolve().parent / "outputs" / ("evaluation_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    out = out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    # Copy first so newly generated tables and figures cannot change prior results.
    for path in source.iterdir():
        if path.is_file():
            shutil.copy2(path, out / path.name)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    with threadpool_limits(2):
        data = load_data(args.data_dir)
        assert np.bincount(data.labels).tolist() == [8395, 5905]
        classifier_check = audit_classifiers(source, out, data, config["seed"])
        rates, differences, counts = audit_graphs(source, out, data, config)
    manifest = []
    for path in sorted(source.iterdir()):
        if path.is_file():
            manifest.append(dict(kind="saved_run", path=str(path), sha256=digest(path)))
    for path in (args.data_dir / "Covid_Twitter_Data.mat", args.data_dir / "transactions.csv", Path(__file__)):
        manifest.append(dict(kind="input_or_evaluator", path=str(path.resolve()), sha256=digest(path)))
    pd.DataFrame(manifest).to_csv(out / "provenance.csv", index=False)
    audit = dict(passed=True, source=str(source), python=platform.python_version(), classifiers=classifier_check,
                 ranking_methods=sorted(rates.method.unique()), ranking_metric_rows=len(rates),
                 common_ranked_users=data.num_users, reference_positives=300,
                 ties="Descending score, then ascending original UserID. Spearman uses those final ordinal ranks on every common user.",
                 primary_metric="No primary metric/cutoff was specified in the PDF or saved config before the run; all cutoff comparisons are exploratory.",
                 reruns="No classifier retraining. Reconstructed graph indicators, rankings and paired SIR trials to validate saved outputs.",
                 runtime="resources.csv contains original measured full-run construction and combined ranking runtime and sampled absolute process peak RSS. audit_resources.csv measures this verification separately.",
                 source_review="Training-only scaler pipelines and training fits; validation macro-F1 selects candidates and CNN epoch; test scored after selection.",
                 limitations=["No raw words or exact timestamps in released data.",
                              "Directed betweenness uses 64 source pivots; MST betweenness is exact.",
                              "Direct observed reach duplicates out-degree; entropy_no_reach ablation included.",
                              "Original SIR parameters unavailable; new beta=.1, gamma=1, ten paired trials, seed sizes 10/50.",
                              "Classical models were not serialized, so training provenance is supported by source and saved selection records.",
                              "No multi-seed confidence assessment or exact full-graph betweenness comparison was saved."],
                 fixes="Added all-cutoff percentage-point and win/tie/loss tables and stronger saved-run validation; no model or ranking definition changed.")
    (out / "evaluation_audit.json").write_text(json.dumps(audit, indent=2))
    parts = ["<html><meta charset='utf-8'><title>Verified evaluation</title><body>",
             "<h1>Verified ranking evaluation</h1><p>All cutoff-specific findings are exploratory. Precision = hits/K; recall = hits/300.</p>",
             "<p>All 13,819 account IDs are common to every method. Transactions use true rumor labels and cumulative periods.</p>"]
    for period in (1, 2, 3):
        parts += [f"<h2>PeriodID &lt;= {period}</h2>",
                  rates[rates.period == period].to_html(index=False, float_format=lambda v: f"{v:.6f}")]
    parts += ["<h2>Entropy differences in percentage points</h2>", differences.to_html(index=False),
              "<h2>Wins / ties / losses</h2>", counts.to_html(),
              "<h2>Spearman correlation</h2>", pd.read_csv(out / "spearman.csv").to_html(index=False),
              "<h2>Separate simulated spread</h2>", pd.read_csv(out / "sir_summary.csv").to_html(index=False),
              "<h2>Original measured resources</h2>", pd.read_csv(out / "resources.csv").to_html(index=False),
              "<h2>Classification</h2>", pd.read_csv(out / "classification_metrics.csv").to_html(index=False),
              "<h2>SHAP</h2>", pd.read_csv(out / "shap_coverage.csv").to_html(index=False),
              "<p>Explanations describe rumor probability contributions from GloVe embedding dimensions.</p>",
              "<h2>Audit and limitations</h2>", "<pre>" + __import__("html").escape(json.dumps(audit, indent=2)) + "</pre>",
              "</body></html>"]
    (out / "evaluation_report.html").write_text("\n".join(parts), encoding="utf-8")
    print(counts.to_string())
    print("Evaluation completed:", out)


if __name__ == "__main__":
    main()

