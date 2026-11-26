"""Export verified or newly computed SHAP explanations for held-out CNN examples."""
import argparse
import hashlib
import json
import shutil
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from classifiers import make_cnn
from dataset import DEFAULT_DATA, load_data
from proposed_experiment import probability
from report import save


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--run-dir", type=Path, default=Path(__file__).resolve().parent / "outputs" / "proposed_full")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    source = args.run_dir.resolve()
    config = json.loads((source / "config.json").read_text())
    assert not config["smoke"], "Use the saved full 70/15/15 experiment."
    data = load_data(args.data_dir)
    splits = pd.read_csv(source / "splits.csv")
    assert splits.MessageID.is_unique
    training_ids = splits.loc[splits.split == "train", "MessageID"].to_numpy(dtype=int)
    test_ids = set(splits.loc[splits.split == "test", "MessageID"])
    assert not set(training_ids) & test_ids
    predictions = pd.read_csv(source / "predictions.csv")
    cnn_predictions = predictions[predictions.model == "CNN"].copy()
    assert cnn_predictions.MessageID.is_unique and set(cnn_predictions.MessageID) == test_ids
    np.testing.assert_array_equal(cnn_predictions.label, data.labels[cnn_predictions.MessageID.values - 1])
    np.testing.assert_array_equal(cnn_predictions.prediction, cnn_predictions.score >= .5)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    model = make_cnn()
    model.load_state_dict(torch.load(source / "cnn.pt", map_location="cpu", weights_only=True))
    rng = np.random.default_rng(args.seed)
    if (source / "background.csv").exists():
        background_ids = pd.read_csv(source / "background.csv").MessageID.to_numpy(dtype=int)
    else:
        background_ids = rng.choice(training_ids, size=min(8, len(training_ids)), replace=False)
    assert len(set(background_ids)) == len(background_ids)
    assert set(background_ids) <= set(training_ids)
    background = data.vectors[background_ids - 1]
    if (source / "shap_background.npy").exists():
        np.testing.assert_array_equal(np.load(source / "shap_background.npy"), background)
    saved = pd.read_csv(source / "shap_values.csv") if (source / "shap_values.csv").exists() else pd.DataFrame()
    out = Path(__file__).resolve().parent / "outputs" / ("shap_examples_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    out.mkdir()
    rows, coverage, attributions = [], [], []
    with threadpool_limits(2):
        expected_base = float(probability(model, background).mean())
        np.testing.assert_allclose(probability(model, data.vectors[cnn_predictions.MessageID.values - 1]),
                                   cnn_predictions.score, atol=1e-7, rtol=1e-6)
        for true, pred, category in ((1, 1, "TP"), (0, 0, "TN"), (0, 1, "FP"), (1, 0, "FN")):
            pool = cnn_predictions[(cnn_predictions.label == true) & (cnn_predictions.prediction == pred)]
            if pool.empty:
                coverage.append(dict(category=category, available_test_examples=0, selected=0))
                continue
            verified = {}
            # Prefer already explained examples after validating against the actual
            # checkpoint, input vector, training background and additive output.
            if not saved.empty:
                for message in sorted(set(saved.loc[saved.category == category, "MessageID"]) & set(pool.MessageID)):
                    group = saved[saved.MessageID == message].sort_values("dimension")
                    try:
                        np.testing.assert_array_equal(group.dimension, np.arange(1, 301))
                        np.testing.assert_allclose(group.value, data.vectors[message - 1], rtol=1e-8)
                        score = float(pool.loc[pool.MessageID == message, "score"].iloc[0])
                        np.testing.assert_allclose(group.rumor_probability, score, atol=1e-7, rtol=1e-6)
                        np.testing.assert_allclose(group.base_value, expected_base, atol=1e-6)
                        assert np.isfinite(group.shap).all()
                        assert abs(float(group.base_value.iloc[0] + group.shap.sum() - score)) < 1e-5
                        verified[int(message)] = group
                    except AssertionError:
                        continue
            if verified:
                message = int(rng.choice(sorted(verified)))
                group = verified[message].copy()
                origin = "reused_verified_SHAP"
            else:
                import shap
                message = int(rng.choice(sorted(pool.MessageID)))
                explainer = shap.Explainer(lambda x: probability(model, x),
                                          shap.maskers.Independent(background),
                                          algorithm="permutation", seed=args.seed)
                explanation = explainer(data.vectors[message - 1:message], max_evals=601, batch_size=64)
                group = pd.DataFrame(dict(MessageID=message, category=category, dimension=np.arange(1, 301),
                    value=data.vectors[message - 1], shap=explanation.values[0],
                    base_value=float(explanation.base_values[0]),
                    rumor_probability=float(probability(model, data.vectors[message-1:message])[0])))
                origin = "new_permutation_SHAP"
            prediction = pool[pool.MessageID == message].iloc[0]
            residual = float(group.base_value.iloc[0] + group.shap.sum() - prediction.score)
            assert abs(residual) < 1e-5
            filename = f"{category}_MessageID_{message}.png"
            top = group.iloc[np.argsort(np.abs(group.shap.values))[-20:]]
            fig, ax = plt.subplots(figsize=(9, 7), constrained_layout=True)
            ax.barh(top.dimension.astype(str), top.shap,
                    color=np.where(top.shap.values >= 0, "#bb3344", "#3377aa"))
            ax.axvline(0, color="grey", linewidth=.8)
            ax.set(title=f"{category} | MessageID {message} | true={true}, predicted={pred}\n"
                         f"Rumor probability={prediction.score:.8f}; background={expected_base:.6f}",
                   xlabel="SHAP contribution to CNN rumor probability (top 20 of 300 dimensions)",
                   ylabel="GloVe embedding dimension")
            save(fig, out / filename)
            rows.append(dict(category=category, MessageID=message, true_label=true, predicted_label=pred,
                             rumor_probability=float(prediction.score), plot_path=filename,
                             shap_source=origin, additivity_residual=residual))
            coverage.append(dict(category=category, available_test_examples=len(pool), selected=1))
            attributions.append(group)
    pd.DataFrame(rows).to_csv(out / "examples.csv", index=False)
    pd.DataFrame(coverage).to_csv(out / "category_availability.csv", index=False)
    pd.concat(attributions, ignore_index=True).to_csv(out / "shap_values.csv", index=False)
    pd.DataFrame(dict(MessageID=background_ids)).to_csv(out / "background.csv", index=False)
    np.save(out / "shap_background.npy", background)
    shutil.copy2(source / "splits.csv", out / "splits.csv")
    metadata = dict(seed=args.seed, source_run=str(source), explained_output="CNN rumor probability",
        labels={"0": "authentic", "1": "rumor"}, feature_labels="GloVe embedding dimensions 1-300",
        plot_path_base="Relative to examples.csv's directory",
        background_training_only=True, background_messages=len(background_ids),
        selection="Seeded choice among available verified SHAP examples per category; otherwise seeded choice from the test category.",
        category_availability=coverage, generated=sum(r["shap_source"] != "reused_verified_SHAP" for r in rows),
        reused=sum(r["shap_source"] == "reused_verified_SHAP" for r in rows),
        checkpoint_sha256=hashlib.sha256((source / "cnn.pt").read_bytes()).hexdigest(),
        prediction_sha256=hashlib.sha256((source / "predictions.csv").read_bytes()).hexdigest())
    (out / "verification.json").write_text(json.dumps(metadata, indent=2))
    print(pd.DataFrame(rows)[["category", "MessageID", "true_label", "predicted_label", "rumor_probability", "shap_source"]].to_string(index=False))
    print(pd.DataFrame(coverage).to_string(index=False))
    print("Saved:", out)


if __name__ == "__main__":
    main()

