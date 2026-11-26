"""Compare saved held-out classifiers and fixed 3-neighbor KNN on their shared split."""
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
from sklearn.metrics import (
    accuracy_score, confusion_matrix, f1_score, precision_score,
    recall_score, roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from threadpoolctl import threadpool_limits

from classifiers import make_cnn
from dataset import DEFAULT_DATA, load_data
from proposed_experiment import probability
from report import save


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--run-dir", type=Path, default=Path(__file__).resolve().parent / "outputs" / "proposed_full")
    args = parser.parse_args()
    source = args.run_dir.resolve()
    data = load_data(args.data_dir)
    config = json.loads((source / "config.json").read_text())
    assert not config["smoke"]
    seed = config["seed"]
    splits = pd.read_csv(source / "splits.csv")
    assert splits.MessageID.is_unique
    np.testing.assert_array_equal(np.sort(splits.MessageID), np.arange(1, len(data.labels)+1))
    train, rest = train_test_split(np.arange(len(data.labels)), test_size=.3,
                                   stratify=data.labels, random_state=seed)
    validation, test = train_test_split(rest, test_size=.5, stratify=data.labels[rest], random_state=seed)
    for name, ids in (("train", train), ("validation", validation), ("test", test)):
        np.testing.assert_array_equal(splits.loc[splits.split == name, "MessageID"], ids+1)
    assert not set(train) & set(validation) and not set(test) & (set(train) | set(validation))
    saved_predictions = pd.read_csv(source / "predictions.csv")
    saved_metrics = pd.read_csv(source / "classification_metrics.csv").set_index("model")
    subsets = {}
    for name in ("CNN", "Logistic Regression", "Random Forest", "SVM"):
        subset = saved_predictions[saved_predictions.model == name].copy()
        assert subset.MessageID.is_unique
        np.testing.assert_array_equal(subset.MessageID, test+1)
        np.testing.assert_array_equal(subset.label, data.labels[test])
        assert np.isfinite(subset.score).all()
        np.testing.assert_array_equal(subset.prediction,
                                      subset.score >= (0 if name == "SVM" else .5))
        subsets[name] = subset
    torch.set_num_threads(2)
    with threadpool_limits(2):
        cnn = make_cnn()
        cnn.load_state_dict(torch.load(source / "cnn.pt", map_location="cpu", weights_only=True))
        np.testing.assert_allclose(probability(cnn, data.vectors[test]), subsets["CNN"].score,
                                   atol=1e-7, rtol=1e-6)
        # Fixed k=3 was requested before this evaluation. Test labels select no settings.
        knn = KNeighborsClassifier(n_neighbors=3, weights="uniform", metric="euclidean",
                                   algorithm="brute", n_jobs=2)
        knn.fit(data.vectors[train], data.labels[train])
        validation_prediction = knn.predict(data.vectors[validation])
        score = knn.predict_proba(data.vectors[test])[:, 1]
    subsets["3-neighbor KNN"] = pd.DataFrame(dict(
        model="3-neighbor KNN", MessageID=test+1, label=data.labels[test],
        prediction=(score >= .5).astype(int), score=score))
    rows, matrices = [], {}
    for name, subset in subsets.items():
        y, pred, score = subset.label, subset.prediction, subset.score
        cm = confusion_matrix(y, pred, labels=[0, 1])
        row = dict(model=name, test_messages=len(test), accuracy=accuracy_score(y, pred),
                   rumor_precision=precision_score(y, pred, zero_division=0),
                   rumor_recall=recall_score(y, pred), rumor_f1=f1_score(y, pred),
                   macro_f1=f1_score(y, pred, average="macro"), roc_auc=roc_auc_score(y, score),
                   tn=int(cm[0,0]), fp=int(cm[0,1]), fn=int(cm[1,0]), tp=int(cm[1,1]))
        if name != "3-neighbor KNN":
            mapping = dict(rumor_precision="precision", rumor_recall="recall", rumor_f1="f1")
            for key in ("accuracy", "rumor_precision", "rumor_recall", "rumor_f1", "macro_f1", "roc_auc", "tn", "fp", "fn", "tp"):
                np.testing.assert_allclose(row[key], saved_metrics.loc[name, mapping.get(key, key)])
        matrices[name] = cm
        rows.append(row)
    out = Path(__file__).resolve().parent / "outputs" / ("classifier_comparison_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    out.mkdir()
    shutil.copy2(source / "splits.csv", out / "splits.csv")
    shutil.copy2(source / "model_selection.csv", out / "original_model_selection.csv")
    pd.DataFrame(rows).to_csv(out / "classifier_comparison.csv", index=False)
    pd.concat(list(subsets.values()), ignore_index=True).to_csv(out / "test_predictions.csv", index=False)
    for name, cm in matrices.items():
        filename = name.lower().replace(" ", "_")
        pd.DataFrame(cm, index=["true_authentic", "true_rumor"],
                     columns=["predicted_authentic", "predicted_rumor"]).to_csv(out / (filename + "_confusion.csv"))
        fig, ax = plt.subplots(figsize=(5,4), constrained_layout=True)
        ax.imshow(cm, cmap="Blues")
        for (i,j), value in np.ndenumerate(cm):
            ax.text(j,i,str(value),ha="center",va="center")
        ax.set(title=name, xlabel="Predicted class", ylabel="True class",
               xticks=[0,1], yticks=[0,1], xticklabels=["Authentic","Rumor"], yticklabels=["Authentic","Rumor"])
        save(fig, out / (filename + "_confusion.png"))
    best = max(rows, key=lambda row: row["macro_f1"])
    metadata = dict(seed=seed, train_messages=len(train), validation_messages=len(validation),
                    test_messages=len(test), source_run=str(source),
                    reused_models=list(subsets)[:4], newly_evaluated="Fixed 3-neighbor KNN, fitted on training only",
                    best_macro_f1_model=best["model"], best_macro_f1=best["macro_f1"],
                    knn_validation_macro_f1=f1_score(data.labels[validation], validation_prediction, average="macro"),
                    previous_knn="Previous proposed experiment selected k=5. Those predictions were excluded.",
                    preprocessing="Source review: LR/SVM scalers fit inside pipelines on train only; CNN/RF/KNN use supplied vectors directly.",
                    selection="Source review: validation macro-F1 selects LR/RF/SVM candidates and CNN epoch. Fixed k=3 is user-specified. Test data is scored after selection.",
                    provenance_limit="Classical fitted models were not serialized. Reused predictions verified against saved IDs/real labels/metrics and source selection records; CNN checkpoint verified directly.",
                    source_hashes={name: hashlib.sha256((source/name).read_bytes()).hexdigest()
                                   for name in ("splits.csv","predictions.csv","classification_metrics.csv","model_selection.csv","cnn.pt")})
    (out / "verification.json").write_text(json.dumps(metadata, indent=2))
    print(pd.DataFrame(rows).to_string(index=False))
    print("Highest macro-F1:", best["model"], best["macro_f1"])
    print("Saved:", out)


if __name__ == "__main__":
    main()

