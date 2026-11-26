"""Aggregate held-out predictions, write CSV and draw the released comparisons."""
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def write_rows(path, rows):
    with path.open("w", encoding="utf-8", newline="") as dest:
        writer = csv.DictWriter(dest, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save(fig, path):
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def hard_label_curve(y, pred):
    from sklearn.metrics import roc_curve

    # makeROC.m concatenates two one-vs-rest curves and sorts each axis.
    curves = [roc_curve(y == c, pred == c, drop_intermediate=False)[:2] for c in (0, 1)]
    return tuple(np.r_[np.sort(np.concatenate(axis)), 1.0] for axis in zip(*curves))


def classifier_report(out, message_ids, y, folds, predictions, scores):
    from sklearn.metrics import auc, confusion_matrix, matthews_corrcoef, roc_curve
    from classifiers import MODELS

    rows = []
    roc_fig, roc_axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    cm_fig, cm_axes = plt.subplots(2, 2, figsize=(7, 6), constrained_layout=True)
    for i, name in enumerate(MODELS):
        pred = predictions[:, i]
        cm = confusion_matrix(y, pred, labels=[0, 1])
        tn, fp, fn, tp = map(int, cm.ravel())
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn)
        f1 = 2 * tp / (2 * tp + fp + fn)
        # sens_spec.m substitutes one for NaN after computing its harmonic mean.
        released_precision = precision if tp + fp else 1.0
        released_f1 = f1 if tp else 1.0
        mcc = matthews_corrcoef(y, pred)
        released_mcc = mcc if (tp + fp) and (tn + fn) else float("nan")
        fpr, tpr, _ = roc_curve(y, scores[:, i])
        hard_fpr, hard_tpr = hard_label_curve(y, pred)
        rows.append(dict(model=name, messages=len(y), tn=tn, fp=fp, fn=fn, tp=tp,
                         accuracy=(tp + tn) / len(y), precision=precision, recall=recall,
                         f1=f1, mcc=mcc, released_precision=released_precision,
                         released_f1=released_f1, released_mcc=released_mcc,
                         released_csi=precision + recall - 1 if tp + fp else float("nan"),
                         score_auc=auc(fpr, tpr), released_hard_auc=auc(hard_fpr, hard_tpr)))
        for ax, abscissa, ordinate in zip(roc_axes, (fpr, hard_fpr), (tpr, hard_tpr)):
            ax.plot(abscissa, ordinate, label=f"{name} ({auc(abscissa, ordinate):.3f})")

        ax = cm_axes.flat[i]
        pct = cm.T / cm.sum(axis=1)[None, :] * 100
        ax.imshow(pct, vmin=0, vmax=100, cmap="Blues")
        for (r, c), count in np.ndenumerate(cm.T):
            ax.text(c, r, f"{count:,}\n{pct[r, c]:.1f}%", ha="center", va="center",
                    color="white" if pct[r, c] > 55 else "black")
        ax.set(title=name, xlabel="True class", ylabel="Predicted class",
               xticks=[0, 1], yticks=[0, 1], xticklabels=["Real", "Rumor"], yticklabels=["Real", "Rumor"])
    write_rows(out / "classification_metrics.csv", rows)
    with (out / "predictions.csv").open("w", encoding="utf-8", newline="") as dest:
        writer = csv.writer(dest)
        fields = [v for name in MODELS for v in (name + "_prediction", name + "_score")]
        writer.writerow(["MessageID", "fold", "label", *fields])
        for i in range(len(y)):
            outputs = [v for pair in zip(predictions[i], scores[i]) for v in pair]
            writer.writerow([message_ids[i], folds[i], y[i], *outputs])
    for ax, title in zip(roc_axes, ("Rumor scores", "Released hard-label ROC")):
        ax.plot([0, 1], [0, 1], linestyle=":", color="grey")
        ax.set(title=title, xlabel="False positive rate", ylabel="True positive rate", aspect="equal")
        ax.legend(fontsize=8)
    save(roc_fig, out / "roc.png")
    save(cm_fig, out / "confusion_matrices.png")

    fig, axes = plt.subplots(1, 3, figsize=(12, 4), constrained_layout=True)
    groups = [("accuracy",), ("precision", "recall", "f1"), ("mcc", "released_csi", "released_hard_auc")]
    for ax, keys in zip(axes, groups):
        width = 0.8 / len(keys)
        for j, key in enumerate(keys):
            offsets = np.arange(4) + (j - (len(keys) - 1) / 2) * width
            ax.bar(offsets, [row[key] for row in rows], width=width, label=key.replace("released_", ""))
        ax.set_xticks(range(4), MODELS, rotation=25, ha="right")
        ax.set_ylim(min(0, ax.get_ylim()[0]), 1.05)
        ax.legend(fontsize=8)
    save(fig, out / "classification.png")


def ranking_plot(out, metrics):
    fig, axes = plt.subplots(2, 3, figsize=(12, 7), constrained_layout=True)
    keys = ("precision", "recall", "f1", "precision", "released_recall", "released_f1")
    for ax, key in zip(axes.flat, keys):
        for limit in (1, 2, 3):
            group = [r for r in metrics if r["period_limit"] == limit]
            ax.plot([r["k"] for r in group], [r[key] for r in group], marker="o",
                    label=f"PeriodID <= {limit}")
        ax.set(title=key.replace("released_", "").upper() + "@K", xlabel="Top K users")
        ax.grid(alpha=.25)
        ax.legend(fontsize=8)
    axes[0, 0].set_ylabel("Standard metrics")
    axes[1, 0].set_ylabel("Released metrics")
    save(fig, out / "ranking.png")
