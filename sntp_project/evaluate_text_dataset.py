"""Standalone supplementary test on covid19_rumordataset.csv using GloVe-300d (does not modify existing pipeline)."""
import argparse
import copy
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits

from classifiers import make_cnn
from report import save, write_rows


URL_RE = re.compile(r"https?://\S+")
TOKEN_RE = re.compile(r"[a-z0-9']+")


def clean_text(text):
    return URL_RE.sub("", str(text)).strip()


def tokenize(text):
    return TOKEN_RE.findall(clean_text(text).lower())


def load_glove_subset(glove_path, vocab):
    if glove_path.is_dir():
        glove_path = glove_path / "glove.6B.300d.txt"
    embeddings = {}
    with open(glove_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            parts = line.rstrip().split(" ")
            word = parts[0]
            if word in vocab and len(parts) == 301:
                embeddings[word] = np.asarray(parts[1:], dtype=np.float32)
    return embeddings


def embed_texts(texts, embeddings):
    out = np.zeros((len(texts), 300), dtype=np.float32)
    for i, t in enumerate(texts):
        vecs = [embeddings[w] for w in tokenize(t) if w in embeddings]
        if vecs:
            out[i] = np.mean(vecs, axis=0)
    return out


def cnn_prob(model, x):
    model.eval()
    with torch.inference_mode():
        tensor = torch.as_tensor(np.asarray(x), dtype=torch.float32)[:, None, :]
        return torch.cat([model(b).softmax(1)[:, 1] for b in tensor.split(256)]).numpy()


def train_and_eval_split(df, vectors, train_idx, val_idx, test_idx, out_dir, split_name, seed):
    out_dir.mkdir(parents=True, exist_ok=True)
    labels = df["label"].astype(int).to_numpy()
    x_train, x_val, x_test = vectors[train_idx], vectors[val_idx], vectors[test_idx]
    y_train, y_val, y_test = labels[train_idx], labels[val_idx], labels[test_idx]

    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    model = make_cnn()
    optimizer = torch.optim.Adam(
        [
            {"params": [p for n, p in model.named_parameters() if not n.endswith("bias")], "weight_decay": 1e-4},
            {"params": [p for n, p in model.named_parameters() if n.endswith("bias")]},
        ],
        lr=0.001,
    )
    pos_weight = float((y_train == 0).sum() / max(1, (y_train == 1).sum()))
    ce_weight = torch.tensor([1.0, pos_weight], dtype=torch.float32)
    best_f1, best_state, best_epoch = -1.0, None, 0
    for epoch in range(1, 20):
        model.train()
        order = rng.permutation(len(x_train))
        for start in range(0, len(order), 32):
            b = order[start : start + 32]
            optimizer.zero_grad()
            loss = torch.nn.functional.cross_entropy(
                model(torch.tensor(x_train[b], dtype=torch.float32)[:, None, :]),
                torch.tensor(y_train[b]),
                weight=ce_weight,
            )
            loss.backward()
            optimizer.step()
        val_f1 = f1_score(y_val, cnn_prob(model, x_val) >= 0.5, average="macro")
        if val_f1 > best_f1:
            best_f1, best_state, best_epoch = val_f1, copy.deepcopy(model.state_dict()), epoch
        elif epoch - best_epoch >= 3:
            break
    model.load_state_dict(best_state)

    scores = {"CNN": cnn_prob(model, x_test)}
    grids = {
        "Logistic Regression": [
            make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=2000, class_weight="balanced", random_state=seed))
            for c in (0.1, 1.0)
        ],
        "Random Forest": [
            RandomForestClassifier(n_estimators=30, max_features=18, min_samples_leaf=m, random_state=seed, n_jobs=1)
            for m in (1, 2)
        ],
        "SVM": [
            make_pipeline(StandardScaler(), SVC(C=c, kernel="poly", degree=3, gamma=1, coef0=1, cache_size=512))
            for c in (0.1, 1.0)
        ],
        "KNN": [KNeighborsClassifier(n_neighbors=k, n_jobs=2) for k in (3, 5)],
    }
    for name, candidates in grids.items():
        val_scores = []
        for cand in candidates:
            cand.fit(x_train, y_train)
            val_scores.append(f1_score(y_val, cand.predict(x_val), average="macro"))
        chosen = candidates[int(np.argmax(val_scores))]
        scores[name] = chosen.decision_function(x_test) if name == "SVM" else chosen.predict_proba(x_test)[:, 1]

    metrics = []
    for name, s in scores.items():
        pred = (s >= (0.0 if name == "SVM" else 0.5)).astype(int)
        cm = confusion_matrix(y_test, pred, labels=[0, 1])
        metrics.append(
            dict(
                split=split_name,
                model=name,
                accuracy=accuracy_score(y_test, pred),
                precision=precision_score(y_test, pred, zero_division=0),
                recall=recall_score(y_test, pred, zero_division=0),
                f1=f1_score(y_test, pred, zero_division=0),
                macro_f1=f1_score(y_test, pred, average="macro"),
                roc_auc=roc_auc_score(y_test, s),
                tn=int(cm[0, 0]),
                fp=int(cm[0, 1]),
                fn=int(cm[1, 0]),
                tp=int(cm[1, 1]),
            )
        )
    write_rows(out_dir / "classification_metrics.csv", metrics)
    return model, metrics, scores["CNN"]


def explain_and_verify_shap(df, test_idx, model, embeddings, cnn_scores, out_dir, seed):
    texts = df["clean_text"].to_numpy()
    labels = df["label"].astype(int).to_numpy()
    preds = (cnn_scores >= 0.5).astype(int)

    def predict_text(raw_list):
        feats = embed_texts(raw_list, embeddings)
        return cnn_prob(model, feats)

    chosen = []
    for lbl, prd, cat in ((1, 1, "TP"), (0, 0, "TN"), (0, 1, "FP"), (1, 0, "FN")):
        pool = np.where((labels[test_idx] == lbl) & (preds == prd))[0]
        if len(pool):
            chosen.append((int(test_idx[pool[0]]), cat, float(cnn_scores[pool[0]])))

    masker = shap.maskers.Text(r"\W+")
    explainer = shap.Explainer(predict_text, masker, seed=seed)

    shap_rows = []
    check_rows = []
    fig, axes = plt.subplots(len(chosen), 1, figsize=(10, 3.2 * max(1, len(chosen))), squeeze=False)
    for ax, (idx, cat, _) in zip(axes.flat, chosen):
        exp = explainer([texts[idx]], max_evals=300)
        vals = np.asarray(exp.values[0], dtype=float)
        tokens = [str(t).strip() for t in exp.data[0]]
        base = float(exp.base_values[0])
        pred_recalc = float(predict_text([texts[idx]])[0])
        add_residual = abs((base + float(vals.sum())) - pred_recalc)

        direction = 1 if cat in ("TP", "FP") else -1
        order = np.argsort(vals)[::-1] if direction > 0 else np.argsort(vals)
        top_tokens = [tokens[i] for i in order[:5] if tokens[i]]
        ablated_text = texts[idx]
        for tok in top_tokens[:3]:
            ablated_text = re.sub(rf"\b{re.escape(tok)}\b", "", ablated_text, flags=re.IGNORECASE)
        prob_after = float(predict_text([ablated_text])[0])

        check_rows.append(
            dict(
                row_index=idx,
                category=cat,
                true_label=int(labels[idx]),
                rumor_prob=pred_recalc,
                base_value=base,
                shap_sum=float(vals.sum()),
                additivity_residual=add_residual,
                top_words=" | ".join(top_tokens[:5]),
                prob_after_removing_top3=prob_after,
                prob_delta=prob_after - pred_recalc,
                text_preview=texts[idx][:140],
            )
        )

        non_empty = [(tokens[i], vals[i]) for i in range(len(tokens)) if tokens[i]]
        non_empty.sort(key=lambda kv: abs(kv[1]), reverse=True)
        top10 = non_empty[:10][::-1]
        if top10:
            ax.barh([k for k, _ in top10], [v for _, v in top10])
        ax.set(title=f"{cat} (row {idx}) p(rumor)={pred_recalc:.3f} [GloVe-300d]", xlabel="Word SHAP value")
        for tok, v in non_empty:
            shap_rows.append(dict(row_index=idx, category=cat, word=tok, shap=float(v)))

    save(fig, out_dir / "word_shap_examples.png")
    write_rows(out_dir / "word_shap_values.csv", shap_rows)
    write_rows(out_dir / "shap_verification.csv", check_rows)
    return check_rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=Path, default=Path(r"C:\Users\rehan\Downloads\covid19_rumordataset.csv"))
    parser.add_argument("--glove", type=Path, default=Path(r"C:\Users\rehan\Downloads\glove.6B.300d.txt"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    df = pd.read_csv(args.csv, low_memory=False)
    df = df[df["full_text"].notna() & df["label"].isin([0, 1])].copy()
    df["clean_text"] = df["full_text"].map(clean_text)
    df = df.reset_index(drop=True)

    vocab = {w for t in df["clean_text"] for w in tokenize(t)}
    embeddings = load_glove_subset(args.glove, vocab)
    vectors = embed_texts(df["clean_text"].tolist(), embeddings)
    print(f"Loaded {len(embeddings)}/{len(vocab)} vocab words from {args.glove.name}", flush=True)

    out_root = Path(__file__).resolve().parent / "outputs" / "text_dataset_check"
    out_root.mkdir(parents=True, exist_ok=True)

    with threadpool_limits(2):
        ids = np.arange(len(df))
        y = df["label"].astype(int).to_numpy()
        tr, rest = train_test_split(ids, test_size=0.3, stratify=y, random_state=args.seed)
        va, te = train_test_split(rest, test_size=0.5, stratify=y[rest], random_state=args.seed)
        model, strat_metrics, cnn_s = train_and_eval_split(
            df, vectors, tr, va, te, out_root / "stratified", "stratified", args.seed
        )
        shap_checks = explain_and_verify_shap(df, te, model, embeddings, cnn_s, out_root / "stratified", args.seed)

        df_sorted_idx = df.sort_values("datetime").index.to_numpy()
        n1, n2 = int(0.7 * len(df)), int(0.85 * len(df))
        _, chrono_metrics, _ = train_and_eval_split(
            df, vectors, df_sorted_idx[:n1], df_sorted_idx[n1:n2], df_sorted_idx[n2:], out_root / "chronological", "chronological", args.seed
        )

    summary = dict(
        embedding=f"GloVe-300d ({args.glove.name})",
        vocab_total=len(vocab),
        vocab_matched=len(embeddings),
        rows=len(df),
        label_counts=pd.Series(y).value_counts().to_dict(),
        stratified=strat_metrics,
        chronological=chrono_metrics,
        shap_checks=shap_checks,
    )
    (out_root / "summary.json").write_text(json.dumps(summary, indent=2))
    print("Saved GloVe text dataset evaluation to", out_root)


if __name__ == "__main__":
    main()
