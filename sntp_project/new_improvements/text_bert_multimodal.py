"""Isolated benchmark for Improvement 1 (BERT vs GloVe) and Improvement 4 (Multimodal Fusion)."""
import ast
import copy
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits
from transformers import AutoModel, AutoTokenizer

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from classifiers import HybridPooling
from evaluate_text_dataset import clean_text, embed_texts, load_glove_subset, tokenize
from report import write_rows


def make_cnn_dim(dim):
    # Same 3-block HybridPooling 1D-CNN adapted to arbitrary input embedding length.
    out_len = ((dim + 1) // 2 + 1) // 2
    out_len = (out_len + 1) // 2
    model = nn.Sequential(
        nn.ConstantPad1d((3, 4), 0), nn.Conv1d(1, 16, 8), nn.ReLU(), HybridPooling(),
        nn.Conv1d(16, 24, 5, padding=2), nn.ReLU(), HybridPooling(),
        nn.Conv1d(24, 32, 3, padding=1), nn.ReLU(), HybridPooling(),
        nn.Flatten(), nn.Linear(32 * out_len, 100), nn.ReLU(), nn.Linear(100, 2),
    )
    for layer in model:
        if isinstance(layer, (nn.Conv1d, nn.Linear)):
            nn.init.xavier_uniform_(layer.weight)
            nn.init.zeros_(layer.bias)
    return model


def extract_bert_embeddings(texts, model_name="distilbert-base-uncased", batch_size=64):
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    bert = AutoModel.from_pretrained(model_name)
    bert.eval()
    embs = []
    with torch.inference_mode():
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            enc = tokenizer(batch, padding=True, truncation=True, max_length=96, return_tensors="pt")
            out = bert(**enc).last_hidden_state
            mask = enc["attention_mask"].unsqueeze(-1).float()
            pooled = (out * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
            embs.append(pooled.numpy())
            if (start // batch_size) % 15 == 0:
                print(f"  BERT encoded {min(start + batch_size, len(texts))}/{len(texts)}", flush=True)
    return np.vstack(embs).astype(np.float32)


def extract_user_temporal_features(df):
    rows = []
    dt = pd.to_datetime(df["datetime"], errors="coerce")
    min_dt = dt.min()
    for idx, r in df.iterrows():
        u_raw = r.get("user")
        followers = friends = statuses = verified = 0.0
        if isinstance(u_raw, str) and u_raw.startswith("{"):
            try:
                u = ast.literal_eval(u_raw)
                followers = float(u.get("followers_count", 0) or 0)
                friends = float(u.get("friends_count", 0) or 0)
                statuses = float(u.get("statuses_count", 0) or 0)
                verified = 1.0 if u.get("verified") else 0.0
            except Exception:
                pass
        rt = float(r.get("retweet_count", 0) or 0)
        fav = float(r.get("favorite_count", 0) or 0)
        is_quote = 1.0 if bool(r.get("is_quote_status")) else 0.0
        has_reply = 1.0 if pd.notna(r.get("in_reply_to_user_id")) else 0.0
        t = dt.iloc[idx]
        hour = float(t.hour) if pd.notna(t) else 0.0
        dow = float(t.dayofweek) if pd.notna(t) else 0.0
        days = float((t - min_dt).total_seconds() / 86400.0) if pd.notna(t) else 0.0
        rows.append([
            np.log1p(followers), np.log1p(friends), np.log1p(statuses), verified,
            np.log1p(rt), np.log1p(fav), is_quote, has_reply,
            np.sin(2 * np.pi * hour / 24.0), np.cos(2 * np.pi * hour / 24.0), dow / 6.0, days,
        ])
    return np.asarray(rows, dtype=np.float32)


def train_cnn_1d(x_tr, y_tr, x_va, y_va, x_te, seed):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    model = make_cnn_dim(x_tr.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)
    pos_w = float((y_tr == 0).sum() / max(1, (y_tr == 1).sum()))
    ce_w = torch.tensor([1.0, pos_w], dtype=torch.float32)
    best_f1, best_state, best_ep = -1.0, None, 0
    for ep in range(1, 20):
        model.train()
        for start in range(0, len(x_tr), 32):
            b = rng.permutation(len(x_tr))[start : start + 32] if start == 0 else None
        order = rng.permutation(len(x_tr))
        for start in range(0, len(order), 32):
            b = order[start : start + 32]
            opt.zero_grad()
            loss = nn.functional.cross_entropy(model(torch.tensor(x_tr[b])[:, None, :]), torch.tensor(y_tr[b]), weight=ce_w)
            loss.backward()
            opt.step()
        model.eval()
        with torch.inference_mode():
            vp = model(torch.tensor(x_va)[:, None, :]).softmax(1)[:, 1].numpy()
        vf1 = f1_score(y_va, vp >= 0.5, average="macro")
        if vf1 > best_f1:
            best_f1, best_state, best_ep = vf1, copy.deepcopy(model.state_dict()), ep
        elif ep - best_ep >= 4:
            break
    model.load_state_dict(best_state)
    model.eval()
    with torch.inference_mode():
        return model(torch.tensor(x_te)[:, None, :]).softmax(1)[:, 1].numpy()


class GatedMultimodalNet(nn.Module):
    def __init__(self, text_dim, meta_dim, hid=64):
        super().__init__()
        self.t_proj = nn.Sequential(nn.Linear(text_dim, hid), nn.ReLU(), nn.Dropout(0.2))
        self.m_proj = nn.Sequential(nn.Linear(meta_dim, hid), nn.ReLU(), nn.Dropout(0.2))
        self.gate = nn.Sequential(nn.Linear(hid * 2, hid), nn.Sigmoid())
        self.head = nn.Sequential(nn.Linear(hid * 2, 32), nn.ReLU(), nn.Linear(32, 2))

    def forward(self, xt, xm):
        ht = self.t_proj(xt)
        hm = self.m_proj(xm)
        g = self.gate(torch.cat([ht, hm], dim=1))
        fused = torch.cat([g * ht, (1 - g) * hm], dim=1)
        return self.head(fused)


def train_gated_fusion(xt_tr, xm_tr, y_tr, xt_va, xm_va, y_va, xt_te, xm_te, seed):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    scaler_t = StandardScaler().fit(xt_tr)
    scaler_m = StandardScaler().fit(xm_tr)
    xt_tr_s, xt_va_s, xt_te_s = scaler_t.transform(xt_tr), scaler_t.transform(xt_va), scaler_t.transform(xt_te)
    xm_tr_s, xm_va_s, xm_te_s = scaler_m.transform(xm_tr), scaler_m.transform(xm_va), scaler_m.transform(xm_te)

    model = GatedMultimodalNet(xt_tr.shape[1], xm_tr.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)
    pos_w = float((y_tr == 0).sum() / max(1, (y_tr == 1).sum()))
    ce_w = torch.tensor([1.0, pos_w], dtype=torch.float32)
    best_f1, best_state, best_ep = -1.0, None, 0
    for ep in range(1, 30):
        model.train()
        order = rng.permutation(len(y_tr))
        for start in range(0, len(order), 32):
            b = order[start : start + 32]
            opt.zero_grad()
            logits = model(torch.tensor(xt_tr_s[b], dtype=torch.float32), torch.tensor(xm_tr_s[b], dtype=torch.float32))
            loss = nn.functional.cross_entropy(logits, torch.tensor(y_tr[b]), weight=ce_w)
            loss.backward()
            opt.step()
        model.eval()
        with torch.inference_mode():
            vp = model(torch.tensor(xt_va_s, dtype=torch.float32), torch.tensor(xm_va_s, dtype=torch.float32)).softmax(1)[:, 1].numpy()
        vf1 = f1_score(y_va, vp >= 0.5, average="macro")
        if vf1 > best_f1:
            best_f1, best_state, best_ep = vf1, copy.deepcopy(model.state_dict()), ep
        elif ep - best_ep >= 5:
            break
    model.load_state_dict(best_state)
    model.eval()
    with torch.inference_mode():
        return model(torch.tensor(xt_te_s, dtype=torch.float32), torch.tensor(xm_te_s, dtype=torch.float32)).softmax(1)[:, 1].numpy()


def eval_scores(split_name, name, y_te, scores, thresh=0.5):
    pred = (scores >= thresh).astype(int)
    return dict(
        split=split_name,
        approach=name,
        accuracy=accuracy_score(y_te, pred),
        precision=precision_score(y_te, pred, zero_division=0),
        recall=recall_score(y_te, pred, zero_division=0),
        rumor_f1=f1_score(y_te, pred, zero_division=0),
        macro_f1=f1_score(y_te, pred, average="macro"),
        roc_auc=roc_auc_score(y_te, scores),
    )


def run_split(split_name, tr, va, te, glove, bert, meta, y, seed):
    rows = []
    # 1. GloVe-300d CNN (baseline from previous step)
    s_g = train_cnn_1d(glove[tr], y[tr], glove[va], y[va], glove[te], seed)
    rows.append(eval_scores(split_name, "GloVe-300d + 1D-CNN (Baseline)", y[te], s_g))

    # 2. Improvement 1: BERT-768d + 1D-CNN & Linear/SVM
    s_bc = train_cnn_1d(bert[tr], y[tr], bert[va], y[va], bert[te], seed)
    rows.append(eval_scores(split_name, "Imp1: BERT + 1D-CNN", y[te], s_bc))

    lr = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000, class_weight="balanced", random_state=seed))
    lr.fit(bert[tr], y[tr])
    rows.append(eval_scores(split_name, "Imp1: BERT + LogisticReg", y[te], lr.predict_proba(bert[te])[:, 1]))

    svm = make_pipeline(StandardScaler(), SVC(C=1.0, kernel="rbf", class_weight="balanced", probability=False, random_state=seed))
    svm.fit(bert[tr], y[tr])
    rows.append(eval_scores(split_name, "Imp1: BERT + RBF-SVM", y[te], svm.decision_function(bert[te]), thresh=0.0))

    # 3. Meta-only (User + Interaction + Temporal)
    lr_m = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000, class_weight="balanced", random_state=seed))
    lr_m.fit(meta[tr], y[tr])
    rows.append(eval_scores(split_name, "User+Temporal Meta Only", y[te], lr_m.predict_proba(meta[te])[:, 1]))

    # 4. Improvement 4: Multimodal Gated Fusion (BERT + User/Interaction + Temporal)
    s_mm = train_gated_fusion(bert[tr], meta[tr], y[tr], bert[va], meta[va], y[va], bert[te], meta[te], seed)
    rows.append(eval_scores(split_name, "Imp4: BERT + User/Temp Gated Fusion", y[te], s_mm))

    # Also test GloVe + Meta Gated Fusion
    s_gm = train_gated_fusion(glove[tr], meta[tr], y[tr], glove[va], meta[va], y[va], glove[te], meta[te], seed)
    rows.append(eval_scores(split_name, "Imp4: GloVe + User/Temp Gated Fusion", y[te], s_gm))
    return rows


def main():
    seed = 42
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    csv_path = Path(r"C:\Users\rehan\Downloads\covid19_rumordataset.csv")
    glove_path = Path(r"C:\Users\rehan\Downloads\glove.6B.300d.txt")

    df = pd.read_csv(csv_path, low_memory=False)
    df = df[df["full_text"].notna() & df["label"].isin([0, 1])].copy()
    df["clean_text"] = df["full_text"].map(clean_text)
    df = df.reset_index(drop=True)
    y = df["label"].astype(int).to_numpy()

    vocab = {w for t in df["clean_text"] for w in tokenize(t)}
    glove_map = load_glove_subset(glove_path, vocab)
    glove_vecs = embed_texts(df["clean_text"].tolist(), glove_map)
    print("Extracting DistilBERT embeddings...", flush=True)
    bert_vecs = extract_bert_embeddings(df["clean_text"].tolist())
    meta_vecs = extract_user_temporal_features(df)

    out_dir = Path(__file__).resolve().parent.parent / "outputs" / "new_improvements"
    out_dir.mkdir(parents=True, exist_ok=True)

    with threadpool_limits(2):
        ids = np.arange(len(df))
        tr, rest = train_test_split(ids, test_size=0.3, stratify=y, random_state=seed)
        va, te = train_test_split(rest, test_size=0.5, stratify=y[rest], random_state=seed)
        strat_rows = run_split("stratified", tr, va, te, glove_vecs, bert_vecs, meta_vecs, y, seed)

        c_idx = df.sort_values("datetime").index.to_numpy()
        n1, n2 = int(0.7 * len(df)), int(0.85 * len(df))
        chrono_rows = run_split("chronological", c_idx[:n1], c_idx[n1:n2], c_idx[n2:], glove_vecs, bert_vecs, meta_vecs, y, seed)

    all_rows = strat_rows + chrono_rows
    write_rows(out_dir / "bert_and_multimodal_results.csv", all_rows)
    print("Saved BERT + Multimodal results to", out_dir / "bert_and_multimodal_results.csv")


if __name__ == "__main__":
    main()
