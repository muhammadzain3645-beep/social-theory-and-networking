"""The four released classifiers and their shared out-of-fold evaluation."""
from math import ceil, sqrt

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

MODELS = ("CNN", "Random Forest", "SVM", "KNN")


class HybridPooling(nn.Module):
    """One independent, unconstrained scalar per layer, shared across channels."""

    def __init__(self):
        super().__init__()
        self.p = nn.Parameter(torch.tensor(0.5))

    def forward(self, x):
        # Explicit zero on the right is included in the last average (75 -> 38).
        padded = F.pad(x, (0, 1)) if x.size(-1) % 2 else x
        avg = F.avg_pool1d(padded, 2, stride=2)
        maximum = F.max_pool1d(x, 2, stride=2, ceil_mode=True)
        return self.p * avg + (1 - self.p) * maximum


def make_cnn():
    model = nn.Sequential(
        nn.ConstantPad1d((3, 4), 0), nn.Conv1d(1, 16, 8), nn.ReLU(), HybridPooling(),
        nn.Conv1d(16, 24, 5, padding=2), nn.ReLU(), HybridPooling(),
        nn.Conv1d(24, 32, 3, padding=1), nn.ReLU(), HybridPooling(),
        nn.Flatten(), nn.Linear(32 * 38, 100), nn.ReLU(), nn.Linear(100, 2),
    )
    for layer in model:
        if isinstance(layer, (nn.Conv1d, nn.Linear)):
            nn.init.xavier_uniform_(layer.weight)
            nn.init.zeros_(layer.bias)
    return model


def cnn_predict(x_train, y_train, x_test, epochs, seed):
    torch.manual_seed(seed)
    model = make_cnn()
    weights = [p for name, p in model.named_parameters() if not name.endswith("bias")]
    biases = [p for name, p in model.named_parameters() if name.endswith("bias")]
    optimizer = torch.optim.Adam([{"params": weights, "weight_decay": 1e-4},
                                  {"params": biases}], lr=0.001)
    # trainNetwork's default shuffle is once. Drop the trailing incomplete batch.
    order = torch.randperm(len(y_train))
    batch_size = min(32, len(order))
    order = order[:len(order) // batch_size * batch_size]
    x = torch.from_numpy(np.ascontiguousarray(x_train, dtype=np.float32))[order, None, :]
    y = torch.from_numpy(y_train)[order]
    for epoch in range(epochs):
        for start in range(0, len(order), batch_size):
            batch = slice(start, start + batch_size)
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(x[batch]), y[batch])
            loss.backward()
            optimizer.step()
        print(f"  CNN epoch {epoch + 1}/{epochs} complete", flush=True)
    model.eval()
    with torch.inference_mode():
        test = torch.from_numpy(np.ascontiguousarray(x_test, dtype=np.float32))[:, None, :]
        probs = torch.cat([model(b).softmax(dim=1) for b in test.split(32)]).numpy()
    return probs.argmax(axis=1), probs[:, 1]


def cross_validate(data, smoke, seed, threads):
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import StratifiedKFold, train_test_split
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.svm import SVC

    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)
    indices = np.arange(len(data.labels))
    if smoke:
        indices, _ = train_test_split(indices, train_size=400, stratify=data.labels,
                                      random_state=seed)
        indices.sort()
    x, y = data.vectors[indices], data.labels[indices]
    folds = np.zeros(len(y), dtype=int)
    predictions = np.full((len(y), len(MODELS)), -1, dtype=int)
    scores = np.full(predictions.shape, np.nan)
    split = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    for fold, (train, test) in enumerate(split.split(x, y), start=1):
        print(f"Fold {fold}/5: {len(train)} train, {len(test)} test", flush=True)
        if folds[test].any() or np.intersect1d(train, test).size:
            raise RuntimeError("Overlapping folds")
        folds[test] = fold
        x_train, x_test, y_train = x[train], x[test], y[train]
        predictions[test, 0], scores[test, 0] = cnn_predict(
            x_train, y_train, x_test, 1 if smoke else 4, seed + fold
        )

        forest = RandomForestClassifier(n_estimators=30, bootstrap=True,
                                        max_features=ceil(sqrt(x_train.shape[1])),
                                        n_jobs=threads, random_state=seed + fold)
        forest.fit(x_train, y_train)
        forest_probs = forest.predict_proba(x_test)
        predictions[test, 1], scores[test, 1] = forest.classes_[forest_probs.argmax(1)], forest_probs[:, 1]

        # MATLAB fitcsvm uses the training-sample SD, unit kernel scale and (1+x'y)^3.
        mean = x_train.mean(axis=0)
        sd = x_train.std(axis=0, ddof=1)
        sd[sd == 0] = 1
        svm = SVC(C=1, kernel="poly", degree=3, gamma=1, coef0=1, cache_size=512)
        svm.fit((x_train - mean) / sd, y_train)
        x_test_scaled = (x_test - mean) / sd
        scores[test, 2] = svm.decision_function(x_test_scaled)
        predictions[test, 2] = (scores[test, 2] >= 0).astype(int)

        knn = KNeighborsClassifier(n_neighbors=3, weights="uniform", metric="euclidean",
                                   algorithm="brute", n_jobs=threads)
        knn.fit(x_train, y_train)
        knn_probs = knn.predict_proba(x_test)
        predictions[test, 3], scores[test, 3] = knn.classes_[knn_probs.argmax(1)], knn_probs[:, 1]
        print(f"  All four classifiers finished fold {fold}", flush=True)
    if not (folds.all() and np.isin(predictions, [0, 1]).all() and np.isfinite(scores).all()):
        raise RuntimeError("Incomplete out-of-fold predictions")
    return indices + 1, y, folds, predictions, scores
