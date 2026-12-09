

import numpy as np


def _softmax_rows(log_scores):
    #exp(score) / sum(exp(score)) per row
    m = log_scores.max(axis=1, keepdims=True)
    e = np.exp(log_scores - m)
    return e / e.sum(axis=1, keepdims=True)


class QuantileBinner:
  
    def __init__(self, n_bins=10):
        self.n_bins = n_bins

    def fit(self, X):
        qs = np.linspace(0, 1, self.n_bins + 1)[1:-1]
        # unique() drops duplicate edges (e.g. many zero distances)
        self.edges_ = [np.unique(np.quantile(X[:, j], qs)) for j in range(X.shape[1])]
        self.sizes_ = [len(e) + 1 for e in self.edges_]  # B_j
        return self

    def transform(self, X):
        out = np.empty(X.shape, dtype=np.int64)
        for j, e in enumerate(self.edges_):
            out[:, j] = np.searchsorted(e, X[:, j], side="right")
        return out


class CategoricalNB:
    
    def __init__(self, k=1.0, n_bins=10):
        self.k, self.n_bins = k, n_bins

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        C, N = len(self.classes_), len(y)
        self.binner_ = QuantileBinner(self.n_bins).fit(X)
        Xb = self.binner_.transform(X)
        n_c = np.array([(y == c).sum() for c in self.classes_], dtype=float)
        self.log_prior_ = np.log((n_c + self.k) / (N + self.k * C))
        self.log_lik_ = []
        for j, B in enumerate(self.binner_.sizes_):
            counts = np.zeros((C, B))
            for i, c in enumerate(self.classes_):
                counts[i] = np.bincount(Xb[y == c, j], minlength=B)
            self.log_lik_.append(np.log((counts + self.k) / (n_c[:, None] + self.k * B)))
        return self

    def log_scores(self, X):
        Xb = self.binner_.transform(X)
        s = np.tile(self.log_prior_, (len(X), 1))
        for j, ll in enumerate(self.log_lik_):
            s += ll[:, Xb[:, j]].T
        return s

    def predict_proba(self, X):
        return _softmax_rows(self.log_scores(X))

    def predict(self, X):
        return self.classes_[np.argmax(self.log_scores(X), axis=1)]


class GaussianNB:
    #Per-class Gaussian likelihoods
    def __init__(self, var_smoothing=1e-9):
        self.var_smoothing = var_smoothing

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        N = len(y)
        eps = self.var_smoothing * X.var(axis=0).max()
        self.mean_ = np.array([X[y == c].mean(axis=0) for c in self.classes_])
        self.var_ = np.array([X[y == c].var(axis=0) for c in self.classes_]) + eps
        self.log_prior_ = np.log(np.array([(y == c).sum() for c in self.classes_]) / N)
        return self

    def log_scores(self, X):
        s = np.empty((len(X), len(self.classes_)))
        for i in range(len(self.classes_)):
            ll = -0.5 * np.sum(np.log(2 * np.pi * self.var_[i])
                               + (X - self.mean_[i]) ** 2 / self.var_[i], axis=1)
            s[:, i] = self.log_prior_[i] + ll
        return s

    def predict_proba(self, X):
        return _softmax_rows(self.log_scores(X))

    def predict(self, X):
        return self.classes_[np.argmax(self.log_scores(X), axis=1)]


def tune(make_model, grid, X_tr, y_tr, X_val, y_val, metric):
    
    scores = {g: metric(y_val, make_model(g).fit(X_tr, y_tr).predict(X_val)) for g in grid}
    return max(scores, key=scores.get), scores


if __name__ == "__main__":
    
    rng = np.random.default_rng(0)
    def blobs(n):
        y = rng.integers(0, 4, n)
        X = rng.normal(size=(n, 6)) + y[:, None] * 1.0
        return X, y
    Xtr, ytr = blobs(4000); Xte, yte = blobs(1000)

    def macro_f1(yt, yp):
        f = []
        for c in np.unique(yt):
            tp = np.sum((yp == c) & (yt == c)); fp = np.sum((yp == c) & (yt != c)); fn = np.sum((yp != c) & (yt == c))
            p = tp / (tp + fp) if tp + fp else 0; r = tp / (tp + fn) if tp + fn else 0
            f.append(2 * p * r / (p + r) if p + r else 0)
        return float(np.mean(f))

    for name, m in [("CategoricalNB", CategoricalNB(k=1.0)), ("GaussianNB", GaussianNB())]:
        m.fit(Xtr, ytr); pred = m.predict(Xte); P = m.predict_proba(Xte)
        assert np.allclose(P.sum(axis=1), 1) and np.isfinite(m.log_scores(Xte)).all()
        print(f"{name}: acc={np.mean(pred == yte):.3f} macroF1={macro_f1(yte, pred):.3f} (majority baseline ~0.25)")

    # smoothing check
    nb = CategoricalNB(k=1.0, n_bins=5).fit(Xtr[ytr < 2], ytr[ytr < 2])
    assert np.isfinite(nb.log_lik_[0]).all(); print("smoothing ok: no zero probabilities")

    best, sc = tune(lambda k: CategoricalNB(k=k), [0.001, 0.01, 0.1, 1, 10], Xtr[:3000], ytr[:3000], Xtr[3000:], ytr[3000:], macro_f1)
    print("tuned k:", best, {g: round(s, 3) for g, s in sc.items()})