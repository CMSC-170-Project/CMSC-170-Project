import numpy as np

DEFAULT_LABELS = (1, 2, 3)


def confusion_matrix(y_true, y_pred, labels=DEFAULT_LABELS):
    label_to_idx = {int(lbl): i for i, lbl in enumerate(labels)}
    cm = np.zeros((len(labels), len(labels)), dtype=np.int64)
    for yt, yp in zip(y_true, y_pred):
        cm[label_to_idx[int(yt)], label_to_idx[int(yp)]] += 1
    return cm


def per_class_prf(cm):
    tp = np.diag(cm).astype(float)
    fp, fn = cm.sum(0) - tp, cm.sum(1) - tp
    p = np.divide(tp, tp + fp, out=np.zeros_like(tp), where=(tp + fp) > 0)
    r = np.divide(tp, tp + fn, out=np.zeros_like(tp), where=(tp + fn) > 0)
    f = np.divide(2 * p * r, p + r, out=np.zeros_like(tp), where=(p + r) > 0)
    return p, r, f


def accuracy(y_true, y_pred):
    return float(np.mean(np.asarray(y_true) == np.asarray(y_pred)))


def macro_f1(y_true, y_pred, labels=DEFAULT_LABELS):
    return float(per_class_prf(confusion_matrix(y_true, y_pred, labels))[2].mean())


def summarize(y_true, y_pred, labels=DEFAULT_LABELS):
    cm = confusion_matrix(y_true, y_pred, labels)
    p, r, f = per_class_prf(cm)
    return {
        "labels": list(labels),
        "accuracy": accuracy(y_true, y_pred),
        "macro_precision": float(p.mean()),
        "macro_recall": float(r.mean()),
        "macro_f1": float(f.mean()),
        "precision": p.tolist(),
        "recall": r.tolist(),
        "f1": f.tolist(),
        "confusion": cm.tolist(),
    }