


#Evaluation metrics 
import numpy as np


def confusion_matrix(y_true, y_pred, n_classes=4):
    cm = np.zeros((n_classes, n_classes), dtype=np.int64)
    np.add.at(cm, (np.asarray(y_true, int), np.asarray(y_pred, int)), 1)
    return cm


def per_class_prf(cm):
    #pper class precision
    tp = np.diag(cm).astype(float)
    fp, fn = cm.sum(0) - tp, cm.sum(1) - tp
    p = np.divide(tp, tp + fp, out=np.zeros_like(tp), where=(tp + fp) > 0)
    r = np.divide(tp, tp + fn, out=np.zeros_like(tp), where=(tp + fn) > 0)
    f = np.divide(2 * p * r, p + r, out=np.zeros_like(tp), where=(p + r) > 0)
    return p, r, f


def accuracy(y_true, y_pred):
    return float(np.mean(np.asarray(y_true) == np.asarray(y_pred)))


def macro_f1(y_true, y_pred, n_classes=4):
    return float(per_class_prf(confusion_matrix(y_true, y_pred, n_classes))[2].mean())


def summarize(y_true, y_pred, n_classes=4):
    cm = confusion_matrix(y_true, y_pred, n_classes)
    p, r, f = per_class_prf(cm)
    return {"accuracy": accuracy(y_true, y_pred), "macro_f1": float(f.mean()),
            "precision": p.tolist(), "recall": r.tolist(), "f1": f.tolist(), "confusion": cm.tolist()}