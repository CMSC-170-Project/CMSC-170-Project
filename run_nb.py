


import json, os, sys
import numpy as np
from naive_bayes import CategoricalNB, GaussianNB, tune
from splits import spatial_split
from metrics import summarize, macro_f1

D = np.load(sys.argv[1] if len(sys.argv) > 1 else "data/dataset.npz")
X, y, names, block, l5, l25 = D["X"], D["y"].astype(int), list(D["names"]), D["block"], D["l5"], D["l25"]
SETS = {"A: lon,lat": [0, 1], "B: lon,lat+distances": list(range(len(names)))}
SEEDS = [0, 1, 2, 3, 4]


def log_dist(Xs, cols):           
    Xs = Xs.copy()
    for j, c in enumerate(cols):
        if names[c].startswith("d"):
            Xs[:, j] = np.log1p(Xs[:, j])
    return Xs


results = {}
def add(key, m): results.setdefault(key, []).append(m)

for seed in SEEDS:
    tr, va, te = spatial_split(block, y, seed=seed)
    trva = np.concatenate([tr, va])
    #baselines (no training needed except majority)
    maj = np.bincount(y[tr]).argmax()
    add("baseline: majority", summarize(y[te], np.full(len(te), maj)))
    add("baseline: copy 5-yr level", summarize(y[te], l5[te]))
    add("baseline: copy 25-yr level", summarize(y[te], l25[te]))

    for sname, cols in SETS.items():
        Xs = X[:, cols]
        # Categorical NB 
        best = (-1, None)
        for nb_ in (5, 10, 20, 30):
            k, sc = tune(lambda k: CategoricalNB(k=k, n_bins=nb_), [0.001, 0.01, 0.1, 1, 10],
                         Xs[tr], y[tr], Xs[va], y[va], macro_f1)
            if sc[k] > best[0]:
                best = (sc[k], (k, nb_))
        k, nb_ = best[1]
        m = CategoricalNB(k=k, n_bins=nb_).fit(Xs[trva], y[trva])
        r = summarize(y[te], m.predict(Xs[te])); r["params"] = {"k": k, "n_bins": nb_}
        add(f"CategoricalNB [{sname}]", r)
        #tune var_smoothing
        Xg = log_dist(Xs, cols)
        vs, _ = tune(lambda v: GaussianNB(var_smoothing=v), [1e-9, 1e-6, 1e-3, 1e-1, 1],
                     Xg[tr], y[tr], Xg[va], y[va], macro_f1)
        m = GaussianNB(var_smoothing=vs).fit(Xg[trva], y[trva])
        r = summarize(y[te], m.predict(Xg[te])); r["params"] = {"var_smoothing": vs}
        add(f"GaussianNB [{sname}]", r)

print(f"{'method':38s} {'macro-F1':>16s} {'accuracy':>16s} {'recall(high)':>14s}")
for key, runs in results.items():
    f = np.array([r["macro_f1"] for r in runs]); a = np.array([r["accuracy"] for r in runs])
    rh = np.array([r["recall"][3] for r in runs])
    print(f"{key:38s} {f.mean():8.3f} ± {f.std():5.3f} {a.mean():8.3f} ± {a.std():5.3f} {rh.mean():10.3f}")
os.makedirs("results", exist_ok=True)
json.dump(results, open("results/nb_results.json", "w"), indent=1)
print("saved results/nb_results.json")
