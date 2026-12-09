


#Spatial train/val/test splits
import numpy as np


def spatial_split(block, y, fractions=(0.6, 0.2, 0.2), seed=0, tries=300):
  
    ub, inv = np.unique(block, return_inverse=True)
    classes = np.unique(y)
    M = np.zeros((len(ub), len(classes)))                  # class counts per block
    np.add.at(M, (inv, np.searchsorted(classes, y)), 1)
    sizes, T, N = M.sum(1), M.sum(0), len(y)
    cuts, fr = np.cumsum(fractions)[:-1], np.array(fractions)[:, None]
    rng, best, best_err = np.random.default_rng(seed), None, np.inf
    for _ in range(tries):
        order = rng.permutation(len(ub))
        cs = np.cumsum(sizes[order]) / N
        split = np.empty(len(ub), dtype=int)
        split[order] = np.searchsorted(cuts, cs - sizes[order] / (2 * N))
        S = np.stack([M[split == s].sum(0) for s in range(3)])
        err = (((S - fr * T[None, :]) / T[None, :]) ** 2).sum()
        if err < best_err:
            best, best_err = split, err
    pt = best[inv]
    return tuple(np.where(pt == s)[0] for s in range(3))


def spatial_kfold(block, k=5, seed=0):

    ub, inv = np.unique(block, return_inverse=True)
    fold_of_block = np.random.default_rng(seed).permutation(len(ub)) % k
    f = fold_of_block[inv]
    for i in range(k):
        yield np.where(f != i)[0], np.where(f == i)[0]