



# Build the feature matrix 

import utils.net
import utils.clients
import utils.http_session
import utils.transport
import utils.session
import argparse
import os
import numpy as np
from shp_reader import load_hazard_map
from labeler import HazardMap

M_LAT, M_LON0 = 110574.0, 111320.0       # metres per degree (lat) / at the equator (lon)


class NearestVertex:
    def __init__(self, P, snap=0.0005):
        key = np.floor(P[:, 0] / snap).astype(np.int64) * 1_000_003 + np.floor(P[:, 1] / snap).astype(np.int64)
        _, first = np.unique(key, return_index=True)
        V = P[first]
        V = V[np.argsort(V[:, 0])]                      #sorted by longitude for band search
        self.x, self.y = V[:, 0], V[:, 1]

    def query(self, qx, qy, radii=(1500, 5000, 15000, 60000, 250000)):
        #Exact nearest-vertex distance in metres. A distance <= R is guaranteed to lie in the +-R band, so we try growing R until the best distance found is <= R
        out = np.full(len(qx), np.inf)
        todo = np.arange(len(qx))
        for R in radii:
            if len(todo) == 0:
                break
            cl = np.cos(np.radians(qy[todo]))
            dlon = R / (M_LON0 * cl)
            lo = np.searchsorted(self.x, qx[todo] - dlon, "left")
            hi = np.searchsorted(self.x, qx[todo] + dlon, "right")
            nxt = []
            for t, c, l, h in zip(todo, cl, lo, hi):
                if h > l:
                    dx = (self.x[l:h] - qx[t]) * M_LON0 * c
                    dy = (self.y[l:h] - qy[t]) * M_LAT
                    d = np.sqrt(dx * dx + dy * dy).min()
                    if d <= R:
                        out[t] = d
                        continue
                nxt.append(t)
            todo = np.array(nxt, dtype=np.int64)
        return out


def distance_features(lon, lat, records):
    #records: the 3 records (Var 1/2/3) of one map. Returns (n, 3) distances in metres
    hm = HazardMap(records)
    cols = []
    for var in sorted(hm.levels):
        k = hm.levels.index(var)
        inside = hm.index[k].inside(lon, lat)
        d = NearestVertex(records[k]["points"]).query(lon, lat)
        d[inside] = 0.0
        cols.append(d)
    return np.stack(cols, axis=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/Flood")
    ap.add_argument("--samples", default="data/samples.npz")
    ap.add_argument("--out", default="data/dataset.npz")
    a = ap.parse_args()

    s = np.load(a.samples)
    lon, lat = s["lon"], s["lat"]
    parts, names = [lon[:, None], lat[:, None]], ["lon", "lat"]
    for yr in (5, 25):                                  #100 not included to avoid leak
        recs = load_hazard_map(f"{a.root}/{yr}yr/Laguna", f"Laguna_Flood_{yr}year", cache_dir="cache")
        parts.append(distance_features(lon, lat, recs))
        names += [f"d{yr}_L{v}" for v in (1, 2, 3)]
        print(f"{yr}-yr distances done")
    X = np.hstack(parts)
    assert np.isfinite(X).all(), "non-finite feature found"
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    np.savez_compressed(a.out, X=X, names=np.array(names), y=s["l100"], l5=s["l5"], l25=s["l25"],
                        block=s["block"])
    print(f"saved {X.shape} -> {a.out}")
    for j, n in enumerate(names):
        c = X[:, j]
        print(f"  {n:7s} min={c.min():10.1f} median={np.median(c):10.1f} max={c.max():10.1f}")


if __name__ == "__main__":
    main()