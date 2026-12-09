

import numpy as np


class _RecordIndex:
    def __init__(self, record, n_strips=2000):
        P, parts = record["points"], record["parts"]
        n = len(P)
        ends = np.append(parts[1:], n)               # exclusive end of each ring
        valid = np.ones(n - 1, dtype=bool)
        valid[ends[:-1] - 1] = False                 #no edge between two rings
        i = np.arange(n - 1)[valid]
        x1, y1, x2, y2 = P[i, 0], P[i, 1], P[i + 1, 0], P[i + 1, 1]
        keep = y1 != y2                             
        x1, y1, x2, y2 = x1[keep], y1[keep], x2[keep], y2[keep]
        self.x1, self.y1, self.y2 = x1, y1, y2
        self.slope = (x2 - x1) / (y2 - y1)

        ylo, yhi = np.minimum(y1, y2), np.maximum(y1, y2)
        self.S, self.y0 = n_strips, ylo.min()
        self.h = (yhi.max() - self.y0) / n_strips * (1 + 1e-9)
        s_lo = np.clip(((ylo - self.y0) / self.h).astype(np.int64), 0, n_strips - 1)
        s_hi = np.clip(((yhi - self.y0) / self.h).astype(np.int64), 0, n_strips - 1)
        cnt = s_hi - s_lo + 1
        eid = np.repeat(np.arange(len(x1)), cnt)     #an edge is listed in every strip it spans
        sid = np.repeat(s_lo, cnt) + (np.arange(cnt.sum()) - np.repeat(np.cumsum(cnt) - cnt, cnt))
        order = np.argsort(sid, kind="stable")
        self.eid, self.bounds = eid[order], np.searchsorted(sid[order], np.arange(n_strips + 1))
        self.ymax = yhi.max()

    def inside(self, px, py, chunk=2000):
        out = np.zeros(len(px), dtype=bool)
        ok = (py >= self.y0) & (py <= self.ymax)
        strip = np.clip(((py - self.y0) / self.h).astype(np.int64), 0, self.S - 1)
        strip[~ok] = -1
        order = np.argsort(strip, kind="stable")
        s_sorted = strip[order]
        for s in np.unique(s_sorted):
            if s < 0:
                continue
            lo, hi = np.searchsorted(s_sorted, [s, s + 1])
            e = self.eid[self.bounds[s]:self.bounds[s + 1]]
            if len(e) == 0:
                continue
            ex1, ey1, ey2, esl = self.x1[e], self.y1[e], self.y2[e], self.slope[e]
            for a in range(lo, hi, chunk):
                idx = order[a:min(a + chunk, hi)]
                x, y = px[idx][:, None], py[idx][:, None]
                crosses = (ey1[None, :] > y) != (ey2[None, :] > y)
                xint = ex1[None, :] + (y - ey1[None, :]) * esl[None, :]
                out[idx] = ((crosses & (xint > x)).sum(axis=1) % 2) == 1
        return out


class HazardMap:
    
    def __init__(self, records):
        self.levels = [int(r["var"]) for r in records]
        self.index = [_RecordIndex(r) for r in records]

    def label(self, lon, lat):
        #Hazard level per point: 0 = outside all polygons, else Var, Returns (levels, n_overlapping) 
        lon, lat = np.asarray(lon, float), np.asarray(lat, float)
        level = np.zeros(len(lon), dtype=np.int8)
        hits = np.zeros(len(lon), dtype=np.int8)
        for var, idx in sorted(zip(self.levels, self.index), key=lambda t: t[0]):
            m = idx.inside(lon, lat)
            level[m] = var
            hits += m
        return level, int((hits > 1).sum())


def _brute_inside(record, px, py): # Slow reference: ring-by-ring even-odd test. Used only to verify the index.
    P, parts = record["points"], record["parts"]
    ends = np.append(parts[1:], len(P))
    cnt = np.zeros(len(px), dtype=np.int64)
    for s, e in zip(parts, ends):
        r = P[s:e]
        x1, y1, x2, y2 = r[:-1, 0], r[:-1, 1], r[1:, 0], r[1:, 1]
        m = y1 != y2
        x1, y1, x2, y2 = x1[m], y1[m], x2[m], y2[m]
        if len(x1) == 0:
            continue
        y = py[:, None]
        c = (y1[None] > y) != (y2[None] > y)
        xi = x1[None] + (y - y1[None]) * (x2 - x1)[None] / (y2 - y1)[None]
        cnt += (c & (xi > px[:, None])).sum(axis=1)
    return cnt % 2 == 1


if __name__ == "__main__":
    import sys, time
    from shp_reader import load_hazard_map
    folder, name = sys.argv[1], sys.argv[2]
    recs = load_hazard_map(folder, name, cache_dir="cache")

    t = time.time(); hm = HazardMap(recs); print(f"index built in {time.time()-t:.1f}s")

    rng = np.random.default_rng(0)
    xmin, ymin = min(r["bbox"][0] for r in recs), min(r["bbox"][1] for r in recs)
    xmax, ymax = max(r["bbox"][2] for r in recs), max(r["bbox"][3] for r in recs)
    N = 100_000
    lon, lat = rng.uniform(xmin, xmax, N), rng.uniform(ymin, ymax, N)
    t = time.time(); lv, overlap = hm.label(lon, lat); print(f"labeled {N} points in {time.time()-t:.1f}s, overlaps={overlap}")
    for v in range(4):
        print(f"  level {v}: {np.mean(lv == v)*100:.2f}%")

    # verify against brute force on the smallest record (Var=3), 150 points near it
    rec3 = [r for r in recs if int(r["var"]) == 3][0]
    b = rec3["bbox"]; vx, vy = rng.uniform(b[0], b[2], 150), rng.uniform(b[1], b[3], 150)
    fast = hm.index[hm.levels.index(3)].inside(vx, vy)
    slow = _brute_inside(rec3, vx, vy)
    print(f"brute-force check (Var=3): {np.sum(fast == slow)}/150 agree, {slow.sum()} inside")