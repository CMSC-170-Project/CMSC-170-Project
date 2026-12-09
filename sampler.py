


"""
Build the labeled point dataset 

Output: .npz with lon, lat, l5, l25, l100, block (+ pool class shares in meta)
"""
import argparse
import os
import numpy as np
from shp_reader import load_hazard_map
from labeler import HazardMap


def region_mask(record_lists, ext, cell, buffer_cells):
    lon0, lon1, lat0, lat1 = ext
    nx, ny = int(np.ceil((lon1 - lon0) / cell)), int(np.ceil((lat1 - lat0) / cell))
    mask = np.zeros((ny, nx), dtype=bool)
    for recs in record_lists:
        for r in recs:
            P = r["points"]
            ix = np.floor((P[:, 0] - lon0) / cell).astype(int)
            iy = np.floor((P[:, 1] - lat0) / cell).astype(int)
            ok = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
            mask[iy[ok], ix[ok]] = True
    out = mask.copy()                                 
    for dy in range(-buffer_cells, buffer_cells + 1):
        for dx in range(-buffer_cells, buffer_cells + 1):
            ys = slice(max(dy, 0), ny + min(dy, 0)); yd = slice(max(-dy, 0), ny + min(-dy, 0))
            xs = slice(max(dx, 0), nx + min(dx, 0)); xd = slice(max(-dx, 0), nx + min(-dx, 0))
            out[ys, xs] |= mask[yd, xd]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/Flood", help="folder holding 5yr/ 25yr/ 100yr/")
    ap.add_argument("--n-per-class", type=int, default=5000)
    ap.add_argument("--candidates", type=int, default=400_000)
    ap.add_argument("--cell", type=float, default=0.02, help="mask cell size in degrees (~2.2 km)")
    ap.add_argument("--buffer-cells", type=int, default=1)
    ap.add_argument("--block", type=float, default=0.05, help="spatial block size in degrees (~5.5 km)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="data/samples.npz")
    a = ap.parse_args()

    recs = {yr: load_hazard_map(f"{a.root}/{yr}yr/Laguna", f"Laguna_Flood_{yr}year", cache_dir="cache")
            for yr in (5, 25, 100)}
    #extent shared by all three maps: (lon_min, lon_max, lat_min, lat_max)
    ext = (max(min(r["bbox"][0] for r in recs[y]) for y in recs),
           min(max(r["bbox"][2] for r in recs[y]) for y in recs),
           max(min(r["bbox"][1] for r in recs[y]) for y in recs),
           min(max(r["bbox"][3] for r in recs[y]) for y in recs))
    print(f"shared extent: lon {ext[0]:.3f}-{ext[1]:.3f}, lat {ext[2]:.3f}-{ext[3]:.3f}")

    mask = region_mask([recs[5], recs[25]], ext, a.cell, a.buffer_cells)
    print(f"buffer region covers {mask.mean()*100:.1f}% of the shared extent")

    rng = np.random.default_rng(a.seed)
    lon0, lon1, lat0, lat1 = ext
    lons, lats = [], []
    while sum(map(len, lons)) < a.candidates:
        x, y = rng.uniform(lon0, lon1, a.candidates), rng.uniform(lat0, lat1, a.candidates)
        ix = np.minimum(((x - lon0) / a.cell).astype(int), mask.shape[1] - 1)
        iy = np.minimum(((y - lat0) / a.cell).astype(int), mask.shape[0] - 1)
        k = mask[iy, ix]; lons.append(x[k]); lats.append(y[k])
    lon, lat = np.concatenate(lons)[:a.candidates], np.concatenate(lats)[:a.candidates]

    lv = {}
    for yr in (5, 25, 100):
        lv[yr], _ = HazardMap(recs[yr]).label(lon, lat)
    t = lv[100]
    pool = np.array([np.mean(t == c) for c in range(4)])
    print("candidate pool, target (100-yr) shares:", {c: f"{pool[c]*100:.1f}%" for c in range(4)})

    take = []
    for c in range(4):
        idx = np.where(t == c)[0]
        n = min(a.n_per_class, len(idx))
        if n < a.n_per_class:
            print(f"WARNING: class {c} has only {len(idx)} candidates (wanted {a.n_per_class})")
        take.append(rng.choice(idx, n, replace=False))
    sel = np.concatenate(take); rng.shuffle(sel)

    block = (np.floor((lat[sel] - lat0) / a.block).astype(np.int64) * 1000
             + np.floor((lon[sel] - lon0) / a.block).astype(np.int64))
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    np.savez_compressed(a.out, lon=lon[sel], lat=lat[sel], l5=lv[5][sel], l25=lv[25][sel],
                        l100=lv[100][sel], block=block, pool_shares=pool, extent=np.array(ext))
    print(f"saved {len(sel)} points, {len(np.unique(block))} spatial blocks -> {a.out}")


    for yr in (5, 25):
        print(f"copy-{yr}yr baseline accuracy on sample: {np.mean(lv[yr][sel] == lv[100][sel])*100:.1f}%")
    print("rows = 5-yr level, cols = 100-yr level (sample):")
    ct = np.zeros((4, 4), int)
    np.add.at(ct, (lv[5][sel], lv[100][sel]), 1); print(ct)


if __name__ == "__main__":
    main()