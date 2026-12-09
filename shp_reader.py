


import os
import struct
import numpy as np


def read_dbf_values(dbf_path): #Parse polygon records (shape type 5/15/25) from a .shp file
  
    with open(dbf_path, "rb") as f:
        d = f.read()
    n_rec, hdr_len, rec_len = struct.unpack("<IHH", d[4:12])
    vals = []
    for i in range(n_rec):
        rec = d[hdr_len + i * rec_len: hdr_len + (i + 1) * rec_len]
        vals.append(float(rec[1:].decode("ascii").strip()))  
    return vals


def read_shp(shp_path): #Parse polygon records (shape type 5/15/25) from a .shp file
    
    with open(shp_path, "rb") as f:
        d = f.read()
    records, off = [], 100  
    while off < len(d):
        _, clen = struct.unpack(">ii", d[off:off + 8])
        body = d[off + 8: off + 8 + clen * 2]
        off += 8 + clen * 2
        stype = struct.unpack("<i", body[:4])[0]
        if stype == 0:  
            continue
        bbox = struct.unpack("<4d", body[4:36])
        n_parts, n_pts = struct.unpack("<ii", body[36:44])
        parts = np.frombuffer(body, "<i4", n_parts, 44)
        pts = np.frombuffer(body, "<f8", n_pts * 2, 44 + 4 * n_parts).reshape(n_pts, 2)
        records.append({"bbox": bbox, "parts": parts.copy(), "points": pts.copy()})
    return records


def load_hazard_map(folder, name, cache_dir=None): #Load <folder>/<name>.shp + .dbf, return list of records (with 'var'). Pass cache_dir to save/load a fast .npz cache.
    
    cache = os.path.join(cache_dir, name + ".npz") if cache_dir else None
    if cache and os.path.exists(cache):
        z = np.load(cache)
        out = []
        for i, v in enumerate(z["vars"]):
            out.append({"var": float(v), "points": z[f"pts{i}"],
                        "parts": z[f"parts{i}"], "bbox": tuple(z[f"bbox{i}"])})
        return out
    recs = read_shp(os.path.join(folder, name + ".shp"))
    vars_ = read_dbf_values(os.path.join(folder, name + ".dbf"))
    assert len(recs) == len(vars_), "shp/dbf record count mismatch"
    for r, v in zip(recs, vars_):
        r["var"] = v
    if cache:
        os.makedirs(cache_dir, exist_ok=True)
        arrs = {"vars": np.array(vars_)}
        for i, r in enumerate(recs):
            arrs[f"pts{i}"], arrs[f"parts{i}"], arrs[f"bbox{i}"] = r["points"], r["parts"], np.array(r["bbox"])
        np.savez_compressed(cache, **arrs)
    return recs


if __name__ == "__main__":
    import sys, time
    folder, name = sys.argv[1], sys.argv[2]
    t = time.time()
    recs = load_hazard_map(folder, name, cache_dir="cache")
    for r in recs:
        print(f"Var={r['var']:.0f}  rings={len(r['parts']):>6}  vertices={len(r['points']):>8}  bbox={tuple(round(x, 3) for x in r['bbox'])}")
    print(f"loaded in {time.time() - t:.1f}s")