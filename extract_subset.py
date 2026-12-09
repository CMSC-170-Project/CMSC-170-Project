from collections import defaultdict
import csv
import os
import random
import struct
import time


def read_dbf_var(dbf_path):
    """Read attribute records (including Var) from a dBASE (.dbf) file."""
    with open(dbf_path, "rb") as f:
        header = f.read(32)
        num_records, header_len, record_len = struct.unpack("<IHH", header[4:12])

        fields = []
        while f.tell() < header_len - 1:
            desc = f.read(32)
            if not desc or desc[0] == 0x0D:
                break
            name = desc[:11].split(b"\x00", 1)[0].decode("ascii", errors="ignore").strip()
            fields.append((name, desc[16]))

        f.seek(header_len)
        records = []
        for _ in range(num_records):
            rec = f.read(record_len)
            if len(rec) < record_len:
                break
            if rec[0:1] == b"*":
                records.append(None)
                continue
            offset = 1
            row = {}
            for name, flen in fields:
                row[name] = rec[offset : offset + flen].decode("latin-1", errors="ignore").strip()
                offset += flen
            records.append(row)
    return records


def ring_signed_area(ring):
    """Compute signed shoelace area; ESRI outer rings are clockwise (negative area)."""
    twice_area = 0.0
    for i in range(len(ring) - 1):
        x0, y0 = ring[i]
        x1, y1 = ring[i + 1]
        twice_area += x0 * y1 - x1 * y0
    return 0.5 * twice_area


def load_spatial_index(shp_path, cell_deg=0.005):
    """Index polygon rings from a .shp file into coarse grid buckets for fast lookup."""
    dbf_path = os.path.splitext(shp_path)[0] + ".dbf"
    attrs = read_dbf_var(dbf_path)
    buckets = defaultdict(list)

    with open(shp_path, "rb") as f:
        f.seek(100)  # skip fixed 100-byte Shapefile header
        for rec_idx in range(len(attrs)):
            hdr = f.read(8)
            if len(hdr) < 8:
                break
            _, content_words = struct.unpack(">2i", hdr)
            content = f.read(content_words * 2)

            attr = attrs[rec_idx]
            if attr is None:
                continue
            var_key = next((k for k in attr if k.lower() == "var"), None)
            if var_key is None or not attr[var_key]:
                continue
            var_val = int(float(attr[var_key]))
            if var_val not in (1, 2, 3):
                continue

            shape_type = struct.unpack("<i", content[:4])[0]
            if shape_type not in (5, 15, 25):  # Polygon / PolygonZ / PolygonM
                continue

            num_parts, num_points = struct.unpack("<2i", content[36:44])
            parts_end = 44 + 4 * num_parts
            parts = list(struct.unpack(f"<{num_parts}i", content[44:parts_end]))
            pts_end = parts_end + 16 * num_points
            coords = struct.unpack(f"<{2 * num_points}d", content[parts_end:pts_end])

            for p_idx in range(num_parts):
                start = parts[p_idx]
                end = parts[p_idx + 1] if p_idx + 1 < num_parts else num_points
                if end - start < 4:
                    continue
                ring = [(coords[2 * i], coords[2 * i + 1]) for i in range(start, end)]
                is_hole = ring_signed_area(ring) > 0

                xs = [p[0] for p in ring]
                ys = [p[1] for p in ring]
                xmin, xmax = min(xs), max(xs)
                ymin, ymax = min(ys), max(ys)

                item = (var_val, is_hole, xmin, ymin, xmax, ymax, ring)
                gx0, gx1 = int(xmin / cell_deg), int(xmax / cell_deg)
                gy0, gy1 = int(ymin / cell_deg), int(ymax / cell_deg)
                for gx in range(gx0, gx1 + 1):
                    for gy in range(gy0, gy1 + 1):
                        buckets[(gx, gy)].append(item)
    return buckets


def point_in_ring(px, py, ring):
    """Test whether point (px, py) lies inside a closed polygon ring via ray casting."""
    inside = False
    n = len(ring)
    j = n - 1
    for i in range(n):
        xi, yi = ring[i]
        xj, yj = ring[j]
        if ((yi > py) != (yj > py)) and (px < (xj - xi) * (py - yi) / ((yj - yi) or 1e-18) + xi):
            inside = not inside
        j = i
    return inside


def query_hazard(px, py, buckets, cell_deg=0.005):
    """Return flood hazard level Var (1, 2, 3) at (px, py), or 0 if unflooded."""
    candidates = buckets.get((int(px / cell_deg), int(py / cell_deg)), ())
    matched_vars = set()
    hole_vars = set()
    for var_val, is_hole, xmin, ymin, xmax, ymax, ring in candidates:
        if xmin <= px <= xmax and ymin <= py <= ymax:
            if point_in_ring(px, py, ring):
                if is_hole:
                    hole_vars.add(var_val)
                else:
                    matched_vars.add(var_val)
    active = matched_vars - hole_vars
    return max(active) if active else 0


def extract_grid_subset(shp_5yr, shp_25yr, shp_100yr, output_csv, step_deg=0.0027, max_rows=2500, seed=42):
    """Sample a uniform spatial grid across Laguna and write a reproducible CSV subset."""
    t0 = time.time()
    print("Indexing 5yr, 25yr, and 100yr shapefiles...")
    b5 = load_spatial_index(shp_5yr)
    b25 = load_spatial_index(shp_25yr)
    b100 = load_spatial_index(shp_100yr)

    # Bounding box covering Laguna flood layers (~300m grid step at 0.0027 deg)
    lon_min, lon_max = 121.005, 121.635
    lat_min, lat_max = 13.965, 14.596

    rows = []
    lon = lon_min
    while lon <= lon_max:
        lat = lat_min
        while lat <= lat_max:
            h100 = query_hazard(lon, lat, b100)
            if h100 in (1, 2, 3):
                h5 = query_hazard(lon, lat, b5)
                h25 = query_hazard(lon, lat, b25)
                rows.append({
                    "lon": f"{lon:.6f}",
                    "lat": f"{lat:.6f}",
                    "hazard_5yr": h5,
                    "hazard_25yr": h25,
                    "var": h100,
                })
            lat += step_deg
        lon += step_deg

    random.Random(seed).shuffle(rows)
    subset = rows[:max_rows]

    out_dir = os.path.dirname(output_csv)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    fieldnames = ["lon", "lat", "hazard_5yr", "hazard_25yr", "var"]
    with open(output_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(subset)

    print(f"Saved {len(subset)} of {len(rows)} flooded grid cells to {output_csv} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    extract_grid_subset(
        shp_5yr="data/Flood/5yr/Laguna_Flood_5year.shp",
        shp_25yr="data/Flood/25yr/Laguna_Flood_25year.shp",
        shp_100yr="data/Flood/100yr/Laguna/Laguna_Flood_100year.shp",
        output_csv="data/noah_flood_subset.csv",
        step_deg=0.0027,
        max_rows=2500,
        seed=42,
    )
