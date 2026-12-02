"""Best K-region split of the distance axis by tilt behavior, for K = 1..5.

Reads results/tests/phase5_radial_tilt_coverage/tilt_connectivity.csv. Each region
gets one tilt, the one with the highest mean coverage over its distance bins.
Boundaries are chosen by dynamic programming to maximize the average coverage over
all distances, which makes the regions as different in tilt preference as possible.
Each region spans at least MIN_BINS bins.

Run: python scripts/tests/phase5_tilt_region_count.py
"""

import os
import re

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, "..", "..", "results", "tests", "phase5_tilt_region_count")
CSV_FILE = os.path.join(HERE, "..", "..", "results", "tests", "phase5_radial_tilt_coverage", "tilt_connectivity.csv")

MIN_DISTANCE, MAX_DISTANCE = 75, 300
TILTS = [5, 7, 9, 11, 13, 15]
MAX_K = 5
MIN_BINS = 3  # 30 m minimum region width


def distance_midpoint(value) -> float:
    numbers = re.findall(r"\d+(?:\.\d+)?", str(value))
    return (float(numbers[0]) + float(numbers[1])) / 2


def load_coverage() -> tuple:
    """Return (distance midpoints [N], coverage [num_tilts, N]) for MIN..MAX distance."""
    df = pd.read_csv(CSV_FILE)
    df.columns = df.columns.str.strip()
    df["distance"] = df[df.columns[0]].apply(distance_midpoint)
    rename = {c: int(re.fullmatch(r"(\d+)\s*°?", str(c).strip()).group(1))
              for c in df.columns if re.fullmatch(r"(\d+)\s*°?", str(c).strip())}
    df = df.rename(columns=rename).sort_values("distance")
    df = df[(df["distance"] >= MIN_DISTANCE) & (df["distance"] <= MAX_DISTANCE)]
    coverage = np.vstack([df[t].to_numpy(dtype=float) for t in TILTS])
    return df["distance"].to_numpy(dtype=float), coverage


def best_split(coverage: np.ndarray, num_regions: int) -> list:
    """Contiguous split of bins into num_regions segments maximizing total coverage.

    Each segment scores the sum over its bins of its best single tilt's coverage.
    :output: list of (start_bin, end_bin_exclusive, best_tilt_index) per region.
    """
    num_tilts, n = coverage.shape
    prefix = np.concatenate([np.zeros((num_tilts, 1)), np.cumsum(coverage, axis=1)], axis=1)

    def segment_score(a: int, b: int) -> tuple:
        sums = prefix[:, b] - prefix[:, a]
        t = int(np.argmax(sums))
        return sums[t], t

    neg = -np.inf
    best = np.full((num_regions + 1, n + 1), neg)
    back = np.zeros((num_regions + 1, n + 1), dtype=int)
    best[0, 0] = 0.0
    for k in range(1, num_regions + 1):
        for b in range(MIN_BINS * k, n + 1):
            for a in range(MIN_BINS * (k - 1), b - MIN_BINS + 1):
                if best[k - 1, a] == neg:
                    continue
                value = best[k - 1, a] + segment_score(a, b)[0]
                if value > best[k, b]:
                    best[k, b] = value
                    back[k, b] = a
    segments, b = [], n
    for k in range(num_regions, 0, -1):
        a = back[k, b]
        segments.append((a, b, segment_score(a, b)[1]))
        b = a
    return segments[::-1], best[num_regions, n] / n


def main() -> None:
    mid, coverage = load_coverage()
    os.makedirs(OUT_DIR, exist_ok=True)
    rows = []
    for k in range(1, MAX_K + 1):
        segments, mean_cov = best_split(coverage, k)
        print(f"K={k}  mean coverage over distances = {mean_cov:.4f}")
        for i, (a, b, t) in enumerate(segments):
            lower = MIN_DISTANCE if a == 0 else (mid[a - 1] + mid[a]) / 2
            upper = MAX_DISTANCE if b == len(mid) else (mid[b - 1] + mid[b]) / 2
            region_mean = coverage[t, a:b].mean()
            print(f"   region {i}: {lower:6.1f}-{upper:6.1f} m  best tilt {TILTS[t]} deg  "
                  f"mean coverage {region_mean:.4f}")
            rows.append(dict(num_regions=k, region=i, lower_m=lower, upper_m=upper,
                             best_tilt_deg=TILTS[t], region_mean_coverage=region_mean,
                             total_mean_coverage=mean_cov))
    out = os.path.join(OUT_DIR, "regions_by_k.csv")
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
