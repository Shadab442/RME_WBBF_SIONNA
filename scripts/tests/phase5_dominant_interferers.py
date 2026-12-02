"""How many neighbor sectors cause most of a sector's interference.

UEs sit on a GRID_M x GRID_M grid over the whole layout and attach to their
max-RSRP sector. For each sector s, the interference from sector j is the power
from j summed over s's attached UEs. Each sector's interferers are ranked by that
sum, and the plot shows the share of total interference captured by the top K,
averaged over sectors. The 2 cross-site neighbors used in the DRL state and
the 4 all-sides neighbors are marked as fixed sets for comparison, using only
sectors whose neighbor list is complete (the adjacency table has no wrap-around,
so outer sectors have fewer listed neighbors).

Two tilt cases: all sectors at NOMINAL_TILT_DEG, and an independent random tilt
per sector per draw from the tilt action set. Indoor flags and shadow fading are
redrawn each draw.

Run: PYTHONPATH=. python scripts/tests/phase5_dominant_interferers.py
"""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from helpers.simulation_engine import SimulationEngine
from helpers.utils import load_config

GRID_M = 10.0
INDOOR_PROB = 0.8
NUM_DRAWS = 50
NOMINAL_TILT_DEG = 9.0
SEED = 0
CHUNK = 1000


def grid_points(engine, z):
    """Grid points inside the layout, kept min_bs_ut_dist away from every site."""
    extent = engine.topology.default_drop_radius
    centres = np.arange(-extent, extent + GRID_M, GRID_M)
    gx, gy = np.meshgrid(centres, centres)
    xy = torch.as_tensor(np.stack([gx.ravel(), gy.ravel()], axis=1), dtype=torch.float32,
                         device=engine.topology.bs_loc.device)
    keep = engine.topology.is_within_coverage(xy).cpu().numpy()
    xy = xy.cpu().numpy()[keep]
    site_xy = engine.topology.site_loc.reshape(-1, engine.topology.site_loc.shape[-1])[:, :2].cpu().numpy()
    dist = np.linalg.norm(xy[:, None, :] - site_xy[None, :, :], axis=-1).min(axis=1)
    xy = xy[dist >= float(engine.topology.min_bs_ut_dist)]
    return np.concatenate([xy, np.full((xy.shape[0], 1), z)], axis=1)


def accumulate(engine, ut_loc, bs_virtual_loc, tilt_fn, rng):
    """Sum over draws of interference[s, j]: power from j at UEs attached to s."""
    num_bs, num_ut = engine.num_bs, ut_loc.shape[1]
    device = ut_loc.device
    interference = np.zeros((num_bs, num_bs))
    for _ in range(NUM_DRAWS):
        tilts = tilt_fn()
        # The channel model's spatial correlation is [ue, ue], so the grid goes in chunks.
        chunks = []
        for a in range(0, num_ut, CHUNK):
            # Pad the last chunk to CHUNK points (sionna fixes num_ut after the first call).
            idx = torch.arange(a, a + CHUNK, device=device) % num_ut
            loc, vloc, n = ut_loc[:, idx], bs_virtual_loc[:, :, idx], CHUNK
            zeros = torch.zeros(1, n, 3, dtype=torch.float32, device=device)
            in_state = torch.as_tensor(rng.uniform(size=n) < INDOOR_PROB, dtype=torch.bool,
                                       device=device).unsqueeze(0)
            engine.channel_model.set_topology(loc, engine.topology.bs_loc, zeros,
                                              engine.topology.bs_orientations, zeros, in_state,
                                              engine.force_los, vloc)
            state = engine.large_scale_channel.generate_state()
            chunks.append(engine.kpi_manager.resolve_power_at_tilt(state, tilts)[0])
        power_w = np.concatenate(chunks, axis=1)[:, :num_ut]   # [sector, ue], padding dropped
        serving = power_w.argmax(axis=0)
        for s in range(num_bs):
            interference[s] += power_w[:, serving == s].sum(axis=1)
    np.fill_diagonal(interference, 0.0)
    return interference


def captured_share(interference, adjacency_sets):
    """Top-K share per sector [num_bs, num_bs-1] and fixed-set shares per sector."""
    total = interference.sum(axis=1, keepdims=True)
    ranked = -np.sort(-interference, axis=1)[:, :-1]          # drop the zero self-entry
    top_k = np.cumsum(ranked, axis=1) / total
    # The adjacency table has no wrap-around, so only sectors with a full neighbor list count.
    fixed = {}
    for name, adj in adjacency_sets.items():
        full = adj.sum(axis=1) == adj.sum(axis=1).max()
        fixed[name] = ((interference * adj).sum(axis=1) / total[:, 0])[full]
    return top_k, fixed


def main() -> None:
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    cfg = load_config()
    engine = SimulationEngine(cfg)
    engine.los_state_persistence = None
    device = engine.topology.bs_loc.device

    ut_xyz = grid_points(engine, z=float(cfg["topology"]["ut_height"]))
    ut_loc = torch.as_tensor(ut_xyz, dtype=torch.float32, device=device).unsqueeze(0)
    bs_virtual_loc = engine.topology.mirror_bs_loc(ut_loc)
    dt = cfg["downtilt"]
    tilt_set = np.arange(dt["downtilt_sweep_start_deg"], dt["downtilt_sweep_end_deg"] + 1e-9, dt["tilt_step_deg"])
    print(f"{ut_xyz.shape[0]} grid UEs, {engine.num_bs} sectors, {NUM_DRAWS} draws, tilt set {tilt_set.tolist()}")

    topo = engine.topology
    adjacency_sets = {"cross-site neighbors (DRL state)": topo.sector_adjacency,
                      "all-sides neighbors": topo.sector_adjacency_all_sides}
    print("neighbors per sector: cross-site", topo.sector_adjacency.sum(1).tolist(),
          "all-sides", topo.sector_adjacency_all_sides.sum(1).tolist())

    cases = {
        f"All sectors at {NOMINAL_TILT_DEG:g}°": lambda: np.full(engine.num_bs, NOMINAL_TILT_DEG),
        "Random tilt per sector": lambda: rng.choice(tilt_set, size=engine.num_bs),
    }
    out_dir = os.path.join(os.path.dirname(__file__), "..", "..", "results", "tests", "phase5_dominant_interferers")
    os.makedirs(out_dir, exist_ok=True)

    fig, ax = plt.subplots(figsize=(8, 6))
    colors = ("tab:blue", "tab:orange")
    markers = {"cross-site neighbors (DRL state)": "*", "all-sides neighbors": "D"}
    csv_rows = []
    for (label, tilt_fn), color in zip(cases.items(), colors):
        interference = accumulate(engine, ut_loc, bs_virtual_loc, tilt_fn, rng)
        top_k, fixed = captured_share(interference, adjacency_sets)
        k = np.arange(1, top_k.shape[1] + 1)
        mean, lo, hi = 100 * top_k.mean(0), 100 * top_k.min(0), 100 * top_k.max(0)
        ax.fill_between(k, lo, hi, color=color, alpha=.15, lw=0)
        ax.plot(k, mean, "o-", color=color, ms=4, lw=1.6, label=f"{label}: top-K strongest interferers")
        print(f"\n{label}")
        print("K:        " + " ".join(f"{x:6d}" for x in k[:8]))
        print("mean %:   " + " ".join(f"{x:6.1f}" for x in mean[:8]))
        print("min  %:   " + " ".join(f"{x:6.1f}" for x in lo[:8]))
        for name, share in fixed.items():
            n = int(adjacency_sets[name].sum(1).max())
            print(f"{name} ({n}, {share.size} sectors with full list): mean {100 * share.mean():.1f}%, min {100 * share.min():.1f}%")
            ax.plot(n, 100 * share.mean(), markers[name], color=color, ms=11, mec="k",
                    label=f"{label}: {n} {name}")
        # Which sectors are the top-2 interferers: same-site, cross-site neighbor, or other
        same_site = topo.sector_adjacency_all_sides & ~topo.sector_adjacency
        top2 = np.argsort(-interference, axis=1)[:, :2]
        kinds = [("same-site" if same_site[s, j] else "cross-site nbr" if topo.sector_adjacency[s, j] else "other")
                 for s in range(engine.num_bs) for j in top2[s]]
        print("top-2 interferer types:", {t: kinds.count(t) for t in set(kinds)})
        csv_rows += [(label, int(x), m, l, h) for x, m, l, h in zip(k, mean, lo, hi)]

    ax.axhline(50, color="grey", ls=":", lw=1)
    ax.set_xlabel("Number of interfering sectors considered (K)")
    ax.set_ylabel("Share of total interference captured (%)")
    ax.set_xlim(0.5, 20.5); ax.set_ylim(0, 102); ax.set_xticks(range(1, 21))
    ax.grid(alpha=.3); ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    for e in ("png", "pdf"):
        fig.savefig(os.path.join(out_dir, f"dominant_interferers.{e}"), dpi=150)
    with open(os.path.join(out_dir, "dominant_interferers.csv"), "w", encoding="utf-8") as f:
        f.write("case,K,mean_pct,min_pct,max_pct\n")
        f.writelines(f"{c},{k},{m:.2f},{l:.2f},{h:.2f}\n" for c, k, m, l, h in csv_rows)
    print(f"\nSaved to {os.path.abspath(out_dir)}")


if __name__ == "__main__":
    main()
