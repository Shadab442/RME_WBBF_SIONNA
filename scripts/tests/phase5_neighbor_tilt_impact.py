"""Which other sectors' tilt changes flip a sector's UE coverage.

Same UE grid, chunking and draws as phase5_dominant_interferers.py. Each draw
sweeps every sector's power over the tilt set once, so any tilt combination is a
lookup. From a baseline tilt assignment, each other sector j is moved to every
other tilt in turn, one at a time, with everything else fixed. The impact of j
on sector s is the number of UEs attached to s at baseline whose coverage
(SINR > thr and serving RSRP > thr, max-RSRP attachment) flips, summed over
j's alternative tilts and all draws. Each sector's other sectors are ranked by
that impact, and the plot shows the share of total impact captured by the top K,
averaged over sectors. The 2 cross-site neighbors used in the DRL state and the
4 all-sides neighbors are marked as fixed sets, using only sectors whose
neighbor list is complete (the adjacency table has no wrap-around).

Baselines: all sectors at NOMINAL_TILT_DEG, and an independent random tilt per
sector per draw. Thresholds: setups A/B (-3 dB / -105 dBm) and C (-2 dB / -95 dBm).

Run: PYTHONPATH=. python scripts/tests/phase5_neighbor_tilt_impact.py
"""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from helpers.simulation_engine import SimulationEngine
from helpers.utils import load_config
from scripts.tests.phase5_dominant_interferers import grid_points

INDOOR_PROB = 0.8
NUM_DRAWS = 50
NOMINAL_TILT_DEG = 9.0
SEED = 0
CHUNK = 1000
THRESHOLDS = {"-3 dB / -105 dBm": (-3.0, -105.0), "-2 dB / -95 dBm": (-2.0, -95.0)}


def sweep_power(engine, ut_loc, bs_virtual_loc, tilt_set, rng):
    """One channel draw: power [tilt, sector, ue] with every sector at each tilt."""
    num_ut, device = ut_loc.shape[1], ut_loc.device
    chunks = []
    for a in range(0, num_ut, CHUNK):
        # Pad the last chunk to CHUNK points (sionna fixes num_ut after the first call).
        idx = torch.arange(a, a + CHUNK, device=device) % num_ut
        zeros = torch.zeros(1, CHUNK, 3, dtype=torch.float32, device=device)
        in_state = torch.as_tensor(rng.uniform(size=CHUNK) < INDOOR_PROB, dtype=torch.bool,
                                   device=device).unsqueeze(0)
        engine.channel_model.set_topology(ut_loc[:, idx], engine.topology.bs_loc, zeros,
                                          engine.topology.bs_orientations, zeros, in_state,
                                          engine.force_los, bs_virtual_loc[:, :, idx])
        state = engine.large_scale_channel.generate_state()
        chunks.append(engine.kpi_manager.compute_tilt_sector_ue_rx_power(state, tilt_set)[:, 0])
    return np.concatenate(chunks, axis=2)[:, :, :num_ut]


def coverage(power_w, noise_w, thr):
    """Covered flag and serving sector per UE for power [sector, ue] (simulator rule)."""
    serving = power_w.argmax(axis=0)
    signal = power_w.max(axis=0)
    sinr_db = 10 * np.log10(signal / (power_w.sum(axis=0) - signal + noise_w))
    rsrp_dbm = 10 * np.log10(signal) + 30.0
    return (sinr_db > thr[0]) & (rsrp_dbm > thr[1]), serving


def main() -> None:
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    cfg = load_config()
    engine = SimulationEngine(cfg)
    engine.los_state_persistence = None
    device = engine.topology.bs_loc.device
    noise_w = engine.kpi_manager.noise_power_w
    num_bs = engine.num_bs

    ut_xyz = grid_points(engine, z=float(cfg["topology"]["ut_height"]))
    ut_loc = torch.as_tensor(ut_xyz, dtype=torch.float32, device=device).unsqueeze(0)
    bs_virtual_loc = engine.topology.mirror_bs_loc(ut_loc)
    dt = cfg["downtilt"]
    tilt_set = np.arange(dt["downtilt_sweep_start_deg"], dt["downtilt_sweep_end_deg"] + 1e-9, dt["tilt_step_deg"])
    nominal_idx = int(np.argmin(abs(tilt_set - NOMINAL_TILT_DEG)))
    print(f"{ut_xyz.shape[0]} grid UEs, {num_bs} sectors, {NUM_DRAWS} draws, tilt set {tilt_set.tolist()}")

    baselines = {f"Baseline all at {tilt_set[nominal_idx]:g}°": lambda: np.full(num_bs, nominal_idx),
                 "Baseline random tilts": lambda: rng.integers(len(tilt_set), size=num_bs)}
    # impact[(baseline, threshold)][s, j]: coverage flips among s's baseline UEs when j alone changes tilt
    impact = {(b, t): np.zeros((num_bs, num_bs)) for b in baselines for t in THRESHOLDS}
    sector_idx = np.arange(num_bs)
    for draw in range(NUM_DRAWS):
        table = sweep_power(engine, ut_loc, bs_virtual_loc, tilt_set, rng)   # [tilt, sector, ue]
        for b, base_fn in baselines.items():
            base_tilt = base_fn()
            base_power = table[base_tilt, sector_idx]                          # [sector, ue]
            for t, thr in THRESHOLDS.items():
                base_cov, base_serving = coverage(base_power, noise_w, thr)
                for j in range(num_bs):
                    for k in range(len(tilt_set)):
                        if k == base_tilt[j]:
                            continue
                        power = base_power.copy()
                        power[j] = table[k, j]
                        cov, _ = coverage(power, noise_w, thr)
                        flipped = cov != base_cov
                        impact[(b, t)][:, j] += np.bincount(base_serving[flipped], minlength=num_bs)
        if (draw + 1) % 10 == 0:
            print(f"draw {draw + 1}/{NUM_DRAWS} done", flush=True)

    topo = engine.topology
    same_site = topo.sector_adjacency_all_sides & ~topo.sector_adjacency
    adjacency_sets = {"cross-site neighbors (DRL state)": topo.sector_adjacency,
                      "all-sides neighbors": topo.sector_adjacency_all_sides}
    out_dir = os.path.join(os.path.dirname(__file__), "..", "..", "results", "tests", "phase5_neighbor_tilt_impact")
    os.makedirs(out_dir, exist_ok=True)

    fig, ax = plt.subplots(figsize=(8, 6))
    colors = dict(zip(baselines, ("tab:blue", "tab:orange")))
    styles = dict(zip(THRESHOLDS, ("-", "--")))
    markers = {"cross-site neighbors (DRL state)": "*", "all-sides neighbors": "D"}
    csv_rows = []
    for (b, t), m in impact.items():
        m = m.copy(); np.fill_diagonal(m, 0.0)          # own tilt excluded
        total = m.sum(axis=1, keepdims=True)
        top_k = np.cumsum(-np.sort(-m, axis=1)[:, :-1], axis=1) / total
        k = np.arange(1, top_k.shape[1] + 1)
        mean, lo, hi = 100 * top_k.mean(0), 100 * top_k.min(0), 100 * top_k.max(0)
        ax.plot(k, mean, "o" + styles[t], color=colors[b], ms=3.5, lw=1.6, label=f"{b}, {t}: top-K")
        if styles[t] == "-":
            ax.fill_between(k, lo, hi, color=colors[b], alpha=.12, lw=0)
        print(f"\n{b}, {t}  (flips per sector per draw: {total.mean() / NUM_DRAWS:.1f})")
        print("K:       " + " ".join(f"{x:6d}" for x in k[:8]))
        print("mean %:  " + " ".join(f"{x:6.1f}" for x in mean[:8]))
        print("min  %:  " + " ".join(f"{x:6.1f}" for x in lo[:8]))
        for name, adj in adjacency_sets.items():
            full = adj.sum(axis=1) == adj.sum(axis=1).max()
            share = ((m * adj).sum(axis=1) / total[:, 0])[full]
            n = int(adj.sum(1).max())
            print(f"{name} ({n}, {full.sum()} sectors with full list): mean {100 * share.mean():.1f}%, "
                  f"min {100 * share.min():.1f}%")
            ax.plot(n, 100 * share.mean(), markers[name], color=colors[b], ms=11 if styles[t] == "-" else 8,
                    mec="k", mfc=colors[b] if styles[t] == "-" else "white",
                    label=f"{b}, {t}: {n} {name}")
        top2 = np.argsort(-m, axis=1)[:, :2]
        kinds = [("same-site" if same_site[s, j] else "cross-site nbr" if topo.sector_adjacency[s, j] else "other")
                 for s in range(num_bs) for j in top2[s]]
        print("top-2 types:", {x: kinds.count(x) for x in sorted(set(kinds))})
        # Among sectors with full lists: cross-site vs same-site share side by side
        full = topo.sector_adjacency.sum(1) == 2
        print(f"  full-list sectors: same-site pair {100 * ((m * same_site).sum(1) / total[:, 0])[full].mean():.1f}%, "
              f"cross-site pair {100 * ((m * topo.sector_adjacency).sum(1) / total[:, 0])[full].mean():.1f}%")
        csv_rows += [(b, t, int(x), a, l, h) for x, a, l, h in zip(k, mean, lo, hi)]

    ax.axhline(50, color="grey", ls=":", lw=1)
    ax.set_xlabel("Number of other sectors considered (K)")
    ax.set_ylabel("Share of coverage flips explained (%)")
    ax.set_xlim(0.5, 20.5); ax.set_ylim(0, 102); ax.set_xticks(range(1, 21))
    ax.grid(alpha=.3); ax.legend(fontsize=6.5, loc="lower right")
    fig.tight_layout()
    for e in ("png", "pdf"):
        fig.savefig(os.path.join(out_dir, f"neighbor_tilt_impact.{e}"), dpi=150)
    np.savez(os.path.join(out_dir, "impact.npz"), **{f"{b}|{t}": m for (b, t), m in impact.items()},
             sector_adjacency=topo.sector_adjacency, sector_adjacency_all_sides=topo.sector_adjacency_all_sides)
    with open(os.path.join(out_dir, "neighbor_tilt_impact.csv"), "w", encoding="utf-8") as f:
        f.write("baseline,threshold,K,mean_pct,min_pct,max_pct\n")
        f.writelines(f"{b},{t},{k},{a:.2f},{l:.2f},{h:.2f}\n" for b, t, k, a, l, h in csv_rows)
    print(f"\nSaved to {os.path.abspath(out_dir)}")


if __name__ == "__main__":
    main()
