"""Visual functional check of helpers/topology/cellular_topology.py: four figures, one per function group,
with synthetic UEs drawn through the membership / assignment / lookup functions. Standalone: no engine,
no channel model, no UE-drop code.

  1_layout_mirrors_adjacency   sites, sectors, adjacency links, mirror BS images, hexagon coverage test
  2_rhombus_grid               sector rhombi, fine grid, UE -> (sector, cell) assignment
  3_hotspot_regions            near / mid / far lookup per sector, UE region membership
  4_indoor_outdoor_blocks      indoor / outdoor block map and UE labels

Run: python scripts/tests/phase1_cellular_topology_checks.py
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.patches import Polygon
from sionna.phy.channel.utils import set_3gpp_scenario_parameters

from helpers.topology.cellular_topology import CellularTopology
from helpers.utils import load_config

OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "results", "tests", "phase1_cellular_topology")
os.makedirs(OUT_DIR, exist_ok=True)

SEED = 7
NUM_UES = 3000
REGION_COLORS = {"near": "#4c9be8", "mid": "#f2b134", "far": "#c9565b", "excluded": "#cfcfcf"}
SECTOR_COLORS = plt.cm.tab20(np.linspace(0, 1, 20))

# Real configuration values (same keys the engine reads).
CFG = load_config()["topology"]
NEAR_M, FAR_M = float(CFG["hotspot_near_dist_m"]), float(CFG["hotspot_far_dist_m"])
CELL_M = float(CFG["spatial_grid_cell_size_m"])
BLOCKS = CFG["sector_blocks"]

# ==========================================================================
# Setup
# ==========================================================================

min_d, isd, bs_height, *_ = set_3gpp_scenario_parameters(CFG["scenario"])
min_d = float(CFG.get("min_bs_ut_dist_m", min_d))
topo = CellularTopology({"isd": isd, "bs_height": bs_height, "min_bs_ut_dist": min_d},
                        num_rings=CFG["num_rings"], batch_size=1)
grid_points, n = topo.build_sector_rhombus_grid(CELL_M)
ISD, R = topo.isd, float(topo.grid.cell_radius)
site_xy = topo.site_loc.numpy()
bs_xy = topo.bs_loc[0, :, :2].numpy()
yaw = topo.bs_orientations[0, :, 0].numpy()
NB = topo.num_bs
LIM = 2.1 * ISD

# Region lookup: same logic as SimulationEngine._hotspot_region_lut_radial (keep in sync).
_b0, _, _ = topo.sector_basis(0)
_d0 = np.linalg.norm(grid_points[0] - _b0[None, :], axis=-1).reshape(n, n)
_excl = _d0 < min_d
topo.set_hotspot_region_lut((~_excl) & (_d0 < NEAR_M), (~_excl) & (_d0 >= NEAR_M) & (_d0 < FAR_M),
                            (~_excl) & (_d0 >= FAR_M))
topo.build_indoor_outdoor_lut(np.random.default_rng(SEED + 1), grid_points, ring_cuts=(min_d, NEAR_M, FAR_M),
                              angle_slices=tuple(BLOCKS["angle_slices"]), outdoor_quota=tuple(BLOCKS["outdoor_quota"]))

# Synthetic UEs: uniform over the drop disk; `ues` are those inside the real hexagons.
rng = np.random.default_rng(SEED)
rad = topo.default_drop_radius
pts = rng.uniform(-rad, rad, size=(4 * NUM_UES, 2))
pts = pts[np.linalg.norm(pts, axis=1) <= rad][:NUM_UES]
inside = topo.is_within_coverage(torch.as_tensor(pts)).numpy()
ues = pts[inside]


def hexagon(c, **kw):
    ang = np.radians(np.arange(6) * 60)
    return Polygon(c + R * np.stack([np.cos(ang), np.sin(ang)], 1), closed=True, **kw)


def new_figure(title):
    fig, ax = plt.subplots(figsize=(10, 9))
    ax.set_aspect("equal"); ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]"); ax.grid(alpha=.2)
    ax.set_xlim(-LIM, LIM); ax.set_ylim(-LIM, LIM); ax.set_title(title, fontsize=12)
    return fig, ax


def save(fig, name):
    for ext in ("png", "eps"):
        fig.savefig(os.path.join(OUT_DIR, f"{name}.{ext}"), dpi=140, bbox_inches="tight")
    plt.close(fig)


# ==========================================================================
# Figure 1: layout, mirrors and adjacency
# ==========================================================================

fig, ax = new_figure("Cellular layout: sectors, adjacency, mirror BS images, hexagon coverage")
for c in site_xy:
    ax.add_patch(hexagon(c, fill=False, ec="#555", lw=1))
ax.scatter(*pts[inside].T, s=3, c="#2e86de", alpha=.35, label="UE inside coverage (is_within_coverage)")
ax.scatter(*pts[~inside].T, s=3, c="#bbb", alpha=.6, label="UE outside coverage")
ax.scatter(*site_xy.T, c="k", s=40, zorder=5, label="BS site")

tip = bs_xy + 0.45 * R * np.stack([np.cos(yaw), np.sin(yaw)], 1)       # sector anchor = boresight tip
for s in range(NB):
    ax.annotate("", xy=tip[s], xytext=bs_xy[s], zorder=4,
                arrowprops=dict(arrowstyle="-|>", color=SECTOR_COLORS[s % 20], lw=1.8))
    ax.text(*(bs_xy[s] + 0.62 * R * np.array([np.cos(yaw[s]), np.sin(yaw[s])])), str(s), fontsize=7, ha="center", zorder=6)

HL = 1                                                                   # highlighted sector
cross, inner = topo.sector_adjacency, topo.sector_adjacency_all_sides & ~topo.sector_adjacency
for mat, hl_col, base_col, ls in ((cross, "#c0392b", "#888", "-"), (inner, "#e67e22", "#bbb", ":")):
    for i in range(NB):
        for j in np.where(mat[i])[0]:
            if i < j:
                hl = HL in (i, j)
                ax.plot(*zip(tip[i], tip[j]), color=hl_col if hl else base_col, ls=ls,
                        lw=2.4 if hl else 0.7, alpha=1 if hl else .6, zorder=3 if hl else 2)
ax.plot([], [], color="#c0392b", lw=2.4, label=f"cross-site neighbors of sector {HL}")
ax.plot([], [], color="#e67e22", ls=":", lw=2.4, label=f"same-site neighbors of sector {HL} (all-sides adjacency)")
ax.plot([], [], color="#888", lw=1, label="other cross-site links")

# Mirror images for the UEs closest to the network edge.
edge = pts[inside][np.argsort(-np.linalg.norm(pts[inside], axis=1))[:6]]
ut = torch.zeros(1, len(edge), 3, dtype=topo.bs_loc.dtype); ut[0, :, :2] = torch.as_tensor(edge)
virt = topo.mirror_bs_loc(ut)[0, ::3, :, :2].numpy()                      # [num_sites, num_edge_ue, 2]
shifted = np.linalg.norm(virt - site_xy[:, None, :], axis=-1) > 1.0
for u in range(len(edge)):
    ax.scatter(*edge[u], marker="*", s=150, c="gold", ec="k", zorder=7)
    for s in range(len(site_xy)):
        if shifted[s, u]:
            ax.scatter(*virt[s, u], marker="o", s=80, facecolors="none", ec="#8e44ad", lw=1.6, zorder=6)
            ax.plot(*zip(edge[u], virt[s, u]), color="#8e44ad", lw=.9, ls="--", zorder=2)
ax.scatter([], [], marker="*", s=150, c="gold", ec="k", label="edge UE")
ax.scatter([], [], marker="o", s=80, facecolors="none", ec="#8e44ad", label="mirror BS image used (dashed line)")
ax.legend(loc="upper right", fontsize=7, framealpha=.9)
save(fig, "1_layout_mirrors_adjacency")

# ==========================================================================
# Figure 2: rhombus grid
# ==========================================================================

fig, ax = new_figure("Sector rhombus grid: UE assignment to (sector, cell)")
for c in site_xy:
    ax.add_patch(hexagon(c, fill=False, ec="#555", lw=1))
for s in range(NB):
    b, e1, e2 = topo.sector_basis(s)
    ax.add_patch(Polygon([b, b + e1, b + e1 + e2, b + e2], closed=True, fc=SECTOR_COLORS[s % 20], alpha=.22, ec="k", lw=.5))
sec, cell = topo.assign_to_sector_rhombus_grid(ues)
for s in range(NB):
    m = sec == s
    ax.scatter(*ues[m].T, s=5, color=SECTOR_COLORS[s % 20], ec="none", zorder=3)
ax.scatter(*ues[sec < 0].T, s=16, marker="x", c="k", zorder=4, label="UE not in any rhombus (sector = -1)")

S0 = 4                                                                   # sector shown with its fine grid
b, e1, e2 = topo.sector_basis(S0)
for k in range(n + 1):
    ax.plot(*zip(b + k / n * e1, b + k / n * e1 + e2), color="k", lw=.25, alpha=.6)
    ax.plot(*zip(b + k / n * e2, b + k / n * e2 + e1), color="k", lw=.25, alpha=.6)
for vec, name in ((e1, "e1"), (e2, "e2")):
    ax.annotate("", xy=b + vec, xytext=b, arrowprops=dict(arrowstyle="-|>", color="k", lw=2), zorder=5)
    ax.text(*(b + vec * .5), name, fontsize=10, weight="bold", zorder=6)
ax.scatter(*b, marker="s", c="k", s=50, zorder=6)
u = np.where(sec == S0)[0][len(np.where(sec == S0)[0]) // 2]            # one highlighted UE and its cell
a_, b_ = topo.sector_alpha_beta(S0, ues[u:u + 1])
ai, bi = int(cell[u]) // n, int(cell[u]) % n
corners = [b + (ai + x) / n * e1 + (bi + y) / n * e2 for x, y in ((0, 0), (1, 0), (1, 1), (0, 1))]
ax.add_patch(Polygon(corners, closed=True, fc="none", ec="red", lw=2, zorder=5))
ax.annotate(f"UE -> sector {S0}, cell ({ai},{bi})\nalpha={a_[0]:.2f}, beta={b_[0]:.2f}", xy=ues[u],
            xytext=ues[u] + np.array([ISD * .35, ISD * .55]), fontsize=9, zorder=7,
            arrowprops=dict(arrowstyle="->", color="red", lw=1.5), bbox=dict(fc="w", ec="red"))
ax.legend(loc="upper right", fontsize=8)
save(fig, "2_rhombus_grid")

# ==========================================================================
# Figure 3: hotspot regions
# ==========================================================================

fig, ax = new_figure(f"Hotspot regions: near < {NEAR_M:.0f} m <= mid < {FAR_M:.0f} m <= far (excluded < {min_d:.0f} m)")
lut = {"near": topo._hotspot_region_lut_near, "mid": topo._hotspot_region_lut_mid, "far": topo._hotspot_region_lut_far}
label_grid = np.full((n, n), "excluded", dtype=object)
for k, m in lut.items():
    label_grid[m] = k
for s in range(NB):                                                     # cell lookup, every sector
    gps = grid_points[s].reshape(n, n, 2)
    for k, col in REGION_COLORS.items():
        ax.scatter(*gps[label_grid == k].T, s=9, marker="s", color=col, alpha=.4, ec="none", zorder=1)
for c in site_xy:
    for r_, ls in ((min_d, ":"), (NEAR_M, "--"), (FAR_M, "--")):
        ax.add_patch(plt.Circle(c, r_, fill=False, ec="k", lw=.5, ls=ls, alpha=.5))
sec3, _ = topo.assign_to_sector_rhombus_grid(ues)
got = np.full(len(ues), "none", dtype=object)
for s in range(NB):                                                     # UE membership via the sector's lookup
    m = sec3 == s
    if m.any():
        mem = topo.hotspot_region_membership(s, ues[m])
        lab = np.full(m.sum(), "none", dtype=object)
        for k in ("near", "mid", "far"):
            lab[mem[k]] = k
        got[m] = lab
for k in ("near", "mid", "far"):
    ax.scatter(*ues[got == k].T, s=7, color=REGION_COLORS[k], ec="k", lw=.25, zorder=3)
ax.scatter(*ues[got == "none"].T, s=16, marker="x", c="k", zorder=3, label="UE in no region")
for k, col in REGION_COLORS.items():
    ax.scatter([], [], marker="s", s=45, color=col, label=f"{k} (cells)" if k != "excluded" else "excluded cells")
ax.scatter([], [], s=25, c="w", ec="k", label="UE (fill = its region from hotspot_region_membership)")
ax.legend(loc="upper right", fontsize=7, framealpha=.9)
save(fig, "3_hotspot_regions")

# ==========================================================================
# Figure 4: indoor / outdoor blocks
# ==========================================================================

fig, ax = new_figure("Indoor / outdoor blocks (sector x radial band x angle slice)")
res = 700
xs = np.linspace(-LIM, LIM, res)
mesh = np.stack(np.meshgrid(xs, xs), -1).reshape(-1, 2)
mesh_in = topo.is_within_coverage(torch.as_tensor(mesh)).numpy()
lab_img = np.where(mesh_in, topo.block_label(mesh), np.nan).reshape(res, res)
id_img = np.where(mesh_in, topo.block_ids(mesh), np.nan).reshape(res, res)
edges = np.zeros((res, res), dtype=bool)
edges[:, 1:] |= id_img[:, 1:] != id_img[:, :-1]
edges[1:, :] |= id_img[1:, :] != id_img[:-1, :]
edges &= ~np.isnan(id_img)
rgba = np.ones((res, res, 4))
rgba[lab_img == 1] = (0.96, 0.78, 0.45, 1)
rgba[lab_img == 0] = (0.55, 0.80, 0.55, 1)
rgba[edges] = (0.15, 0.15, 0.15, 1)
ax.imshow(rgba, origin="lower", extent=(-LIM, LIM, -LIM, LIM), zorder=0)
u_lab = topo.block_label(ues)
show = np.arange(0, len(ues), 10)
ax.scatter(*ues[show].T, s=16, c=np.where(u_lab[show], "#b9770e", "#1e8449"), ec="k", lw=.4, zorder=3)
ax.scatter(*site_xy.T, c="k", s=30, zorder=4)
ax.scatter([], [], marker="s", s=60, color=(0.96, 0.78, 0.45), label="indoor block")
ax.scatter([], [], marker="s", s=60, color=(0.55, 0.80, 0.55), label="outdoor block")
ax.scatter([], [], s=25, c="#b9770e", ec="k", label="UE labelled indoor (block_label)")
ax.scatter([], [], s=25, c="#1e8449", ec="k", label="UE labelled outdoor (block_label)")
ax.legend(loc="upper right", fontsize=8, framealpha=.9)
save(fig, "4_indoor_outdoor_blocks")

print(f"Saved 4 figures (png + eps) to {os.path.abspath(OUT_DIR)}")
