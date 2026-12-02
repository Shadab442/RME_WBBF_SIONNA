## Goal

This repository implements and compares controllers for Remote Electrical Tilt (RET)
optimization in a simulated cellular network. Each controller observes per-sector KPI
feedback (coverage, SINR, occupancy) and adjusts the electrical downtilt of each sector,
closed-loop, to improve network coverage as UEs move. The comparison is between a
reactive rule-based legacy controller (**Adaptive Legacy**), an independent per-sector
reinforcement-learning controller (**DRL**, Double-DQN or PPO), and an untrained random
baseline (`--model random`) used as a lower-bound reference for DRL.

## Environment Setup

Use the `sionna-wbbf` virtualenv at `/home/shadab/venvs/sionna-wbbf` for everything in
this repo — do not use `/usr/virtualenvs/sionna2`. `sionna2`'s torch build
(`2.10.0+cu128`) has a real cuBLAS bug on this machine's RTX 5090: any batched GEMM
(`set_topology()`/`generate_h_freq()` with `batch_size > 1`, i.e. `max_realization_cuda
> 1`) throws `CUBLAS_STATUS_INVALID_VALUE`. `sionna-wbbf`'s torch (`2.11.0+cu128`) does
not have this bug, confirmed by direct testing.

To create it from scratch (or reproduce it elsewhere):

```bash
python3.12 -m venv /home/shadab/venvs/sionna-wbbf
/home/shadab/venvs/sionna-wbbf/bin/pip install -r requirements.txt
```

To activate it (once per shell session):

```bash
source /home/shadab/venvs/sionna-wbbf/bin/activate
```

Then run the main script — `--algorithm` is required, everything else has a default:

```bash
python main.py --algorithm drl
python main.py --algorithm adaptive_legacy
```

Deactivate with `deactivate`. To run it without activating, call the venv's Python
directly instead: `/home/shadab/venvs/sionna-wbbf/bin/python3 main.py --algorithm drl`.

**`requirements.txt` must stay in sync**: whenever a new package is installed into
`sionna-wbbf`, add it (with its pinned version) to `requirements.txt` in the same change.

### Long runs: use `run_in_tmux.sh`

A full 1000-interval run takes on the order of 15-20 minutes on this machine's GPU. Run
it in a detached tmux session so it survives a disconnect:

```bash
./run_in_tmux.sh main.py --algorithm drl
```

Reattach with `tmux attach -t main`, detach again with `Ctrl+B, D`. Logs are written to
`results/tests/_run_logs/` (named from the script's own basename, so `main.py` runs all
land in the same subfolder regardless of which CLI flags were passed).

## System Model

The network is a hexagonal macro layout with N rings of sites, three sectors per site
(`helpers/topology/cellular_topology.py`, class `CellularTopology`). Each sector transmits through
a single logical antenna port — a broadcast-like common beam that every UE in range
measures identically, not a per-UE precoded beam. The port is a uniform linear array of
M elements whose element weights realize electrical downtilt (3GPP TR 38.901, clause
7.3.1, eq. 7.3-1); the antenna panel itself never physically rotates.

UEs are organized into small clusters that redistribute across near/mid/far demand
regions over time (`hotspot_demand-periodic`/`hotspot_demand-markov`, `helpers/
mobility.py`, class `HotspotDemandMobility` — the current default; the older
`rpgm-random`/`rpgm-periodic`/`rpgm-markov` modes still exist as alternates). A UE's
serving sector is whichever sector currently gives it the highest measured RSRP, with an
optional A3-hysteresis handover rule (`kpi.ho_mode`).

A configurable fraction of UEs are **anchors** (their location is known to the
controller) — all outdoor UEs by default, with indoor UEs never anchors under the
committed config (`topology.outdoor_gnss_prob`/`indoor_gnss_prob`). Non-anchor UEs are
either excluded from region-based state features entirely, or their region is inferred
from an idealized radio map built from simulator ground truth
(`algorithms.drl.non_anchor_region_handling`, `helpers/measurement/region_info_provider.py`'s
`classify_non_anchor_regions`).

The simulation runs on two nested timescales: mobility and the channel are redrawn every
*measurement interval*, and every *tilt-control interval* each controller receives the
measurements pooled over that interval and adjusts its sectors' downtilt from that
feedback.

Explicitly out of scope: MAC scheduling, link adaptation (MCS/CQI), MIMO precoding or
multi-user spatial multiplexing, real data traffic, and explicit handover signaling
(beyond the simplified RSRP-hysteresis rule above).

## main.py

`main.py` is the entry point. It builds the environment and **one** controller
(`--algorithm drl` or `--algorithm adaptive_legacy`) from `config.yaml` plus any CLI
overrides (`helpers/simulation_engine.py`, class `SimulationEngine`), runs the full
tilt-control-interval loop, and saves:

- a mobility animation for the run (`mobility_animation.gif`),
- the trained DRL policy (`drl_policy.pt`, only when `--algorithm drl`),
- and the active algorithm's coverage/SINR/tilt histories to `data.npz`,
- optional per-decision diagnostics (`drl/diagnostics.py`, gated by
  `algorithms.drl.diagnostics.enabled`) for `scripts/drl_diagnostics_report.py`.

Output goes to `results/main[_<tag>...]/`, where the tag reflects whichever non-default
CLI flags were passed (e.g. `--algorithm adaptive_legacy --rsrp-threshold-dbm -95` -->
`results/main_adaptive_legacy_rsrp-95/`), so different sweep conditions don't collide.

### Configuration (`config.yaml`)

Every parameter that defines a run lives in `config.yaml`, grouped by topic.
Command-line flags (`python main.py --help` for the full list) override individual
values for one run without editing the file.

| Section | Controls |
|---|---|
| `topology` | scenario type (uma/rma/umi), ring count, UE count, anchor/GNSS probabilities, anchor selection mode |
| `antenna` | array size, window, azimuth offset |
| `downtilt` | candidate downtilt sweep (start/end/step) |
| `channel` | carrier frequency, transmit power, bandwidth, noise temperature, LOS/shadow-fading mode, LOS state persistence |
| `kpi` | coverage SINR threshold, RSRP threshold, handover mode, tracked SINR percentiles |
| `mobility` | cluster mobility mode, cluster count/size, hotspot demand-state splits |
| `simulation` | tilt-control interval count, steady-state window, environment seed, which algorithm to run |
| `algorithms` | `adaptive_legacy` (rule thresholds) and `drl` (policy, state type, reward type, anchor-handling, diagnostics) |

`main.py` loads this file once, through `helpers.utils.load_config()`, applies CLI
overrides, and passes the whole nested dictionary into `SimulationEngine`.

## Tilt Control Algorithms

**Adaptive Legacy** (`helpers/control/tilt_controller.py`, `AdaptiveLegacyTiltController`) — a
reactive, rule-based per-sector controller that steps the downtilt up or down each
interval based on two pooled metrics, overshoot and edge coverage, against fixed
thresholds. A sector with no data this interval (e.g. a boundary sector with no real
geographic neighbor) holds its current tilt rather than resetting.

**DRL** (`helpers/control/tilt_controller.py`'s `RLTiltController`, policy in `drl/`) — an
independent policy per sector, trained online across intervals:
- **DQN** (`drl/dqn.py`, default) or **PPO** (`drl/ppo.py`, continuous action
  floor-quantized to the downtilt sweep) — `algorithms.drl.policy_name`.
- **Random** (`drl/random_policy.py`, `--model random`) — untrained baseline, used as
  the lower-bound reference DRL should beat.

State is one of four representations (`algorithms.drl.state_type`): own near/mid/far
occupancy+SINR plus coarse neighbor info (`region_aligned`, default); own fine-grid-tile
occupancy+SINR (`cell_aligned`); own polar-grid (radial x azimuthal) bins
(`polar_whole_neighbor`); or polar own-bins plus full regional neighbor features
(`polar_region_neighbor`). Reward is the network-wide covered-UE fraction, or its
interval-over-interval delta (`algorithms.drl.reward_type`). Only one real action is
taken per interval, so `algorithms.drl.dqn.train_steps_per_interval` controls how many
gradient steps replay the growing buffer at each interval boundary — this does not add
extra environment interaction, it just extracts more training signal from what's already
collected.

## Simulation Engine: Blocks and Interconnections

`SimulationEngine` (`helpers/simulation_engine.py`) wires the components below together.
Some are built once, at construction; others exchange data every measurement draw or
every tilt-control interval.

```mermaid
flowchart TB
    TOPO[Cellular Topology]
    UEDROP[UE Drop]
    MOB[Mobility]
    CS[Channel State]
    ETILT[Electrical Downtilt]
    KPI[KPI Manager]
    RIP[Region Info Provider]
    TCA[Tilt Control Algorithm]
    DRLP[DRL Policy]

    TOPO -. site positions .-> UEDROP
    TOPO -. coverage geometry .-> MOB
    TOPO -. site/sector positions .-> CS
    TOPO -. bs_xy .-> KPI
    UEDROP -. initial cluster positions .-> MOB

    MOB -- ut_loc, every draw --> CS
    CS -- pathloss + angles, every draw --> KPI
    KPI -- set sweep / current tilt, every draw --> ETILT
    ETILT -- gain at that tilt, every draw --> KPI
    KPI -- per-UE RSRP/SINR, every draw --> RIP
    RIP -- pooled state + reward, every interval --> TCA
    TCA -- state, every interval --> DRLP
    DRLP -- action + train, every interval --> TCA
    TCA -. new tilt decision, next interval .-> KPI
```

Dashed arrows are wired once, at construction. Solid arrows are exchanged during the run.
The last arrow is the closed loop: a controller's tilt decision does not reach the antenna
model directly — it becomes an input to KPI Manager's *next* interval of pooling, which is
where Electrical Downtilt is actually updated.

**Cellular Topology** (`helpers/topology/cellular_topology.py`, `CellularTopology`) — builds the
hexagonal site/sector grid once; every other block reads its geometry from this.
Indoor/outdoor labels come from sector blocks: each sector is cut into near/mid/far bands and each band into
equal-angle slices (`topology.sector_blocks`); every block is entirely indoor or entirely outdoor, with a fixed
outdoor quota per band in every sector.

![Hex topology](results/tests/phase1_topology/hex_topology.png)

**UE Drop** (`helpers/topology/ue_drop.py`) — samples cluster and member UE positions, including
the elliptical (radial/tangential) scatter around each cluster's reference point.

**Mobility** (`helpers/topology/mobility.py`, `HotspotDemandMobility`) — owns each cluster's
current reference point and member positions, redistributing clusters across
near/mid/far demand regions on a hold/jump cadence.

![UE placement by region](results/tests/phase3_ue_mobility/ue_placement.png)

**Channel State** (`helpers/channel/channel_state.py`) — `LargeScaleChannel` draws a fresh
pathloss and shadow-fading state every measurement interval (large-scale only; no
fast/frequency-selective fading); `LosStatePersistence` optionally holds each UE's
LOS/NLOS state fixed while its cluster isn't jumping, avoiding an unrealistic
per-interval LOS flip-flop (`channel.los_state_persistence_enabled`).

![LOS state holding through holds, flip-flopping without persistence](results/tests/phase3_ue_mobility/los_persistence.png)

**Electrical Downtilt** (`helpers/antenna/electrical_downtilt.py`, `ElectricalDowntilt`) — one
instance per sector; holds its current downtilt and exposes the array's gain pattern at
that tilt.

<table>
<tr>
<td><img src="results/tests/phase2_tilt_effect/tilt_effect.png" width="420" alt="Effect of electrical downtilt"></td>
<td><img src="results/tests/phase2_antenna_pattern/element_pattern.png" width="420" alt="Antenna element pattern"></td>
</tr>
</table>

**KPI Manager** (`helpers/measurement/kpi_manager.py`, `KpiManager`) — combines a channel state and
the sectors' current gain patterns into per-UE received power, then SINR, RSRP, coverage,
and overshoot. It is the only block that ever changes a sector's tilt — momentarily,
while sweeping candidate tilts or scoring a controller's chosen one. This is the chain
that makes tilt control possible at all: downtilting trades near-region coverage for
far-region coverage, and the magnitude of that trade is exactly what a controller has to
learn.

<table>
<tr>
<td><img src="results/tests/phase2_tilt_sensitivity/own_tilt_by_region.png" width="420" alt="Own-tilt effect on coverage by region"></td>
<td><img src="results/tests/phase2_tilt_sensitivity/neighbor_tilt_factorial.png" width="420" alt="Neighbor-tilt effect, own x neighbor1 x neighbor2 factorial"></td>
</tr>
</table>

**Region Info Provider** (`helpers/measurement/region_info_provider.py`) — `RegionInfoProvider`
accumulates per-UE measurements into occupancy and SINR percentiles at whatever
granularity the active state type needs (near/mid/far, fine-grid tile, or polar
radial x azimuthal — all three built from the same generic accumulate/compute class, just
a different location-to-region map); `CoverageRewardTracker` turns covered-UE counts into
the network-wide reward, independent of any region map or anchor status;
`classify_non_anchor_regions` infers a non-anchor UE's near/far region from an idealized
per-sector RSRP/SINR radio map when `non_anchor_region_handling=radio_map`. This is the
step that makes partial-anchor DRL (below) work nearly as well as full-anchor DRL: most
non-anchor UEs can still be placed in the right region from their measurements alone.

<table>
<tr>
<td><img src="results/tests/phase4_region_info/region_maps.png" width="420" alt="Near/mid/far, tile, and polar region maps"></td>
<td><img src="results/tests/phase4_region_info/radio_map_accuracy.png" width="420" alt="Radio-map non-anchor region classification accuracy"></td>
</tr>
</table>

**Tilt Control Algorithm** (`helpers/control/tilt_controller.py`, `drl/`) — described above. Once
per interval, it reads Region Info Provider's pooled state and reward and produces its
next downtilt decision.

See `scripts/tests/README.md` for the full per-component verification suite these plots
are drawn from (five phases: geometry, physics/tilt-sensitivity, mobility/LOS,
measurement-aggregation/state/reward, and the closed loop).

## Results

Steady-state mean coverage (last 50 of 1000 tilt-control intervals), RSRP threshold
-75 dBm, tx power 49 dBm, region-aligned state:

| Policy | Steady-state coverage |
|---|---|
| DRL, 100% anchor | 0.794 |
| DRL, 20% anchor + radio-map inference | 0.794 |
| DRL, 20% anchor, no inference | 0.774 |
| Adaptive Legacy | 0.760 |
| Random | 0.753 |

![Coverage vs. time, RSRP threshold -75 dBm, tx power 49 dBm](results/rsrp-75_tx49_coverage_vs_time.png)

Same comparison at RSRP threshold -95 dBm, tx power 30 dBm (last 50 of 1000 intervals):

| Policy | Steady-state coverage |
|---|---|
| DRL, 20% anchor + radio-map inference | 0.765 |
| DRL, 100% anchor | 0.762 |
| DRL, 20% anchor, no inference | 0.747 |
| Adaptive Legacy | 0.737 |
| Random | 0.730 |

![Coverage vs. time, RSRP threshold -95 dBm, tx power 30 dBm](results/rsrp-95_tx30_coverage_vs_time.png)

DRL beats Adaptive Legacy, which in turn beats Random, consistently across every
RSRP-threshold/tx-power condition tested so far. The radio-map-inferred partial-anchor
case tracks the 100%-anchor case closely despite only ~20% of UEs reporting their real
location, and clearly beats the same partial-anchor fraction without inference — each
comparison figure above includes that 100%-anchor vs. radio-map vs. no-inference
breakdown directly. See `scripts/plots/plot_coverage_comparison.py` and the specs under
`scripts/plots/specs/` (`rsrp75_tx49.json`, `rsrp95_tx30.json`, `rsrp_threshold.json`,
`tx44_rsrp75.json`) to regenerate these or any other tested RSRP-threshold/tx-power
condition.

## Future Extensions

- Independently calibrate RMa/UMi scenario geometry (hotspot near/mid/far cuts,
  spatial-grid cell size, mobility deviation radii, downtilt sweep range) — currently
  placeholder values copied from UMa, not yet scenario-specific.
- Azimuthal breakdown of own-tilt coverage effect (not just by near/mid/far region) —
  see `scripts/tests/phase2_tilt_sensitivity.py`.
- Per-sector local/global reward decomposition — the DRL reward is currently a single
  network-wide coverage-ratio scalar; no per-sector contribution is instrumented, so
  `scripts/drl_diagnostics_report.py`'s reward diagnostics stop at that single signal.
- Joint or coordinated multi-sector tilt search for DRL, instead of independent
  per-sector decisions.
- Coupling to a real scheduler/traffic model, instead of a per-UE SINR snapshot.
