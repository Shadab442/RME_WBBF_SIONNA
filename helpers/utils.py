"""Configuration loading, logging, simulation plots, and mobility animations."""

import logging
import math
import os

import numpy as np
import yaml
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import Ellipse

_CONFIG_PATH = os.path.join(os.path.dirname(__file__), "..", "config.yaml")


def load_config() -> dict:
    with open(_CONFIG_PATH) as f:
        return yaml.safe_load(f)


# Function-level tracing between INFO (20) and DEBUG (10).
FUNCTION = 15
logging.addLevelName(FUNCTION, "FUNCTION")


def _log_function(self, message, *args, **kwargs):
    if self.isEnabledFor(FUNCTION):
        # Attribute log records to the caller of this wrapper.
        kwargs.setdefault("stacklevel", 2)
        self._log(FUNCTION, message, args, **kwargs)


logging.Logger.function = _log_function


class RepoLogging:
    """Configure shared root logging once per entry point.

    Levels: WARNING (30) for recoverable issues, INFO (20) for progress,
    FUNCTION (15) for function/block tracing, and DEBUG (10) for detailed diagnostics.
    Modules obtain their logger through get_logger(__name__).
    """

    LEVELS = {"WARNING": logging.WARNING, "INFO": logging.INFO,
             "FUNCTION": FUNCTION, "DEBUG": logging.DEBUG}
    _configured = False

    @classmethod
    def configure(cls, level: str = "INFO", overrides: dict = None) -> None:
        """Configure the root level and install a shared handler once.

        :param overrides: optional {logger_name: level_name} per-module levels.
            The handler remains unfiltered so overrides can be more or less verbose.
        """
        if not cls._configured:
            handler = logging.StreamHandler()
            handler.setFormatter(logging.Formatter(
                fmt="%(asctime)s | %(levelname)-8s | %(name)s.%(funcName)s | %(message)s",
                datefmt="%Y-%m-%d %H:%M:%S",
            ))
            logging.getLogger().addHandler(handler)
            cls._configured = True
        logging.getLogger().setLevel(cls.LEVELS[level])
        for name, override_level in (overrides or {}).items():
            logging.getLogger(name).setLevel(cls.LEVELS[override_level])

    @staticmethod
    def add_argument(parser) -> None:
        """Add --log-level and repeatable --log-level-override MODULE=LEVEL arguments."""
        parser.add_argument("--log-level", choices=list(RepoLogging.LEVELS), default="INFO",
                            help="Logging verbosity (default: INFO).")
        parser.add_argument("--log-level-override", action="append", default=[], metavar="MODULE=LEVEL",
                            help="Per-module level override, e.g. helpers.measurement.kpi_manager=DEBUG. "
                                "Repeatable for multiple modules.")

    @staticmethod
    def parse_overrides(raw_overrides: list) -> dict:
        """Parse MODULE=LEVEL entries into the logger-level mapping used by configure()."""
        overrides = {}
        for item in raw_overrides:
            name, sep, level = item.partition("=")
            if not sep or level not in RepoLogging.LEVELS:
                raise ValueError(f"--log-level-override must be MODULE=LEVEL with LEVEL in "
                                f"{list(RepoLogging.LEVELS)}; got {item!r}")
            overrides[name] = level
        return overrides


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)


logger = get_logger(__name__)


# Palette for combinations of site colors and three sectors per site.
_SECTOR_COLOR_PALETTE = [
    "tab:blue", "tab:orange", "tab:green", "tab:red", "tab:purple",
    "tab:brown", "tab:pink", "tab:gray", "tab:olive", "tab:cyan",
    "navy", "darkgreen",
]


def greedy_graph_coloring(adjacent: np.ndarray) -> np.ndarray:
    """Assign colors greedily in descending vertex-degree order.

    :param adjacent: [num_nodes, num_nodes] symmetric bool adjacency, diagonal False.
    :output: [num_nodes] zero-based color indices; adjacent nodes differ.
    """
    num_nodes = adjacent.shape[0]
    colors = -np.ones(num_nodes, dtype=int)
    # Color higher-degree vertices first.
    order = np.argsort(-adjacent.sum(axis=1))
    for node in order:
        used_by_neighbors = set(colors[adjacent[node]].tolist()) - {-1}
        c = 0
        while c in used_by_neighbors:
            c += 1
        colors[node] = c
    return colors


def compute_site_coloring(site_loc) -> np.ndarray:
    """Color the nearest-neighbor site graph so adjacent sites differ.

    :param site_loc: [num_sites, 2] site coordinates.
    :output: [num_sites] zero-based color indices.
    """
    site_loc_np = site_loc.detach().cpu().numpy() if hasattr(site_loc, "detach") else np.asarray(site_loc)
    dist = np.linalg.norm(site_loc_np[:, None, :] - site_loc_np[None, :, :], axis=-1)
    np.fill_diagonal(dist, np.inf)
    min_dist = dist.min()
    adjacent = dist <= min_dist * 1.05  # small tolerance around the true nearest-neighbor spacing
    return greedy_graph_coloring(adjacent)


def compute_sector_index(xy, site_xy, num_sectors_per_site: int = 3) -> np.ndarray:
    """Assign points to angular sectors around their matched sites.

    Uses the standard boresight convention (60/180/300 degrees for three
    sectors), independently of radio attachment.

    :param xy, site_xy: [N, 2] points and corresponding site positions.
    :output: [N] indices in [0, num_sectors_per_site).
    """
    xy_np = np.asarray(xy)
    site_xy_np = np.asarray(site_xy)
    delta = xy_np - site_xy_np
    angle = np.mod(np.arctan2(delta[:, 1], delta[:, 0]), 2 * math.pi)
    wedge = 2 * math.pi / num_sectors_per_site
    return np.floor(angle / wedge).astype(int) % num_sectors_per_site


def compute_cell_colors(xy, site_loc, num_sectors_per_site: int = 3):
    """Color points by nearest-site graph color and angular sector index.

    :param xy: [N, 2] points.
    :param site_loc: [num_sites, 2] site coordinates.
    :output: (colors, nearest_site_idx), a list of N color strings and [N] indices.
    """
    xy_np = np.asarray(xy)
    site_loc_np = site_loc.detach().cpu().numpy() if hasattr(site_loc, "detach") else np.asarray(site_loc)
    dist = np.linalg.norm(xy_np[:, None, :] - site_loc_np[None, :, :], axis=-1)
    nearest_site_idx = dist.argmin(axis=-1)

    site_color_idx = compute_site_coloring(site_loc_np)
    sector_idx = compute_sector_index(xy_np, site_loc_np[nearest_site_idx], num_sectors_per_site)
    combined_idx = site_color_idx[nearest_site_idx] * num_sectors_per_site + sector_idx
    colors = [_SECTOR_COLOR_PALETTE[i % len(_SECTOR_COLOR_PALETTE)] for i in combined_idx]
    return colors, nearest_site_idx


def add_cluster_ellipses(ax, cluster_centers, cluster_radius, edgecolors=None, **ellipse_kwargs):
    """Draw fixed-radius cluster outlines.

    :param cluster_centers: [num_clusters, 2] center coordinates.
    :param cluster_radius: shared outline radius [m].
    :param edgecolors: optional per-cluster colors overriding the uniform edgecolor.
    :output: list of Ellipse patches.
    """
    style = dict(fill=False, edgecolor="black", linewidth=1.0, alpha=0.6)
    style.update(ellipse_kwargs)
    patches = []
    for i, (cx, cy) in enumerate(cluster_centers):
        this_style = dict(style, edgecolor=edgecolors[i]) if edgecolors is not None else style
        patch = Ellipse((float(cx), float(cy)), width=2 * cluster_radius, height=2 * cluster_radius, **this_style)
        ax.add_patch(patch)
        patches.append(patch)
    return patches


def plot_scenario(grid, ut_loc=None, colors=None, show_sectors: bool = True,
                  cluster_centers=None, cluster_radius=None, **grid_kwargs):
    """Draw the hex grid with optional UE positions and cluster outlines.

    ut_loc has shape [num_ut, 2 or 3]. colors, when supplied, contains literal
    per-UE color specifications.
    """
    fig = grid.show(show_sectors=show_sectors, **grid_kwargs)
    ax = fig.gca()
    if cluster_centers is not None:
        add_cluster_ellipses(ax, cluster_centers, cluster_radius)
    if ut_loc is not None:
        xy = ut_loc[:, :2].detach().cpu().numpy()
        # Use literal per-UE colors without a colormap.
        ax.scatter(xy[:, 0], xy[:, 1], c=colors, marker="x", label=None if colors is not None else "UE")
        if colors is None:
            ax.legend()
    return fig


def save_scenario(path: str, grid, ut_loc=None, colors=None, dpi: int = 150, **kwargs) -> None:
    """Draw the scenario, save it to path, and close the figure."""
    fig = plot_scenario(grid, ut_loc, colors, **kwargs)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


class LiveMetricsPlot:
    """Save an updated reward/loss plot after each interval.

    :ivar path: output PNG path, overwritten on update().
    """

    def __init__(self, out_dir: str, filename: str = "reward_loss_live.png", update_every: int = 1,
                moving_average_window: int = 20, xlabel: str = "tilt control interval"):
        """Configure the live progress plot.

        :param moving_average_window: trailing window for the bold reward trend;
            shrinks near the start. Raw rewards remain visible as a faint trace.
        :param xlabel: label describing the interval/episode counter.
        """
        self.path = os.path.join(out_dir, filename)
        self.update_every = update_every
        self.moving_average_window = moving_average_window
        self.reward_history = []  # per interval: mean reward across sectors
        self.loss_history = []    # per interval: mean loss, nan where no training happened

        self.fig, (self.ax_reward, self.ax_loss) = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
        self.reward_raw_line, = self.ax_reward.plot([], [], color="tab:blue", alpha=0.25, linewidth=1, label="raw")
        self.reward_ma_line, = self.ax_reward.plot(
            [], [], color="tab:blue", linewidth=2, label=f"moving avg ({moving_average_window})")
        self.ax_reward.set_ylabel("mean reward")
        self.ax_reward.legend(loc="best", fontsize=8)
        self.loss_line, = self.ax_loss.plot([], [], color="tab:red")
        self.ax_loss.set_ylabel("mean loss")
        self.ax_loss.set_xlabel(xlabel)
        self.fig.tight_layout()

    @staticmethod
    def _moving_average(values: list, window: int) -> np.ndarray:
        """Compute trailing means over [max(0, i-window+1), i] for each index i."""
        values = np.asarray(values, dtype=float)
        return np.array([values[max(0, i - window + 1):i + 1].mean() for i in range(len(values))])

    def update(self, interval: int, reward_per_sector: np.ndarray, loss: float) -> None:
        logger.function("LiveMetricsPlot.update start: interval=%d", interval)
        self.reward_history.append(float(np.nanmean(reward_per_sector)))
        self.loss_history.append(float(loss))

        if (interval + 1) % self.update_every != 0:
            logger.function("LiveMetricsPlot.update end: skipped (update_every)")
            return

        x = np.arange(len(self.reward_history))
        self.reward_raw_line.set_data(x, self.reward_history)
        self.reward_ma_line.set_data(x, self._moving_average(self.reward_history, self.moving_average_window))
        self.ax_reward.relim()
        self.ax_reward.autoscale_view()

        self.loss_line.set_data(x, self.loss_history)
        self.ax_loss.relim()
        self.ax_loss.autoscale_view()

        self.fig.savefig(self.path, dpi=100)
        logger.debug("LiveMetricsPlot.update: saved to %s", self.path)
        logger.function("LiveMetricsPlot.update end")

    def close(self) -> None:
        plt.close(self.fig)


class _MobilityAnimationUpdater:
    """FuncAnimation callback that retains scatter, outline, and axes state."""

    def __init__(self, ax, scatter, ellipses, position_history, ref_xy_history, mobility_model):
        self.ax = ax
        self.scatter = scatter
        self.ellipses = ellipses
        self.position_history = position_history
        self.ref_xy_history = ref_xy_history
        self.mobility_model = mobility_model

    def __call__(self, frame):
        self.scatter.set_offsets(self.position_history[frame, :, :2])
        artists = [self.scatter]
        if self.ellipses is not None:
            for patch, (cx, cy) in zip(self.ellipses, self.ref_xy_history[frame]):
                patch.set_center((float(cx), float(cy)))
            artists.extend(self.ellipses)
        self.ax.set_title(f"{self.mobility_model}: tilt control interval {frame}")
        return artists


def save_mobility_animation(cfg, out_dir, topology, position_history, ref_xy_history=None,
                            deviation_radius=None, member_group_idx=None):
    """Save one animation frame per measured tilt-control interval.

    Keep UE colors fixed from the initial cluster site/sector assignment.
    When reference-point history is supplied, update fixed-radius cluster
    outlines alongside the UE positions.
    """
    logger.function("save_mobility_animation start")
    mobility_model = cfg["mobility"]["common"]["cluster_mobility_mode"]
    num_tilt_control_intervals = cfg["simulation"]["num_tilt_control_intervals"]
    animation_fps = cfg["simulation"].get("animation_fps", 10)

    fig = topology.grid.show(show_sectors=True)
    ax = fig.gca()
    # Reserve title space because animation frames use a fixed canvas size.
    fig.subplots_adjust(top=0.90)
    xy0 = position_history[0, :, :2]

    colors = None
    if ref_xy_history is not None and member_group_idx is not None:
        cluster_colors, _ = compute_cell_colors(ref_xy_history[0], topology.site_loc, topology.num_sectors_per_site)
        colors = [cluster_colors[g] for g in member_group_idx.tolist()]
    scatter = ax.scatter(xy0[:, 0], xy0[:, 1], marker="x", color=colors if colors is not None else "tab:red")

    ellipses = None
    if ref_xy_history is not None:
        ellipses = add_cluster_ellipses(ax, ref_xy_history[0], deviation_radius)

    update = _MobilityAnimationUpdater(ax, scatter, ellipses, position_history, ref_xy_history, mobility_model)
    animation = FuncAnimation(fig, update, frames=num_tilt_control_intervals, blit=False)
    path = os.path.join(out_dir, "mobility_animation.gif")
    animation.save(path, writer=PillowWriter(fps=animation_fps))
    plt.close(fig)
    logger.info(f"Saved: {path}")
    logger.function("save_mobility_animation end")


def tilt_grid(start_deg, end_deg, step_deg) -> np.ndarray:
    """Tilt values start, start+step, ... up to end (inclusive), never beyond end."""
    grid = np.arange(start_deg, end_deg + step_deg, step_deg)
    return grid[grid <= end_deg + 1e-9 * abs(step_deg)]
