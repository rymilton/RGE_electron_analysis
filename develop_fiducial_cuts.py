import awkward as ak
import uproot
import glob
import argparse
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as colors
import mplhep as hep
from scipy.optimize import curve_fit

hep.style.use("CMS")
from scipy.special import erf

# Bin edges defined once at module level so worker processes and the
# main process agree on binning when combining histograms.
THETA_BINS = np.linspace(5, 45, 41)  # 1 degree bins
# Only theta slices within these ranges (degrees) are fit, for each region
FIT_THETA_RANGES = {
    1: (11, 30),
    2: (11, 30),
    3: (10, 21),
}
# 2 mm bins for regions 1 and 2, 3 mm bins for region 3
REGION_EDGE_BINS = {
    1: np.linspace(0, 50, 251),
    2: np.linspace(0, 80, 401),
    3: np.linspace(0, 126, 421),
}
SECTORS = range(1, 7)
REGIONS = range(1, 4)

# Plot label for the particles used in each DC region, for each --particles option
PARTICLE_LABELS = {
    "electrons": {1: "$e^-$", 2: "$e^-$", 3: "$e^-$"},
    "pions": {1: "$\\pi^+$", 2: "$\\pi^+$, $\\pi^-$", 3: "$\\pi^-$"},
    "hadrons": {1: "positive hadrons", 2: "all hadrons", 3: "negative hadrons"},
}


def gaus(x, a, mu, sigma_squared):
    return a * np.exp(-((x - mu) ** 2) / (2 * sigma_squared))


def constant_fit(x, a):
    return a


def trinomial_fit(x, a, b, c, d):
    return a * x**3 + b * x**2 + c * x + d


def region1_fit(theta, a, b, theta0, w):
    return a + b * erf((theta - theta0) / w)


def parse_arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input_directory",
        default="/volatile/clas12/rmilton/rge_datasets/pass1_withfmt/torus-1/C_D2/020150/ntuples/",
        help="Directory containing ROOT files after skimming events with no trigger electron",
        type=str,
    )
    parser.add_argument(
        "--output_directory",
        default="./plots/C_D2/fiducial_cuts/",
        help="Directory to save output plots",
        type=str,
    )
    parser.add_argument(
        "--title",
        default="RG-E LD2+C: 20150 Pass 1",
        help="Plot title",
        type=str,
    )
    parser.add_argument(
        "--njobs",
        default=16,
        help="Number of parallel worker processes",
        type=int,
    )
    parser.add_argument(
        "--theta_slice_width",
        default=1,
        help="Width (in degrees) of each theta slice for the edge fits",
        type=float,
    )
    parser.add_argument(
        "--min_entries",
        default=50,
        help="Skip theta slices with fewer than this many entries",
        type=int,
    )
    parser.add_argument(
        "--log_derivative",
        action="store_true",
        help="Fit the derivative of log(counts) instead of the derivative of counts",
    )
    parser.add_argument(
        "--log_count_threshold",
        default=0.05,
        help="With --log_derivative, only use bins with counts above this fraction "
        "of the largest bin (below 20 cm) when finding and fitting the peak",
        type=float,
    )
    parser.add_argument(
        "--per_sector",
        action="store_true",
        help="Fit a separate cut for each sector instead of one cut for all sectors combined",
    )
    parser.add_argument(
        "--particles",
        default="electrons",
        choices=["electrons", "pions", "hadrons"],
        help="Which particles to use: electrons, pions, or all hadrons",
    )
    parser.add_argument(
        "--pcal_cuts",
        action="store_true",
        help="Only use tracks with PCAL_V > 9 and PCAL_W > 9",
    )
    flags = parser.parse_args()
    return flags


def select_particles(particles, particle_type, region_num, pcal_cuts=False):
    """
    Track mask for the chosen particle type in a DC region.
    electrons: pid 11 in every region.
    pions / hadrons: positive in region 1, both charges in region 2, negative in region 3.
    hadrons excludes leptons (e, mu) and unidentified tracks (pid 0).
    pcal_cuts: also require PCAL_V > 9 and PCAL_W > 9.
    """
    pid = particles["pid"]
    if particle_type == "electrons":
        selected = pid == 11
    else:
        if particle_type == "pions":
            selected = (pid == 211) | (pid == -211)
        else:
            selected = (abs(pid) != 11) & (abs(pid) != 13) & (pid != 0)
        if region_num == 1:
            selected = (selected) & (particles["charge"] > 0)
        elif region_num == 3:
            selected = (selected) & (particles["charge"] < 0)
    if pcal_cuts:
        selected = (
            (selected) & (particles["PCAL_V"] > 9) & (particles["PCAL_W"] > 9)
        )
    return selected


def compute_histograms(input_file, particle_type="electrons", pcal_cuts=False):
    """
    Worker function: reads one file and returns the 2D histogram counts
    (theta vs. edge) for each (sector, region), to be summed in the main process.
    """
    with uproot.open(input_file + ":reconstructed") as f:
        particles = f.arrays(
            filter_name=[
                "pid",
                "charge",
                "DC_region1_edge",
                "DC_region1_x",
                "DC_region1_y",
                "DC_region1_z",
                "DC_region2_edge",
                "DC_region2_x",
                "DC_region2_y",
                "DC_region2_z",
                "DC_region3_edge",
                "DC_region3_x",
                "DC_region3_y",
                "DC_region3_z",
                "sector",
                "status",
                "PCAL_V",
                "PCAL_W",
                "has_trigger_electron",
            ]
        )
    particles = particles[particles["has_trigger_electron"]]
    # Drop the per-event field so per-track masks can be applied to everything at once
    particles = particles[[f for f in particles.fields if f != "has_trigger_electron"]]

    def get_DC_theta(DC_x, DC_y, DC_z):
        return np.degrees(np.arccos(DC_z / np.sqrt(DC_x**2 + DC_y**2 + DC_z**2)))

    for i in range(1, 4):
        particles[f"DC_region{i}_theta"] = get_DC_theta(
            particles[f"DC_region{i}_x"],
            particles[f"DC_region{i}_y"],
            particles[f"DC_region{i}_z"],
        )

    file_histograms = {}
    for sector in SECTORS:
        file_histograms[sector] = {}
        for region_num in REGIONS:
            mask = (
                (particles["sector"] == sector)
                & (select_particles(particles, particle_type, region_num, pcal_cuts))
                & (particles[f"DC_region{region_num}_edge"] > -9999)
            )
            selected = particles[mask]

            theta_vals = np.asarray(
                ak.flatten(selected[f"DC_region{region_num}_theta"])
            )
            edge_vals = np.asarray(ak.flatten(selected[f"DC_region{region_num}_edge"]))

            counts, _, _ = np.histogram2d(
                theta_vals,
                edge_vals,
                bins=[THETA_BINS, REGION_EDGE_BINS[region_num]],
            )
            file_histograms[sector][region_num] = counts

    return file_histograms


def make_empty_accumulator():
    return {
        sector: {
            region_num: np.zeros(
                (len(THETA_BINS) - 1, len(REGION_EDGE_BINS[region_num]) - 1)
            )
            for region_num in REGIONS
        }
        for sector in SECTORS
    }


def _draw_edge_means_and_cut(ax, edge_means_theta, cut_value):
    """
    Overlay the per-theta-slice edge means and the cut value.
    edge_means_theta columns: 0 = mean, 1 = theta.
    """
    ax.scatter(
        edge_means_theta[:, 1], edge_means_theta[:, 0], color="tab:blue", label="Edge means"
    )
    ax.hlines(
        y=cut_value,
        xmin=0,
        xmax=45,
        color="tab:blue",
        label=f"Cut {cut_value:.1f} cm",
    )
    ax.legend(loc="upper left", fontsize=14)


def plot_histograms(
    accumulated,
    output_directory,
    fitted_gaussian_values=None,
    fit_values=None,
    title=None,
    per_sector=False,
    particle_type="electrons",
):
    """
    theta vs. edge 2D histograms with 3 region panels: one figure per sector, plus one for all sectors.
    With per_sector, the fits are dicts keyed by sector and each sector figure shows its own cut.
    """
    sector_groups = {f"Sector {sector}": [sector] for sector in SECTORS}
    sector_groups["All sectors"] = list(SECTORS)

    for label, sectors in sector_groups.items():
        if per_sector and fitted_gaussian_values is not None and len(sectors) > 1:
            continue  # no combined cut when fitting per sector
        fig, axs = plt.subplots(1, 3, figsize=(24, 8))
        for region_num in REGIONS:
            ax = axs[region_num - 1]
            counts = sum(accumulated[sector][region_num] for sector in sectors)
            mesh = ax.pcolormesh(
                THETA_BINS,
                REGION_EDGE_BINS[region_num],
                counts.T,
                norm=colors.LogNorm(),
            )
            fig.colorbar(mesh, ax=ax)
            ax.set_xlabel("$\\theta$ (deg.)")
            ax.set_ylabel("Edge (cm)")
            ax.set_title(
                f"DC Region {region_num}: {PARTICLE_LABELS[particle_type][region_num]}"
            )
            if fitted_gaussian_values is not None:
                means = fitted_gaussian_values
                cuts = fit_values
                if per_sector:
                    means = fitted_gaussian_values[sectors[0]]
                    cuts = fit_values[sectors[0]]
                _draw_edge_means_and_cut(
                    ax,
                    means[region_num - 1],
                    cuts[region_num - 1],
                )

        if title is not None:
            plt.suptitle(title + f"\n {label}", y=0.96)
        plt.tight_layout()
        suffix = "_withfits" if fitted_gaussian_values is not None else ""
        file_label = label.lower().replace(" ", "")
        plt.savefig(
            os.path.join(output_directory, f"DC_edge_theta_{file_label}{suffix}.png"),
            bbox_inches="tight",
        )
        plt.close()


def _fit_edge(
    counts,
    edge_centers,
    title,
    save_path,
    log_derivative=False,
    log_count_threshold=0.05,
):
    """
    Plot the edge counts and their derivative (up to 20 cm), and fit a Gaussian to
    the highest peak of the derivative below 10 cm. Returns the Gaussian mean
    (nan if the fit fails).
    With log_derivative, bins with fewer counts than log_count_threshold times
    the largest bin are ignored, since log(N) is noisy at low counts.
    """
    with np.errstate(divide="ignore"):
        log_counts = np.where(counts > 0, np.log(counts), np.nan)

    if log_derivative:
        deriv = np.gradient(log_counts, edge_centers)
    else:
        deriv = np.gradient(counts, edge_centers)

    # Edges below 20 cm are plotted; the peak search and Gaussian fit only use
    # edges below 10 cm, and the Gaussian mean is bounded to [0, 10] cm
    plot_edge_max = 20
    fit_edge_min = 0
    fit_edge_max = 10

    mask = edge_centers < plot_edge_max
    edge_centers = edge_centers[mask]
    counts = counts[mask]
    log_counts = log_counts[mask]
    deriv = deriv[mask]

    fig, axs = plt.subplots(2, 1, figsize=(8, 12), sharex=True)

    axs[0].step(edge_centers, counts, where="mid", color="tab:blue")
    axs[0].set_ylabel("edge counts")
    axs[0].set_title(title)
    axs[0].set_yscale("log")

    axs[1].plot(edge_centers, deriv, color="tab:blue")
    if log_derivative:
        axs[1].set_ylabel("d log(N) / d edge")
    else:
        axs[1].set_ylabel("d N / d edge")
    axs[1].set_xlabel("edge (cm)")

    peak_mask = (edge_centers > fit_edge_min) & (edge_centers < fit_edge_max)
    axs[1].axvline(fit_edge_max, color="gray", linestyle="dotted", label="fit limit")
    if log_derivative:
        count_threshold = log_count_threshold * np.max(counts)
        peak_mask = (peak_mask) & (counts >= count_threshold)
        axs[0].axhline(
            count_threshold,
            color="red",
            linestyle="dashed",
            alpha=0.5,
            label=f"{log_count_threshold:g} x max bin",
        )
        axs[0].legend(loc="lower right", fontsize=14)

    # With --log_derivative, a slice with mostly empty bins can be all NaN (log(0))
    if np.all(np.isnan(deriv[peak_mask])):
        plt.close()
        return np.nan

    max_deriv_index = np.nanargmax(deriv[peak_mask])

    peak_derivative = edge_centers[peak_mask][max_deriv_index]
    peak_value = deriv[peak_mask][max_deriv_index]

    # Fit only within +-1 of the peak, and (with --log_derivative) only bins above the count threshold
    fit_mask = (
        (edge_centers > peak_derivative - 1)
        & (edge_centers < peak_derivative + 1)
        & (peak_mask)
    )

    lower_y_lim = np.min(deriv[~np.isnan(deriv)]) * 1.05
    # Show the whole derivative, including any peaks above the fit limit
    upper_y_lim = np.nanmax(deriv) * 1.05

    axs[1].vlines(
        x=peak_derivative,
        ymin=lower_y_lim,
        ymax=upper_y_lim,
        colors="red",
        linestyle="dashed",
        alpha=0.5,
    )

    axs[1].set_ylim(lower_y_lim, upper_y_lim)

    try:
        popt, pcov = curve_fit(
            gaus,
            edge_centers[fit_mask],
            deriv[fit_mask],
            p0=(
                peak_value,
                peak_derivative,
                1,
            ),
            # Keep the Gaussian mean inside the 0-10 cm fit window
            bounds=(
                [-np.inf, fit_edge_min, -np.inf],
                [np.inf, fit_edge_max, np.inf],
            ),
        )

        # A mean that ended on a bound means the fit failed to find the peak
        if np.isclose(popt[1], fit_edge_min, atol=1e-3) or np.isclose(
            popt[1], fit_edge_max, atol=1e-3
        ):
            plt.close()
            return np.nan

        mean = popt[1]

        axs[1].plot(edge_centers, gaus(edge_centers, *popt), color="red")
        for ax in axs:
            ax.axvline(mean, color="red", label=f"Mean {mean:.2f} cm")
        axs[1].legend(loc="upper right", fontsize=14)

        plt.tight_layout()
        plt.savefig(save_path, bbox_inches="tight")
        plt.close()

        return mean

    except:
        plt.close()
        return np.nan


def fit_edges_vs_theta(
    accumulated,
    output_directory,
    theta_slice_width=1.0,
    min_entries=50,
    log_derivative=False,
    log_count_threshold=0.05,
    sectors=SECTORS,
    label="All sectors",
    particle_type="electrons",
):
    """
    For each (region, theta slice), sum the relevant rows of the 2D
    theta-vs-edge histogram (combined across the given sectors) to get a 1D
    edge-count histogram for that slice, then fit its edge. The cut for
    each region is a constant fit to those edge means vs. theta.
    """
    gaussian_means_per_region = []

    for region_num in REGIONS:
        theta_min, theta_max = FIT_THETA_RANGES[region_num]
        theta_slice_edges = np.arange(theta_min, theta_max + 1e-9, theta_slice_width)
        edge_bins = REGION_EDGE_BINS[region_num]
        edge_centers = 0.5 * (edge_bins[:-1] + edge_bins[1:])

        # combine the given sectors into one 2D histogram for this region.
        # With --per_sector, sectors is a single sector (e.g. [3]), so this is
        # just that sector's histogram; otherwise it adds all six together.
        counts_2d = sum(accumulated[sector][region_num] for sector in sectors)

        out_dir = os.path.join(output_directory, f"region{region_num}")
        os.makedirs(out_dir, exist_ok=True)

        gaussian_mean_theta = []

        for lo, hi in zip(theta_slice_edges[:-1], theta_slice_edges[1:]):

            idx_lo = np.searchsorted(THETA_BINS, lo)
            idx_hi = np.searchsorted(THETA_BINS, hi)
            if idx_hi <= idx_lo:
                continue
            counts = counts_2d[idx_lo:idx_hi, :].sum(axis=0)
            entries = int(counts.sum())
            if entries < min_entries:
                continue

            title = (
                f"DC Region {region_num}, {label}, {PARTICLE_LABELS[particle_type][region_num]}\n" f"theta [{lo:g}, {hi:g}) deg"
            )
            if region_num == 1:
                title = (
                    f"DC Region {region_num}, {label}, {PARTICLE_LABELS[particle_type][region_num]}\n"
                    f"theta [{lo:g}, {hi:g}) deg"
                )
            elif region_num == 2:
                title = (
                    f"DC Region {region_num}, {label}, {PARTICLE_LABELS[particle_type][region_num]}\n"
                    f"theta [{lo:g}, {hi:g}) deg"
                )
            elif region_num == 3:
                title = (
                    f"DC Region {region_num}, {label}, {PARTICLE_LABELS[particle_type][region_num]}\n"
                    f"theta [{lo:g}, {hi:g}) deg"
                )
            save_path = os.path.join(out_dir, f"theta_{lo:g}_{hi:g}.png")
            gaussian_mean = _fit_edge(
                counts,
                edge_centers,
                title,
                save_path,
                log_derivative,
                log_count_threshold,
            )
            if not np.isnan(gaussian_mean):
                gaussian_mean_theta.append([gaussian_mean, (lo + hi) / 2])
        gaussian_means_per_region.append(np.array(gaussian_mean_theta))

    # One cut value per region: constant fit to the edge means vs. theta
    constant_fit_values = []
    fig, axs = plt.subplots(1, 3, figsize=(16, 8))
    axs = axs.flatten()

    for region_num, ax in zip(REGIONS, axs):
        # columns: 0 = Gaussian mean, 1 = theta
        slice_fits = gaussian_means_per_region[region_num - 1]
        theta_vals = slice_fits[:, 1]

        popt, _ = curve_fit(constant_fit, theta_vals, slice_fits[:, 0], p0=(2))
        constant_fit_values.append(popt[0])
        ax.scatter(theta_vals, slice_fits[:, 0], color="tab:blue", label="Mean")
        ax.plot(
            theta_vals,
            np.full(len(theta_vals), popt[0]),
            color="tab:blue",
            label=f"Cut {popt[0]:.2f} cm",
        )

        ax.set_xlabel("$\\theta$ (deg.)")
        ax.set_ylabel("Fit edge value")
        ax.set_title(f"Region {region_num}: {PARTICLE_LABELS[particle_type][region_num]}")
        ax.set_xlim(5, 35)
        ax.legend(loc="upper left", fontsize=12)

    plt.suptitle(label)
    plt.tight_layout()
    plt.savefig(os.path.join(output_directory, "DC_fitted_edges.png"))
    plt.close()

    return gaussian_means_per_region, constant_fit_values


# DC x-y plot binning, same as plot_dc_regions in selection_functions.py
DC_XY_BINS = (300, 300)
DC_XY_RANGES = {
    1: ((-150, 150), (-150, 150)),
    2: ((-225, 225), (-225, 225)),
    3: ((-300, 300), (-300, 300)),
}


def apply_edge_cuts(input_file, edge_cuts):
    """
    Worker function: applies the fitted DC edge cuts (edge > cut) to the electrons
    (pid 11, events with a trigger electron) in one file.
    edge_cuts[sector][region] is the cut value in cm.
    Returns DC x-y histograms before/after the cuts and electron counts for the
    loss percentages, each without and with the PCAL cuts.
    """
    with uproot.open(input_file + ":reconstructed") as f:
        particles = f.arrays(
            filter_name=["pid", "sector", "PCAL_V", "PCAL_W", "has_trigger_electron"]
            + [f"DC_region{i}_{c}" for i in REGIONS for c in ("x", "y", "edge")]
        )
    particles = particles[particles["has_trigger_electron"]]
    particles = particles[[f for f in particles.fields if f != "has_trigger_electron"]]
    # one entry per electron
    electrons = particles[particles["pid"] == 11]
    e = {field: ak.to_numpy(ak.flatten(electrons[field])) for field in electrons.fields}

    pass_region = {}
    for region_num in REGIONS:
        cut_by_sector = np.full(len(SECTORS) + 1, np.nan)
        for sector in SECTORS:
            cut_by_sector[sector] = edge_cuts[sector][region_num]
        pass_region[region_num] = (
            e[f"DC_region{region_num}_edge"] > cut_by_sector[e["sector"]]
        )
    pass_DC = (pass_region[1]) & (pass_region[2]) & (pass_region[3])
    pass_PCAL = (e["PCAL_V"] > 9) & (e["PCAL_W"] > 9)

    counts = {}
    for name, sample in (
        ("without PCAL cuts", np.ones(len(pass_DC), dtype=bool)),
        ("with PCAL cuts", pass_PCAL),
    ):
        counts[name] = {"electrons": int(sample.sum())}
        for region_num in REGIONS:
            counts[name][region_num] = int(((sample) & (~pass_region[region_num])).sum())
        counts[name]["all regions"] = int(((sample) & (~pass_DC)).sum())

    plots = {}
    for name, sample in (
        ("without PCAL cuts", np.ones(len(pass_DC), dtype=bool)),
        ("with PCAL cuts", pass_PCAL),
    ):
        before, after = {}, {}
        for region_num in REGIONS:
            x = e[f"DC_region{region_num}_x"]
            y = e[f"DC_region{region_num}_y"]
            hit = (sample) & (x > -9999)
            kept = (hit) & (pass_region[region_num])
            before[region_num] = np.histogram2d(
                x[hit], y[hit], bins=DC_XY_BINS, range=DC_XY_RANGES[region_num]
            )[0]
            after[region_num] = np.histogram2d(
                x[kept], y[kept], bins=DC_XY_BINS, range=DC_XY_RANGES[region_num]
            )[0]
        plots[name] = {"before": before, "after": after}

    return {"plots": plots, "counts": counts}


def plot_dc_xy(histograms, title, save_path):
    """
    DC x-y hit positions, one panel per region, like plot_dc_regions in
    selection_functions.py.
    """
    fig, axs = plt.subplots(1, 3, figsize=(28, 10))
    for region_num, ax in zip(REGIONS, axs):
        (x_range, y_range) = DC_XY_RANGES[region_num]
        x_edges = np.linspace(*x_range, DC_XY_BINS[0] + 1)
        y_edges = np.linspace(*y_range, DC_XY_BINS[1] + 1)
        mesh = ax.pcolormesh(
            x_edges, y_edges, histograms[region_num].T, norm=colors.LogNorm()
        )
        ax.set_xlabel("x (cm)")
        ax.set_ylabel("y (cm)")
        ax.set_title(f"DC Region {region_num}")
        ax.set_xlim(x_range)
        ax.set_ylim(y_range)
        fig.colorbar(mesh, ax=ax)
    plt.suptitle(title, y=1.0)
    plt.tight_layout()
    plt.savefig(save_path, bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    flags = parse_arguments()
    input_files = sorted(glob.glob(os.path.join(flags.input_directory, "*.root")))

    accumulated = make_empty_accumulator()

    njobs = max(1, min(flags.njobs, len(input_files)))
    with ProcessPoolExecutor(max_workers=njobs) as executor:
        futures = {executor.submit(compute_histograms, f, flags.particles, flags.pcal_cuts): f for f in input_files}
        for future in as_completed(futures):
            input_file = futures[future]
            try:
                file_histograms = future.result()
            except Exception as exc:
                print(f"Failed: {input_file} -> {exc}")
                continue
            for sector in SECTORS:
                for region_num in REGIONS:
                    accumulated[sector][region_num] += file_histograms[sector][
                        region_num
                    ]
            print(f"Done: {input_file}")

    os.makedirs(flags.output_directory, exist_ok=True)

    title = flags.title
    # Added to the plot titles when the PCAL cuts are applied
    cut_label = ""
    if flags.pcal_cuts:
        cut_label = ", PCAL V, W > 9 cm"
    plot_histograms(
        accumulated,
        flags.output_directory,
        title=flags.title + cut_label,
        particle_type=flags.particles,
    )

    print("DOING THETA SLICES")
    if flags.per_sector:
        gaussian_means_per_region, constant_values = {}, {}
        for sector in SECTORS:
            sector_directory = os.path.join(flags.output_directory, f"sector{sector}")
            gaussian_means_per_region[sector], constant_values[sector] = (
                fit_edges_vs_theta(
                    accumulated,
                    sector_directory,
                    theta_slice_width=flags.theta_slice_width,
                    min_entries=flags.min_entries,
                    log_derivative=flags.log_derivative,
                    log_count_threshold=flags.log_count_threshold,
                    sectors=[sector],
                    label=f"Sector {sector}{cut_label}",
                    particle_type=flags.particles,
                )
            )
    else:
        gaussian_means_per_region, constant_values = fit_edges_vs_theta(
            accumulated,
            flags.output_directory,
            theta_slice_width=flags.theta_slice_width,
            min_entries=flags.min_entries,
            log_derivative=flags.log_derivative,
            log_count_threshold=flags.log_count_threshold,
            label=f"All sectors{cut_label}",
            particle_type=flags.particles,
        )

    plot_histograms(
        accumulated,
        flags.output_directory,
        fitted_gaussian_values=gaussian_means_per_region,
        fit_values=constant_values,
        title=flags.title + cut_label,
        per_sector=flags.per_sector,
        particle_type=flags.particles,
    )

    ########################################################################
    ######### Apply the fitted cuts to electrons and plot the DC ###########
    ########################################################################
    edge_cuts = {}
    for sector in SECTORS:
        sector_cuts = constant_values[sector] if flags.per_sector else constant_values
        edge_cuts[sector] = {
            region_num: sector_cuts[region_num - 1] for region_num in REGIONS
        }

    # Printed results are also saved to a text file in the output directory
    report_lines = []

    def report(line):
        print(line)
        report_lines.append(line)

    cut_groups = (
        [(f"Sector {sector}", sector) for sector in SECTORS]
        if flags.per_sector
        else [("All sectors", SECTORS[0])]
    )
    report("DC edge cut values from Gaussian mean, keep edge > cut, in cm:")
    for group_label, sector in cut_groups:
        sector_cuts = constant_values[sector] if flags.per_sector else constant_values
        report(
            f"  {group_label}: "
            + ", ".join(
                f"Region {region_num}: {sector_cuts[region_num - 1]:.2f}"
                for region_num in REGIONS
            )
        )

    sample_names = ("without PCAL cuts", "with PCAL cuts")
    before = {name: {region_num: 0 for region_num in REGIONS} for name in sample_names}
    after = {name: {region_num: 0 for region_num in REGIONS} for name in sample_names}
    counts = None
    with ProcessPoolExecutor(max_workers=njobs) as executor:
        futures = {
            executor.submit(apply_edge_cuts, f, edge_cuts): f for f in input_files
        }
        for future in as_completed(futures):
            input_file = futures[future]
            try:
                result = future.result()
            except Exception as exc:
                print(f"Failed applying cuts: {input_file} -> {exc}")
                continue
            for name in sample_names:
                plots = result["plots"][name]
                for region_num in REGIONS:
                    before[name][region_num] = (
                        before[name][region_num] + plots["before"][region_num]
                    )
                    after[name][region_num] = (
                        after[name][region_num] + plots["after"][region_num]
                    )
            if counts is None:
                counts = result["counts"]
            else:
                for name in counts:
                    for key in counts[name]:
                        counts[name][key] += result["counts"][name][key]

    # Same DC figures without and with the PCAL cuts on the electrons
    for name, file_suffix, sample_label in (
        ("without PCAL cuts", "", ""),
        ("with PCAL cuts", "_PCALcuts", " with PCAL V, W > 9 cm"),
    ):
        dc_title = (
            flags.title
            + f"\n $e^-${sample_label}, DC edge cuts from {flags.particles}"
        )
        plot_dc_xy(
            before[name],
            dc_title + ", before cuts",
            os.path.join(
                flags.output_directory, f"DC_before_fiducialcuts{file_suffix}.png"
            ),
        )
        plot_dc_xy(
            after[name],
            dc_title + ", after cuts",
            os.path.join(
                flags.output_directory, f"DC_after_fiducialcuts{file_suffix}.png"
            ),
        )

    # All percentages are relative to the electrons before any PCAL or DC cuts
    total = counts["without PCAL cuts"]["electrons"]
    no_pcal = counts["without PCAL cuts"]
    def percent_and_count(n):
        return f"{100 * n / total:.2f}% ({n} electrons)"

    report(f"Electrons lost to the DC edge cuts, without PCAL cuts ({total} electrons):")
    report(f"  Before DC cuts: {total} electrons")
    for region_num in REGIONS:
        report(f"  Region {region_num}: {percent_and_count(no_pcal[region_num])}")
    report(f"  Total: {percent_and_count(no_pcal['all regions'])}")
    report(f"  After DC cuts: {percent_and_count(total - no_pcal['all regions'])}")

    with_pcal = counts["with PCAL cuts"]
    report(f"With PCAL cuts, as a fraction of all {total} electrons:")
    report(f"  Left after PCAL cuts: {percent_and_count(with_pcal['electrons'])}")
    for region_num in REGIONS:
        report(
            f"  Removed by DC region {region_num} cut: "
            f"{percent_and_count(with_pcal[region_num])}"
        )
    report(f"  Removed by DC cuts (any region): {percent_and_count(with_pcal['all regions'])}")
    report(
        f"  Left after PCAL and DC cuts: "
        f"{percent_and_count(with_pcal['electrons'] - with_pcal['all regions'])}"
    )

    results_path = os.path.join(flags.output_directory, "fiducial_cut_results.txt")
    with open(results_path, "w") as results_file:
        results_file.write("\n".join(report_lines) + "\n")
    print(f"Saved results to {results_path}")
