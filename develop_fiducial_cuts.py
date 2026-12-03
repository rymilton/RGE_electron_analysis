import awkward as ak
import uproot
import glob
import argparse
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
from scipy.signal import savgol_filter
import matplotlib.pyplot as plt
import matplotlib.colors as colors
import mplhep as hep
from scipy.optimize import curve_fit

hep.style.use("CMS")
from scipy.special import erf

# Bin edges defined once at module level so worker processes and the
# main process agree on binning when combining histograms.
THETA_BINS = np.linspace(0, 45, 101)
REGION_EDGE_BINS = {
    1: np.linspace(0, 50, 251),
    2: np.linspace(0, 80, 351),
    3: np.linspace(0, 125, 351),
}
SECTORS = range(1, 7)
REGIONS = range(1, 4)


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
        default="RG-E LD2+C: 20030 Pass 1",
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
        help="Width (in degrees) of each theta slice for the edge-count diagnostic plots",
        type=float,
    )
    parser.add_argument(
        "--min_entries",
        default=50,
        help="Skip diagnostic plots for theta slices with fewer than this many entries",
        type=int,
    )
    flags = parser.parse_args()
    return flags


def compute_histograms(input_file):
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
            ]
        )

    # remove electrons
    electrons = particles[particles["pid"] == 11]
    get_DC_theta = lambda DC_x, DC_y, DC_z: np.degrees(
        np.arccos(DC_z / np.sqrt(DC_x**2 + DC_y**2 + DC_z**2))
    )
    for i in range(1, 4):
        electrons[f"DC_region{i}_theta"] = get_DC_theta(
            electrons[f"DC_region{i}_x"],
            electrons[f"DC_region{i}_y"],
            electrons[f"DC_region{i}_z"],
        )

    file_histograms = {}
    for sector in SECTORS:
        sector_mask = electrons["sector"] == sector
        sector_electrons = electrons[sector_mask]
        file_histograms[sector] = {}
        for region_num in REGIONS:
            hit_DC_mask = sector_electrons[f"DC_region{region_num}_edge"] > -9999
            hit_DC_electrons = sector_electrons[hit_DC_mask]

            theta_vals = np.asarray(
                ak.flatten(hit_DC_electrons[f"DC_region{region_num}_theta"])
            )
            edge_vals = np.asarray(
                ak.flatten(hit_DC_electrons[f"DC_region{region_num}_edge"])
            )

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


def plot_histograms(
    accumulated,
    output_directory,
    fitted_gaussian_values=None,
    fit_values=None,
    title=None,
):
    """theta vs. edge 2D histograms, one figure per sector with 3 region panels."""
    for sector in SECTORS:
        fig, axs = plt.subplots(1, 3, figsize=(24, 8))
        axs = axs.flatten()
        for region_num in REGIONS:
            counts = accumulated[sector][region_num]
            edge_bins = REGION_EDGE_BINS[region_num]
            mesh = axs[region_num - 1].pcolormesh(
                THETA_BINS,
                edge_bins,
                counts.T,
                norm=colors.LogNorm(),
            )
            fig.colorbar(mesh, ax=axs[region_num - 1])
            axs[region_num - 1].set_xlabel("$\\theta$ (deg.)")
            axs[region_num - 1].set_ylabel("Edge (cm)")
            axs[region_num - 1].set_title(f"DC Region {region_num}")
            if fitted_gaussian_values is not None:
                edge_centers = (THETA_BINS[1:] + THETA_BINS[:-1]) / 2
                axs[region_num - 1].scatter(
                    fitted_gaussian_values[region_num - 1][:, 1],
                    fitted_gaussian_values[region_num - 1][:, 0],
                    label="Edge means",
                )
                axs[region_num - 1].hlines(
                    y=fit_values[region_num - 1],
                    xmin=0,
                    xmax=45,
                    label=f"Cut value {round(fit_values[region_num-1][0],1)} cm",
                )
                axs[region_num - 1].legend(loc="upper left", fontsize=14)

        if title is not None:
            plt.suptitle(title + f"\n Sector {sector}", y=0.96)
        plt.tight_layout()
        plot_title = f"DC_edge_theta_sector{sector}.png"
        if fitted_gaussian_values is not None:
            plot_title = f"DC_edge_theta_sector{sector}_withfits.png"
        plt.savefig(
            os.path.join(output_directory, plot_title),
            bbox_inches="tight",
        )
        plt.close()


def plot_histograms_combined(
    accumulated,
    output_directory,
    fitted_gaussian_values=None,
    fit_values=None,
    title=None,
):
    """theta vs. edge 2D histogram summed over all sectors, single figure with 3 region panels."""
    fig, axs = plt.subplots(1, 3, figsize=(24, 8))
    axs = axs.flatten()
    for region_num in REGIONS:
        counts = sum(accumulated[sector][region_num] for sector in SECTORS)
        edge_bins = REGION_EDGE_BINS[region_num]
        mesh = axs[region_num - 1].pcolormesh(
            THETA_BINS,
            edge_bins,
            counts.T,
            norm=colors.LogNorm(),
        )
        fig.colorbar(mesh, ax=axs[region_num - 1])
        axs[region_num - 1].set_xlabel("$\\theta$ (deg.)")
        axs[region_num - 1].set_ylabel("Edge (cm)")
        axs[region_num - 1].set_title(f"DC Region {region_num}")
        if fitted_gaussian_values is not None:
            axs[region_num - 1].scatter(
                fitted_gaussian_values[region_num - 1][:, 1],
                fitted_gaussian_values[region_num - 1][:, 0],
                label="Edge means",
            )
            axs[region_num - 1].hlines(
                y=fit_values[region_num - 1],
                xmin=0,
                xmax=45,
                label=f"Cut value {round(fit_values[region_num - 1][0], 1)} cm",
            )
            axs[region_num - 1].legend(loc="upper left", fontsize=14)

    if title is not None:
        plt.suptitle(title, y=0.96)
    plt.tight_layout()
    plot_title = "DC_edge_theta_allsectors.png"
    if fitted_gaussian_values is not None:
        plot_title = "DC_edge_theta_allsectors_withfits.png"
    plt.savefig(os.path.join(output_directory, plot_title), bbox_inches="tight")
    plt.close()


def _make_edge_diagnostic_figure(counts, edge_centers, title, save_path):
    """Shared 3-panel plotting logic: raw+smoothed counts, log(counts), derivative."""
    window_length = min(11, len(counts) - 1)
    if window_length % 2 == 0:
        window_length -= 1
    window_length = max(window_length, 3)
    smoothed = savgol_filter(counts, window_length=window_length, polyorder=3)

    with np.errstate(divide="ignore"):
        log_counts = np.where(counts > 0, np.log(counts), np.nan)

    deriv = np.gradient(counts, edge_centers)

    mask = edge_centers < 20
    edge_centers = edge_centers[mask]
    counts = counts[mask]
    smoothed = smoothed[mask]
    log_counts = log_counts[mask]
    deriv = deriv[mask]

    fig, axs = plt.subplots(2, 1, figsize=(8, 12), sharex=True)

    axs[0].step(edge_centers, counts, where="mid", color="tab:blue")
    # axs[0].plot(edge_centers, smoothed, color="tab:orange")
    axs[0].set_ylabel("edge counts")
    axs[0].set_title(title)
    axs[0].set_yscale("log")

    axs[1].plot(edge_centers, deriv, color="tab:blue")
    axs[1].set_ylabel("d N / d edge")
    axs[1].set_xlabel("edge (cm)")

    # Only search for peak where x < 10
    peak_mask = edge_centers < 8

    max_deriv_index = np.argmax(deriv[peak_mask])

    peak_derivative = edge_centers[peak_mask][max_deriv_index]
    peak_value = deriv[peak_mask][max_deriv_index]

    # Fit only within +-2 of the peak
    fit_mask = (edge_centers > peak_derivative - 1) & (
        edge_centers < peak_derivative + 1
    )

    lower_y_lim = np.min(deriv[~np.isnan(deriv)]) * 1.05
    upper_y_lim = peak_value * 1.05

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
        )

        axs[1].plot(edge_centers, gaus(edge_centers, *popt), color="red")

        plt.tight_layout()
        plt.savefig(save_path, bbox_inches="tight")
        plt.close()

        return popt[1]

    except:
        plt.close()
        return np.nan


def plot_edge_count_diagnostics_theta_sliced(
    accumulated, output_directory, theta_slice_width=1.0, min_entries=50
):
    """
    For each (region, theta slice), sum the relevant rows of the 2D
    theta-vs-edge histogram (combined across all sectors) to get a 1D
    edge-count histogram for that slice, then plot the same 3-panel
    diagnostic (raw+smoothed counts, log(counts), derivative) as the
    theta-integrated version, but per slice.
    """
    theta_slice_edges = np.arange(0, THETA_BINS[-1] + 1e-9, theta_slice_width)

    gaussian_means_per_region = []

    for region_num in REGIONS:
        edge_bins = REGION_EDGE_BINS[region_num]
        edge_centers = 0.5 * (edge_bins[:-1] + edge_bins[1:])

        # combine all sectors into one 2D histogram for this region
        counts_2d = sum(accumulated[sector][region_num] for sector in SECTORS)

        out_dir = os.path.join(output_directory, f"region{region_num}")
        os.makedirs(out_dir, exist_ok=True)

        gaussian_mean_theta = []

        for lo, hi in zip(theta_slice_edges[:-1], theta_slice_edges[1:]):

            idx_lo = np.searchsorted(THETA_BINS, lo)
            idx_hi = np.searchsorted(THETA_BINS, hi)
            if idx_hi <= idx_lo:
                continue
            if region_num == 1 and lo < 7:
                continue
            if region_num == 2 and lo < 9:
                continue
            if region_num == 3 and (lo < 7 or hi > 25):
                continue
            counts = counts_2d[idx_lo:idx_hi, :].sum(axis=0)
            entries = int(counts.sum())
            if entries < min_entries:
                continue

            title = (
                f"DC Region {region_num}, all sectors\n" f"theta [{lo:g}, {hi:g}) deg"
            )
            if region_num == 1:
                title = (
                    f"DC Region {region_num}, all sectors\n"
                    f"theta [{lo:g}, {hi:g}) deg, Positive particles"
                )
            elif region_num == 2:
                title = (
                    f"DC Region {region_num}, all sectors\n"
                    f"theta [{lo:g}, {hi:g}) deg, All non-electrons"
                )
            elif region_num == 3:
                title = (
                    f"DC Region {region_num}, all sectors\n"
                    f"theta [{lo:g}, {hi:g}) deg, Negative non-electrons"
                )
            save_path = os.path.join(out_dir, f"theta_{lo:g}_{hi:g}.png")
            gaussian_mean = _make_edge_diagnostic_figure(
                counts, edge_centers, title, save_path
            )
            if (
                gaussian_mean is not None
                and gaussian_mean < 20
                and (lo + hi) / 2 < 35
                and (lo + hi) / 2 > 5
            ):
                gaussian_mean_theta.append([gaussian_mean, (lo + hi) / 2])
        gaussian_means_per_region.append(np.array(gaussian_mean_theta))

    constant_fit_values = []
    fig, axs = plt.subplots(1, 3, figsize=(16, 8))
    axs = axs.flatten()

    axs[0].scatter(
        gaussian_means_per_region[0][:, 1], gaussian_means_per_region[0][:, 0]
    )
    axs[0].set_xlabel("$\\theta$ (deg.)")
    axs[0].set_ylabel("Fit edge value")
    axs[0].set_title("Region 1")
    axs[0].set_xlim(5, 35)

    popt, _ = curve_fit(
        constant_fit,
        gaussian_means_per_region[0][:, 1],
        gaussian_means_per_region[0][:, 0],
        p0=(2),
    )
    print(np.mean(gaussian_means_per_region[0][:, 0]))
    print(np.mean(gaussian_means_per_region[1][:, 0]))
    print(np.mean(gaussian_means_per_region[2][:, 0]))

    axs[0].plot(
        gaussian_means_per_region[0][:, 1],
        np.ones(len(gaussian_means_per_region[0][:, 1]))
        * constant_fit(gaussian_means_per_region[0][:, 1], *popt),
        color="red",
    )
    constant_fit_values.append([*popt])

    axs[1].scatter(
        gaussian_means_per_region[1][:, 1], gaussian_means_per_region[1][:, 0]
    )
    axs[1].set_xlabel("$\\theta$ (deg.)")
    axs[1].set_ylabel("Fit edge value")
    axs[1].set_title("Region 2")
    axs[1].set_xlim(5, 35)

    popt, _ = curve_fit(
        constant_fit,
        gaussian_means_per_region[1][:, 1],
        gaussian_means_per_region[1][:, 0],
        p0=(2),
    )

    axs[1].plot(
        gaussian_means_per_region[1][:, 1],
        np.ones(len(gaussian_means_per_region[1][:, 1]))
        * constant_fit(gaussian_means_per_region[1][:, 1], *popt),
        color="red",
    )
    constant_fit_values.append([*popt])

    axs[2].scatter(
        gaussian_means_per_region[2][:, 1], gaussian_means_per_region[2][:, 0]
    )
    axs[2].set_xlabel("$\\theta$ (deg.)")
    axs[2].set_ylabel("Fit edge value")
    axs[2].set_title("Region 3")
    axs[2].set_xlim(5, 35)

    popt, _ = curve_fit(
        constant_fit,
        gaussian_means_per_region[2][:, 1],
        gaussian_means_per_region[2][:, 0],
        p0=(2),
    )

    axs[2].plot(
        gaussian_means_per_region[2][:, 1],
        np.ones(len(gaussian_means_per_region[2][:, 1]))
        * constant_fit(gaussian_means_per_region[2][:, 1], *popt),
        color="red",
    )
    constant_fit_values.append([*popt])

    plt.suptitle("All sectors")
    plt.tight_layout()
    plt.savefig("./DC_fitted_edges.png")

    return gaussian_means_per_region, constant_fit_values


def plot_edge_count_diagnostics(accumulated, output_directory):
    """Theta-integrated version: one figure per (region, sector)."""
    for region_num in REGIONS:
        edge_bins = REGION_EDGE_BINS[region_num]
        edge_centers = 0.5 * (edge_bins[:-1] + edge_bins[1:])

        for sector in SECTORS:
            counts = accumulated[sector][region_num].sum(axis=0)
            entries = int(counts.sum())
            if region_num == 1:
                title = f"DC Region {region_num}, Sector {sector}\n Positive particles"
            elif region_num == 2:
                title = f"DC Region {region_num}, Sector {sector}\n All non-electrons"
            elif region_num == 3:
                title = (
                    f"DC Region {region_num}, Sector {sector}\n Negative non-electrons"
                )
            save_path = os.path.join(
                output_directory,
                f"DC_edge_diagnostics_region{region_num}_sector{sector}.png",
            )
            _make_edge_diagnostic_figure(counts, edge_centers, title, save_path)


if __name__ == "__main__":
    flags = parse_arguments()
    input_files = sorted(glob.glob(os.path.join(flags.input_directory, "*.root")))

    accumulated = make_empty_accumulator()

    njobs = max(1, min(flags.njobs, len(input_files)))
    with ProcessPoolExecutor(max_workers=njobs) as executor:
        futures = {executor.submit(compute_histograms, f): f for f in input_files}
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
    plot_histograms(accumulated, flags.output_directory, title=flags.title)
    plot_histograms_combined(
        accumulated, flags.output_directory, title=flags.title + "\n All sectors"
    )

    plot_edge_count_diagnostics(accumulated, flags.output_directory)
    print("DOING THETA SLICES")
    gaussian_means_per_region, constant_values = (
        plot_edge_count_diagnostics_theta_sliced(
            accumulated,
            flags.output_directory,
            theta_slice_width=flags.theta_slice_width,
            min_entries=flags.min_entries,
        )
    )

    plot_histograms(
        accumulated,
        flags.output_directory,
        fitted_gaussian_values=gaussian_means_per_region,
        fit_values=constant_values,
        title=flags.title,
    )
    plot_histograms_combined(
        accumulated,
        flags.output_directory,
        fitted_gaussian_values=gaussian_means_per_region,
        fit_values=constant_values,
        title=flags.title + "\n All sectors",
    )
