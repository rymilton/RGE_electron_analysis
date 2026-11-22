"""N-1 cut study: for each cut, apply all the other cuts, remake that cut's
plots on the surviving events, and print the fraction of events the cut
removes on its own vs. after the other cuts. Uses the cut JSONs from a
previous `electron_selection.py --develop_cuts` run (nothing is refit)."""

import argparse
import os
import awkward as ak
import numpy as np
from utils import LoadYaml, open_data
from selection_functions import (
    apply_kinematic_cuts,
    apply_fiducial_cuts,
    apply_partial_sampling_fraction_cut,
    apply_sampling_fraction_cut,
    apply_target_selection,
)
from electron_selection import PASS1_BRANCHES_TO_OPEN


def parse_arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_file", nargs="+", required=True, type=str)
    parser.add_argument("--nmax", default=None, type=int)
    parser.add_argument("--config", default="config.yaml", type=str)
    parser.add_argument("--config_directory", default="./configs/", type=str)
    parser.add_argument("--cut_directory", default="./cuts/C_D2/", type=str)
    parser.add_argument("--plots_directory", default="./plots/n_minus_1/", type=str)
    parser.add_argument("--simulation", action="store_true", default=False)
    parser.add_argument("--solid_target", default="C", type=str)
    parser.add_argument("--target_selection", action="store_true", default=False)
    parser.add_argument("--include_kinematic", action="store_true", default=False)
    parser.add_argument("--num_processes", default=4, type=int)
    return parser.parse_args()


def apply_cut(name, events, flags, parameters, plots_directory=None):
    """Runs one cut on events and returns (events, that cut's own mask).
    Plots are made into plots_directory if it's given."""
    common = dict(
        save_plots=plots_directory is not None,
        plots_directory=plots_directory,
        plot_title=f"RG-E LD2 + {flags.solid_target} : N-1 ({name})",
        log_file=None,
    )
    if name == "status":
        mask = events["reconstructed"]["pass_status"]
    elif name == "kinematic":
        events = apply_kinematic_cuts(
            events, parameters["ELECTRON_KINEMATIC_CUTS"], **common
        )
        mask = events["pass_kinematic"]
    elif name == "fiducial":
        events = apply_fiducial_cuts(
            events, parameters["ELECTRON_FIDUCIAL_CUTS"], **common
        )
        mask = events["pass_fiducial"]
    elif name == "partial_SF":
        events = apply_partial_sampling_fraction_cut(
            events,
            develop_cuts=False,
            cut_params_path=os.path.join(flags.cut_directory, "partial_sampling.json"),
            is_simulation=flags.simulation,
            **common,
        )
        mask = events["pass_partial_SF"]
    elif name == "SF":
        events = apply_sampling_fraction_cut(
            events,
            develop_cuts=False,
            cut_params_path=os.path.join(flags.cut_directory, "sampling_fraction.json"),
            **common,
        )
        mask = events["pass_SF"]
    elif name == "target":
        events = apply_target_selection(
            events,
            solid_target_name=flags.solid_target,
            develop_cuts=False,
            cut_params_path=os.path.join(flags.cut_directory, "target.json"),
            **common,
        )
        mask = events["reconstructed"]["target"] != "None"
    return events, np.asarray(mask, dtype=bool)


def reset_tags(events):
    # pass_reco is ANDed into by every cut (and gates the target selection);
    # pass_fiducial picks the plotting population for the (partial) SF cuts.
    # Setting both to True means each cut sees exactly the events it's given.
    events["pass_reco"] = np.ones(len(events), dtype=bool)
    events["pass_fiducial"] = np.ones(len(events), dtype=bool)
    return events


def main():
    flags = parse_arguments()
    parameters = LoadYaml(flags.config, flags.config_directory)

    events = open_data(
        data_paths=flags.input_file,
        branches_to_open=PASS1_BRANCHES_TO_OPEN,
        data_tree_name="reconstructed_electrons",
        open_gen=False,
        nmax=flags.nmax,
        num_processes=flags.num_processes,
    )
    events = events[
        ak.values_astype(events["reconstructed"]["has_trigger_electron"], np.bool_)
    ]
    num_events = len(events)

    cut_names = ["status", "fiducial", "partial_SF", "SF"]
    if flags.include_kinematic:
        cut_names.insert(1, "kinematic")
    if flags.target_selection:
        cut_names.append("target")

    # Each cut's own mask, independent of the others
    masks = {}
    for name in cut_names:
        events = reset_tags(events)
        events, masks[name] = apply_cut(name, events, flags, parameters)

    summary_lines = []
    for name in cut_names:
        others = np.ones(num_events, dtype=bool)
        for other_name in cut_names:
            if other_name != name:
                others = (others) & (masks[other_name])

        removed_alone = np.sum(~masks[name]) / num_events
        removed_after_others = np.sum((others) & (~masks[name])) / np.sum(others)
        summary_lines.append(
            f"{name:<12} {removed_alone:>14.4f} {removed_after_others:>21.4f} {np.sum(others):>12}"
        )

        if name == "status":
            continue  # status cut has no plots
        plots_directory = os.path.join(flags.plots_directory, name) + "/"
        os.makedirs(plots_directory, exist_ok=True)
        apply_cut(name, reset_tags(events[others]), flags, parameters, plots_directory)

    print(f"\n{num_events} trigger electrons")
    print(f"{'cut':<12} {'removed alone':>14} {'removed after others':>21} {'N others':>12}")
    print("\n".join(summary_lines))


if __name__ == "__main__":
    main()
