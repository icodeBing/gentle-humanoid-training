"""Plot one or more headless SETTLE auxiliary replays on the same time axis."""

import argparse
import json
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("replays", type=Path, nargs="+", help="Directories containing auxiliary.csv")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Choose a new output path, {args.output} exists")
    figure = Figure(figsize=(6 * len(args.replays), 9), layout="constrained")
    grid = figure.subplots(6, len(args.replays), sharex=True, sharey="row", squeeze=False)
    signals = ("fx_N", "fy_N", "fz_N", "vx_m_s", "vy_m_s", "over_safe")
    labels = ("Fx (N)", "Fy (N)", "Fz (N)", "vx (m/s)", "vy (m/s)", "P(over safe)")
    for col, folder in enumerate(args.replays):
        data = np.genfromtxt(folder / "auxiliary.csv", delimiter=",", names=True, ndmin=1)
        summary = json.loads((folder / "summary.json").read_text())["auxiliary"]
        axes = grid[:, col]
        axes[0].set_title(folder.name)
        for index, (ax, signal) in enumerate(zip(axes, signals)):
            ax.plot(data["time_s"], data["true_" + signal], color="#166a74", label="Applied / measured")
            ax.plot(data["time_s"], data["pred_" + signal], color="#c75421", label="Estimated")
            ax.grid(alpha=.2)
            if col == 0:
                ax.set_ylabel(labels[index])
        axes[0].legend(loc="upper right", fontsize=8)
        axes[-1].set_xlabel("Time (s)")
        axes[-1].axhline(.5, color="grey", ls=":", lw=1)
        for event in summary["events"]:
            start, delay = event["first_positive_sample_s"], event["delay_s"]
            if delay is not None:
                axes[-1].axvspan(start, start + delay, color="#e8b145", alpha=.3)
            axes[-1].text(start, .6, "miss" if delay is None else f"{delay*1000:.0f} ms", fontsize=8)
    figure.savefig(args.output, dpi=150)


if __name__ == "__main__":
    main()
