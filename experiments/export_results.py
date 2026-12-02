
import argparse
import runpy
import sys

from pathlib import Path
from contextlib import redirect_stdout

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt


class Tee:

    def __init__(self, terminal, file):
        self.terminal = terminal
        self.file = file

    def write(self, text):
        self.terminal.write(text)
        self.file.write(text)

    def flush(self):
        self.terminal.flush()
        self.file.flush()


def export_experiment(
    name, module, arguments, figure_names,
    output_dir, export_svg
):
    directory = output_dir / name
    directory.mkdir(parents=True, exist_ok=True)

    plt.close("all")

    original_argv = sys.argv
    original_show = plt.show

    sys.argv = [module] + arguments
    plt.show = lambda *args, **kwargs: None

    print(f"\n{'=' * 60}")
    print(f"Experiment: {name}")
    print(f"{'=' * 60}")

    try:

        # Execute experiment and record numerical results
        with open(
            directory / "results.txt",
            "w",
            encoding="utf-8"
        ) as file:

            with redirect_stdout(Tee(sys.stdout, file)):

                print(
                    "Command:",
                    "python -m",
                    module,
                    *arguments
                )

                print()

                runpy.run_module(
                    module,
                    run_name="__main__"
                )

        # Export generated figures
        for i, number in enumerate(plt.get_fignums()):

            fig = plt.figure(number)

            filename = (
                figure_names[i]
                if i < len(figure_names)
                else f"figure_{i + 1:02d}"
            )

            fig.savefig(
                directory / f"{filename}.png",
                dpi=300,
                bbox_inches="tight",
                facecolor="white"
            )

            if export_svg:

                fig.savefig(
                    directory / f"{filename}.svg",
                    bbox_inches="tight",
                    facecolor="white"
                )

            print(f"Saved: {filename}")

    finally:

        sys.argv = original_argv
        plt.show = original_show

        plt.close("all")


def main():
    parser = argparse.ArgumentParser()

    experiments = {
        "baseline": (
            "main",
            [],
            [
                "trajectories",
                "position_error",
                "posterior_uncertainty",
                "uncertainty_evolution"
            ]
        ),

        "sensor_dropout": (
            "main",
            ["--dropout"],
            [
                "trajectories",
                "position_error",
                "posterior_uncertainty",
                "uncertainty_evolution"
            ]
        ),

        "noise_sensitivity": (
            "experiments.noise_sensitivity",
            ["--trials"],
            ["noise_sensitivity"]
        ),

        "initial_uncertainty": (
            "experiments.initial_uncertainty",
            ["--trials"],
            ["initial_uncertainty"]
        ),

        "particle_count": (
            "experiments.particle_count",
            ["--trials"],
            ["accuracy_and_runtime"]
        ),

        "multimodal_localization": (
            "experiments.multimodal_localization",
            ["--trials"],
            [
                "posterior_distributions",
                "localization_error",
                "true_mode_probability"
            ]
        ),

        "sensor_selection": (
            "experiments.sensor_selection",
            ["--trials"],
            ["accuracy_and_runtime"]
        ),

        "real_localization": (
            "experiments.real_localization",
            [],
            [
                "trajectories",
                "localization_errors",
                "rmse_comparison"
            ]
        )
    }

    parser.add_argument(
        "--experiment",
        choices=["all"] + list(experiments),
        default="all"
    )

    parser.add_argument(
        "--trials",
        type=int,
        default=10
    )

    parser.add_argument(
        "--output",
        default="results"
    )

    parser.add_argument(
        "--svg",
        action="store_true"
    )

    args = parser.parse_args()

    if args.trials < 2:
        parser.error("At least two trials are required")

    output_dir = Path(args.output)

    selected = (
        list(experiments)
        if args.experiment == "all"
        else [args.experiment]
    )

    for name in selected:

        module, arguments, figure_names = experiments[name]

        arguments = arguments.copy()

        if "--trials" in arguments:
            arguments.append(str(args.trials))

        export_experiment(
            name,
            module,
            arguments,
            figure_names,
            output_dir,
            args.svg
        )

    print("\nExport completed successfully.")
    print(f"Results directory: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
