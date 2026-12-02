# retrieves and parses results files, generates results plots
import json
from pathlib import Path

import numpy as np
from matplotlib import pyplot as plt

from run_training_sequence import AttentionBiasType


## test accuracy
### histogram
#### 50 epochs (n=30)
#### 150 epochs (n=30)
#### 250 epochs (n=10)
### summary metrics table
#### 50 epochs (n=30)
#### 150 epochs (n=30)
#### 250 epochs (n=10)

## precision
### summary metrics table
#### 50 epochs (n=30)
#### 150 epochs (n=30)
#### 250 epochs (n=10)

## recall
### summary metrics table
#### 50 epochs (n=30)
#### 150 epochs (n=30)
#### 250 epochs (n=10)

## F1 score
### summary metrics table
#### 50 epochs (n=30)
#### 150 epochs (n=30)
#### 250 epochs (n=10)

# batch result files used in analysis
## 50 epochs (n=30)
# batch_20260911_095721.json (combo)
# batch_20260910_194457.json (sigmoid)

## 150 epochs (n=30)

## 250 epochs (n=10)
# results/batches/batch_20260909_050054.json
# results/batches/batch_20260910_071618.json
# results/batches/batch_20260910_135057.json
# results/batches/batch_20260913_000028.json (no bias)

def get_batch_results(batch_results_filepath: Path) -> dict[str, object]:
    with open(batch_results_filepath, "r") as f:
        batch_results  = json.load(f)
    return batch_results

def get_test_accuracies(batch_results: dict[str, object], bias_type: AttentionBiasType, bias_strength: float) -> list[float]:
    if bias_type.value not in batch_results:
        return []
    trial_data: list[dict[str, object]] = batch_results[bias_type.value]
    test_accuracies: list[float] = [float(x["test_accuracy"]) for x in trial_data if x["attn_bias_strength"] == bias_strength]
    # print(f'returning test_accuracies: {test_accuracies}')
    return test_accuracies

# NOTE: these colours have been chosen to have distinct and evenly spaced luminance
# in an HCL (Hue, Chroma, Luminance) color space. The resulting plot should have
# distinct bar colours whether the figure is printed in colour or greyscale.
chart_colors: dict[str, str] = {
    "bright_lime": "#63ff79",
    "deep_blue": "#0000f7",
    "mid_pink": "#d7117c",
    "dim_orange": "#dc870d",
    "midnight_green": "#001607",
}

hist_colors = [
    chart_colors["bright_lime"],
    chart_colors["deep_blue"],
    chart_colors["mid_pink"],
    chart_colors["dim_orange"],
    chart_colors["midnight_green"],
]

config_labels = [
    "0.00 strength (no bias)",
    "0.25 strength sigmoid bias",
    "0.25 strength combo bias",
    "4.00 strength sigmoid bias",
    "4.00 strength combo bias",
]

# def get_metrics_files_for_epochs_and_

def plot_50_epochs_histogram() -> None:

    batch_results_filepath_sigmoid_50: Path = Path("results/batches/batch_20260910_194457.json")
    batch_results_filepath_combo_50: Path = Path("results/batches/batch_20260911_095721.json")

    test_configurations: list[dict[str, AttentionBiasType | float | Path]] = [
        {
            "bias_type": AttentionBiasType.SIGMOID,
            "bias_strength": 0.0,
            "batch_filepath": batch_results_filepath_sigmoid_50,
        },
        {
            "bias_type": AttentionBiasType.SIGMOID,
            "bias_strength": 0.25,
            "batch_filepath": batch_results_filepath_sigmoid_50
        },
        {
            "bias_type": AttentionBiasType.COMBO,
            "bias_strength": 0.25,
            "batch_filepath": batch_results_filepath_combo_50
        },
        {
            "bias_type": AttentionBiasType.SIGMOID,
            "bias_strength": 4.00,
            "batch_filepath": batch_results_filepath_sigmoid_50
        },
        {
            "bias_type": AttentionBiasType.COMBO,
            "bias_strength": 4.00,
            "batch_filepath": batch_results_filepath_combo_50
        },
    ]

    datasets: list[list[float]] = []

    for test_config in test_configurations:
        batch_json: dict[str, object] = get_batch_results(test_config["batch_filepath"])
        test_accuracies: list[float] = get_test_accuracies(batch_json, test_config["bias_type"], float(test_config["bias_strength"]))
        print(f'{test_config["bias_type"]} strength {test_config["bias_strength"]} accuracies count: {len(test_accuracies)}')
        datasets.append(test_accuracies)

    hist_bins = np.linspace(0, 1, 41)
    # print(f'hisxt bins: {hist_bins}')
    # print(f'hist bins length: {len(hist_bins)}')

    x_axis_labels: list[str] = []
    for i in range(0, 41):
        x_axis_labels.append(f'{i*0.025:.4f}')

    # calculate frequency max
    all_frequencies = [
        # frequency, bins = np.histogram(dataset, bins)
        np.histogram(dataset, bins=hist_bins)[0]
        for dataset in datasets
    ]

    frequency_max = max(
        int(max(frequencies))
        for frequencies in all_frequencies
    )

    y_axis_ticks: list[int] = list(range(0, (frequency_max + 1)))

    fig, ax0 = plt.subplots(nrows=1, ncols=1, figsize=(16, 6), dpi=150)
    ax0.hist(
        datasets,
        bins=hist_bins,
        density=False,
        histtype="bar",
        color=hist_colors,
        rwidth=0.98,
        label=config_labels
    )
    ax0.legend(prop={"size": 10})
    ax0.set_yticks(y_axis_ticks)
    ax0.grid(
        axis="y",
        linestyle="--",
        linewidth=0.8,
        alpha=0.6
    )
    ax0.set_xticks(ticks=hist_bins, labels=x_axis_labels, rotation=-90)
    ax0.set_xlim(left=0, right=1)
    # highlight the random chance bin (1/12 ≈ 0.0833)
    ax0.axvspan(
        0.0750,
        0.1000,
        ymin=0,
        ymax=1,
        color="gray",
        alpha=0.15
    )
    ax0.set_title("Test accuracy histogram for ViT trained for 50 epochs\nwith and without attention bias (n=30)")

    fig.tight_layout()
    plt.show()


def plot_250_epochs_histogram() -> None:
    # TODO: combine data from all 250 epoch batches (n=10 total)
    batch_results_filepaths_sigmoid_250: list[Path] = [
        Path("results/batches/batch_20260913_000028.json"),
        Path("results/batches/batch_20260909_050054.json"),
        Path("results/batches/batch_20260910_071618.json"),
        Path("results/batches/batch_20260910_135057.json"),
    ]
    # batch_results_filepath_sigmoid_250: Path = Path("results/batches/batch_20260913_000028.json")
    # batch_results_filepath_sigmoid_250: Path = Path("results/batches/batch_20260909_050054.json")
    # batch_results_filepath_sigmoid_250: Path = Path("results/batches/batch_20260910_071618.json")
    # batch_results_filepath_sigmoid_250: Path = Path("results/batches/batch_20260910_135057.json")

    batch_results_filepaths_combo_250: list[Path] = [
        Path("results/batches/batch_20260913_000028.json"),
        Path("results/batches/batch_20260909_050054.json"),
        Path("results/batches/batch_20260910_071618.json"),
        Path("results/batches/batch_20260910_135057.json"),
    ]
    # batch_results_filepath_combo_250: Path = Path("results/batches/batch_20260913_000028.json")
    # batch_results_filepath_combo_250: Path = Path("results/batches/batch_20260909_050054.json")
    # batch_results_filepath_combo_250: Path = Path("results/batches/batch_20260910_071618.json")
    # batch_results_filepath_combo_250: Path = Path("results/batches/batch_20260910_135057.json")

    # results/batches/batch_20260913_000028.json (no bias)
    # results/batches/batch_20260909_050054.json
    # results/batches/batch_20260910_071618.json
    # results/batches/batch_20260910_135057.json

    test_configurations: list[dict[str, AttentionBiasType | float | list[Path]]] = [
        {
            "bias_type": AttentionBiasType.SIGMOID,
            "bias_strength": 0.0,
            "batch_filepaths": batch_results_filepaths_sigmoid_250,
        },
        {
            "bias_type": AttentionBiasType.SIGMOID,
            "bias_strength": 0.25,
            "batch_filepaths": batch_results_filepaths_sigmoid_250
        },
        {
            "bias_type": AttentionBiasType.COMBO,
            "bias_strength": 0.25,
            "batch_filepaths": batch_results_filepaths_combo_250
        },
        {
            "bias_type": AttentionBiasType.SIGMOID,
            "bias_strength": 4.00,
            "batch_filepaths": batch_results_filepaths_sigmoid_250
        },
        {
            "bias_type": AttentionBiasType.COMBO,
            "bias_strength": 4.00,
            "batch_filepaths": batch_results_filepaths_combo_250
        },
    ]

    datasets: list[list[float]] = []

    for test_config in test_configurations:
        test_accuracies: list[float] = []
        for filepath in test_config["batch_filepaths"]:
            batch_json: dict[str, object] = get_batch_results(filepath)
            test_accuracies.extend(get_test_accuracies(batch_json, test_config["bias_type"], float(test_config["bias_strength"])))
        print(f'{test_config["bias_type"]} strength {test_config["bias_strength"]} accuracies count: {len(test_accuracies)}')
        datasets.append(test_accuracies)

    hist_bins = np.linspace(0, 1, 41)
    # print(f'hisxt bins: {hist_bins}')
    # print(f'hist bins length: {len(hist_bins)}')

    x_axis_labels: list[str] = []
    for i in range(0, 41):
        x_axis_labels.append(f'{i*0.025:.4f}')

    # calculate frequency max
    all_frequencies = [
        # frequency, bins = np.histogram(dataset, bins)
        np.histogram(dataset, bins=hist_bins)[0]
        for dataset in datasets
    ]

    frequency_max = max(
        int(max(frequencies))
        for frequencies in all_frequencies
    )

    y_axis_ticks: list[int] = list(range(0, (frequency_max + 1)))

    fig, ax0 = plt.subplots(nrows=1, ncols=1, figsize=(16, 6), dpi=150)
    ax0.hist(
        datasets,
        bins=hist_bins,
        density=False,
        histtype="bar",
        color=hist_colors,
        rwidth=0.98,
        label=config_labels
    )
    ax0.legend(prop={"size": 10})
    ax0.set_yticks(y_axis_ticks)
    ax0.grid(
        axis="y",
        linestyle="--",
        linewidth=0.8,
        alpha=0.6
    )
    ax0.set_xticks(ticks=hist_bins, labels=x_axis_labels, rotation=-90)
    ax0.set_xlim(left=0, right=1)
    # highlight the random chance bin (1/12 ≈ 0.0833)
    ax0.axvspan(
        0.0750,
        0.1000,
        ymin=0,
        ymax=1,
        color="gray",
        alpha=0.15
    )
    ax0.set_title("Test accuracy histogram for ViT trained for 250 epochs\nwith and without attention bias (n=10)")

    fig.tight_layout()
    plt.show()

# TODO: add histogram for 150 epochs
# TODO: add summary metrics tables for all epochs counts

if __name__ == "__main__":
    # plot_50_epochs_histogram()
    plot_250_epochs_histogram()
