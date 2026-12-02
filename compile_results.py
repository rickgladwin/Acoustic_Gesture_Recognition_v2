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

# batch ids
## 50 epochs (n=30)
# batch_20260911_095721.json (combo)
# batch_20260910_194457.json (sigmoid)

def get_batch_results(batch_results_filepath: Path) -> dict[str, object]:
    with open(batch_results_filepath, "r") as f:
        batch_results  = json.load(f)
    return batch_results

def get_test_accuracies(batch_results: dict[str, object], bias_type: AttentionBiasType, bias_strength: float) -> list[float]:
    # test_accuracies: dict[str, object] = {}
    trial_data: list[dict[str, object]] = batch_results[bias_type.value]
    test_accuracies: list[float] = [float(x["test_accuracy"]) for x in trial_data if x["attn_bias_strength"] == bias_strength]

    print(f'returning test_accuracies: {test_accuracies}')

    return test_accuracies

chart_colors: dict[str, str] = {
    "bright_lime": "#63ff79",
    "deep_blue": "#0000f7",
    "mid_pink": "#d7117c",
    "dim_orange": "#dc870d",
    "midnight_green": "#001607",
}

def plot_50_epochs_histogram() -> None:

    batch_results_filepath_sigmoid_50: Path = Path("results/batches/batch_20260910_194457.json")
    batch_results_sigmoid_50: dict[str, object] = get_batch_results(batch_results_filepath_sigmoid_50)
    batch_results_filepath_combo_50: Path = Path("results/batches/batch_20260911_095721.json")
    batch_results_combo_50: dict[str, object] = get_batch_results(batch_results_filepath_combo_50)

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
    colors = [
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

    for test_config in test_configurations:
        batch_json: dict[str, object] = get_batch_results(test_config["batch_filepath"])
        test_accuracies: list[float] = get_test_accuracies(batch_json, test_config["bias_type"], float(test_config["bias_strength"]))
        print(f'{test_config["bias_type"]} strength {test_config["bias_strength"]} accuracies count: {len(test_accuracies)}')
        datasets.append(test_accuracies)


    # TODO: create labels
    # TODO: label x axis every 0.025 (on the interval)
    # TODO: add x axis tickmarks
    # TODO: match fetched data to that used in Numbers analysis (number of trials being fetched is greater than 30?)


    # hist_bins: list[float] = [x*0.025 for x in range(0, 41)]
    hist_bins = np.linspace(0, 1, 41)
    print(f'hist bins: {hist_bins}')
    print(f'hist bins length: {len(hist_bins)}')

    x_axis_labels: list[str] = []
    for i in range(0, 41):
        x_axis_labels.append(f'{i*0.025:.4f}')

    # calculate frequency max
    all_frequencies = [
        np.histogram(dataset, bins=hist_bins)[0]
        for dataset in datasets
    ]

    frequency_max = max(
        int(max(frequencies))
        for frequencies in all_frequencies
    )

    # print(f'frequency_max: {frequency_max}')
    y_axis_ticks: list[int] = list(range(0, (frequency_max + 1)))

    fig, ax0 = plt.subplots(nrows=1, ncols=1, figsize=(16, 6), dpi=150)
    ax0.hist(
        datasets,
        bins=hist_bins,
        density=False,
        histtype="bar",
        color=colors,
        rwidth=0.9,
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
    # random chance bin (1/12 ≈ 0.0833)
    ax0.axvspan(
        0.0750,
        0.1000,
        ymin=0,
        ymax=1,
        color="gray",
        alpha=0.25
    )
    ax0.set_title("Test accuracy histogram for ViT trained for 50 epochs\nwith and without attention bias (n=30)")

    fig.tight_layout()
    plt.show()

if __name__ == "__main__":
    plot_50_epochs_histogram()
