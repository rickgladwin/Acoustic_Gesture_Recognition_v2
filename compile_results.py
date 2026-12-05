# retrieves and parses results files, generates results plots
import json
import re
from enum import Enum
from pathlib import Path

import numpy as np
from matplotlib import pyplot as plt
from tabulate import tabulate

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
    """
    Builds a json-like dictionary from a batch results json file.
    """
    with open(batch_results_filepath, "r") as f:
        batch_results  = json.load(f)
    return batch_results

def get_test_accuracies(batch_results: dict[str, object], bias_type: AttentionBiasType, bias_strength: float) -> list[float]:
    """
    Given a batch results dictionary, returns a list of test accuracies for a given bias type and strength.
    """
    if bias_type.value not in batch_results:
        return []
    trial_data: list[dict[str, object]] = batch_results[bias_type.value]
    test_accuracies: list[float] = [float(x["test_accuracy"]) for x in trial_data if x["attn_bias_strength"] == bias_strength]
    # print(f'returning test_accuracies: {test_accuracies}')
    return test_accuracies

def get_metrics_results(metrics_results_filepath: Path) -> dict[str, object]:
    """
    Builds a json-like dictionary from a metrics results json file.
    """
    with open(metrics_results_filepath, "r") as f:
        metrics_results = json.load(f)
    return metrics_results

def get_metrics_accuracies(metrics_filepaths: list[Path]) -> list[float]:
    """
    Given a list of metrics results filepaths, returns a list of test accuracies.
    NOTE: unlike `get_test_accuracies()`, this function does not check the bias 
    type and strength. You will need to confirm that the correct metrics results
    filepaths are passed to this function.
    """
    metrics_accuracies: list[float] = []
    for metrics_filepath in metrics_filepaths:
        metrics_results = get_metrics_results(metrics_filepath)
        metrics_accuracies.append(float(metrics_results['training_details']['test_accuracy']))
    return metrics_accuracies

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
    ax0.legend(prop={"size": 10}, loc="upper center")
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
    ax0.set_ylabel("frequency")
    ax0.set_xlabel("final test accuracy interval (width 0.025)")
    ax0.set_title("Test accuracy histogram for ViT trained for 50 epochs\nwith and without attention bias (n=30)")

    fig.tight_layout()
    plt.show(block=False)


def plot_150_epochs_histogram() -> None:
    metrics_results_filepaths_sigmoid_150_0p25: list[Path] = [
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260907_145648.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260828_201049.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260828_203023.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260828_205009.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260907_100300.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260907_102253.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260907_104305.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260907_110215.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260907_112134.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260907_114058.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260907_120038.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260907_123912.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260907_125833.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260907_131802.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260907_133748.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260907_135726.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260907_141708.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260907_143701.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260907_151631.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260907_153603.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260907_155543.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260907_161523.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260907_163457.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260907_165438.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260907_171412.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260907_173352.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260907_175336.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260907_181318.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260907_183254.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260907_185238.json"),
    ]
    
    metrics_results_filepaths_sigmoid_150_4p0: list[Path] = [
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260912_104439.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260912_102444.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260912_100452.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260912_094506.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260912_092517.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260912_090531.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260912_084541.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260912_082554.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260912_080619.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260912_074638.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260912_070719.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260912_064738.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260912_062754.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260912_060811.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260912_054831.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260912_052849.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260912_050912.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260912_044936.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260912_043000.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260912_041033.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260912_035054.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260912_033117.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260912_031147.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260912_025226.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260912_023308.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260912_021337.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260912_015401.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260912_013427.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260912_011452.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260912_072700.json"),
    ]
    
    batch_results_filepaths_sigmoid_150: list[Path] = [
        Path("results/batches/batch_20260828_151611.json"),
        Path("results/batches/batch_20260907_123912.json"),
        Path("results/batches/batch_20260912_011452.json"),
        Path("results/batches/batch_20260907_004113.json"),
    ]

    batch_results_filepaths_combo_150: list[Path] = [
        Path("results/batches/batch_20260907_201614.json"),
        Path("results/batches/batch_20260912_011452.json"),
    ]

    test_configurations: list[dict[str, AttentionBiasType | float | list[Path]]] = [
        {
            "bias_type": AttentionBiasType.SIGMOID,
            "bias_strength": 0.0,
            "batch_filepaths": batch_results_filepaths_sigmoid_150,
            "use_metrics_filepaths": False,
        },
        {
            "bias_type": AttentionBiasType.SIGMOID,
            "bias_strength": 0.25,
            "batch_filepaths": metrics_results_filepaths_sigmoid_150_4p0,
            "use_metrics_filepaths": True,
        },
        {
            "bias_type": AttentionBiasType.COMBO,
            "bias_strength": 0.25,
            "batch_filepaths": batch_results_filepaths_combo_150,
            "use_metrics_filepaths": False,
        },
        {
            "bias_type": AttentionBiasType.SIGMOID,
            "bias_strength": 4.00,
            "batch_filepaths": metrics_results_filepaths_sigmoid_150_0p25,
            "use_metrics_filepaths": True,
        },
        {
            "bias_type": AttentionBiasType.COMBO,
            "bias_strength": 4.00,
            "batch_filepaths": batch_results_filepaths_combo_150,
            "use_metrics_filepaths": False,
        },
    ]

    datasets: list[list[float]] = []

    for test_config in test_configurations:
        test_accuracies: list[float] = []
        if not test_config["use_metrics_filepaths"]:
            for filepath in test_config["batch_filepaths"]:
                batch_json: dict[str, object] = get_batch_results(filepath)
                test_accuracies.extend(get_test_accuracies(batch_json, test_config["bias_type"], float(test_config["bias_strength"])))
        else:
            test_accuracies = get_metrics_accuracies(test_config["batch_filepaths"])
        print(f'{test_config["bias_type"]} strength {test_config["bias_strength"]} accuracies count: {len(test_accuracies)}')
        if len(test_accuracies) > 0:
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
    ax0.set_ylabel("frequency")
    ax0.set_xlabel("final test accuracy interval (width 0.025)")
    ax0.set_title("Test accuracy histogram for ViT trained for 150 epochs\nwith and without attention bias (n=30)")

    fig.tight_layout()
    plt.show(block=False)



def plot_250_epochs_histogram() -> None:
    batch_results_filepaths_sigmoid_4p0_250: list[Path] = [
        Path("results/batches/batch_20260913_000028.json"),
        Path("results/batches/batch_20260909_050054.json"),
        Path("results/batches/batch_20260910_071618.json"),
        Path("results/batches/batch_20260910_135057.json"),
        Path("results/batches/batch_20261202_235740.json"),
    ]

    batch_results_filepaths_combo_4p0_250: list[Path] = [
        Path("results/batches/batch_20260913_000028.json"),
        Path("results/batches/batch_20260909_050054.json"),
        Path("results/batches/batch_20260910_071618.json"),
        Path("results/batches/batch_20260910_135057.json"),
        Path("results/batches/batch_20261202_235740.json"),
    ]
    
    metrics_results_filepath_sigmoid_4p0_250: list[Path] = [
        Path("results/metrics/vit/metrics_vit_subject_4_250_epochs_20261205_011806.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_250_epochs_20261205_004613.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_250_epochs_20261205_001415.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_250_epochs_20261204_234158.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_250_epochs_20261204_231002.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_250_epochs_20260910_113753.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_250_epochs_20260910_110507.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_250_epochs_20260910_103227.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_250_epochs_20260910_095934.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_250_epochs_20260910_092658.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_250_epochs_20260910_085426.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_250_epochs_20260910_082150.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_250_epochs_20260910_074915.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_250_epochs_20260910_071618.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_250_epochs_20260910_121103.json"),
    ]
    
    metrics_results_filepaths_combo_4p0_250: list[Path] = [
        Path("results/metrics/vit/metrics_vit_subject_4_250_epochs_20261205_035914.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_250_epochs_20261205_032659.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_250_epochs_20261205_025448.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_250_epochs_20261205_022230.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_250_epochs_20261205_015019.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_250_epochs_20260910_184700.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_250_epochs_20260910_181359.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_250_epochs_20260910_174045.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_250_epochs_20260910_170736.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_250_epochs_20260910_163443.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_250_epochs_20260910_160147.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_250_epochs_20260910_145558.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_250_epochs_20260910_142318.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_250_epochs_20260910_135057.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_250_epochs_20260910_152854.json"),
    ]
    
    metrics_results_filepaths_combo_0p0_250: list[Path] = [
        Path("results/metrics/vit/metrics_vit_subject_4_250_epochs_20260913_010221.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_250_epochs_20260913_003125.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_250_epochs_20260913_000028.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_250_epochs_20260909_080513.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_250_epochs_20260909_073430.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_250_epochs_20260909_070337.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_250_epochs_20260909_063259.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_250_epochs_20260909_060207.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_250_epochs_20260909_053144.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_250_epochs_20260909_050054.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_250_epochs_20261204_014849.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_250_epochs_20261204_011724.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_250_epochs_20261204_004613.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_250_epochs_20261204_001456.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_250_epochs_20261203_234407.json"),
    ]
    
    metrics_results_filepaths_sigmoid_0p25_250: list[Path] = [
        Path("results/metrics/vit/metrics_vit_subject_4_250_epochs_20261203_172014.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_250_epochs_20261203_164653.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_250_epochs_20261203_161351.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_250_epochs_20261203_150834.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_250_epochs_20261203_143518.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_250_epochs_20261203_140231.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_250_epochs_20261203_110521.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_250_epochs_20261203_103236.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_250_epochs_20261203_100012.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_250_epochs_20261203_002939.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_250_epochs_20261204_122023.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_250_epochs_20261204_114649.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_250_epochs_20261204_111259.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_250_epochs_20261204_093509.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_250_epochs_20261204_090158.json"),
    ]
    
    metrics_results_filepaths_combo_0p25_250: list[Path] = [
        Path("results/metrics/vit/metrics_vit_subject_4_250_epochs_20261203_222946.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_250_epochs_20261203_215715.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_250_epochs_20261203_212435.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_250_epochs_20261203_205215.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_250_epochs_20261203_200739.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_250_epochs_20261203_193420.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_250_epochs_20261203_190111.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_250_epochs_20261203_182828.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_250_epochs_20261203_175545.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_250_epochs_20261202_235740.json"),
    ]

    test_configurations: list[dict[str, AttentionBiasType | float | list[Path]]] = [
        {
            "bias_type": AttentionBiasType.SIGMOID,
            "bias_strength": 0.0,
            # "batch_filepaths": batch_results_filepaths_sigmoid_4p0_250,
            "batch_filepaths": metrics_results_filepaths_combo_0p0_250,
            "use_metrics_filepaths": True,
        },
        {
            "bias_type": AttentionBiasType.SIGMOID,
            "bias_strength": 0.25,
            "batch_filepaths": metrics_results_filepaths_sigmoid_0p25_250,
            "use_metrics_filepaths": True,
        },
        {
            "bias_type": AttentionBiasType.COMBO,
            "bias_strength": 0.25,
            "batch_filepaths": metrics_results_filepaths_combo_0p25_250,
            "use_metrics_filepaths": True,
        },
        {
            "bias_type": AttentionBiasType.SIGMOID,
            "bias_strength": 4.00,
            "batch_filepaths": metrics_results_filepath_sigmoid_4p0_250,
            "use_metrics_filepaths": True,
        },
        {
            "bias_type": AttentionBiasType.COMBO,
            "bias_strength": 4.00,
            "batch_filepaths": metrics_results_filepaths_combo_4p0_250,
            "use_metrics_filepaths": True,
        },
    ]

    datasets: list[list[float]] = []

    # for test_config in test_configurations:
    #     test_accuracies: list[float] = []
    #     for filepath in test_config["batch_filepaths"]:
    #         batch_json: dict[str, object] = get_batch_results(filepath)
    #         test_accuracies.extend(get_test_accuracies(batch_json, test_config["bias_type"], float(test_config["bias_strength"])))
    #     print(f'{test_config["bias_type"]} strength {test_config["bias_strength"]} accuracies count: {len(test_accuracies)}')
    #     if len(test_accuracies) > 0:
    #         datasets.append(test_accuracies)
    # 
    for test_config in test_configurations:
        test_accuracies: list[float] = []
        if not test_config["use_metrics_filepaths"]:
            for filepath in test_config["batch_filepaths"]:
                batch_json: dict[str, object] = get_batch_results(filepath)
                test_accuracies.extend(get_test_accuracies(batch_json, test_config["bias_type"], float(test_config["bias_strength"])))
        else:
            test_accuracies = get_metrics_accuracies(test_config["batch_filepaths"])
        print(f'{test_config["bias_type"]} strength {test_config["bias_strength"]} accuracies count: {len(test_accuracies)}')
        if len(test_accuracies) > 0:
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
    ax0.set_ylabel("frequency")
    ax0.set_xlabel("final test accuracy interval (width 0.025)")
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
    plt.show(block=False)

# TODO: add summary metrics tables for all epochs counts (piggyback on histogram functions for now)
# TODO: (maybe) do batch runs for 250 epochs, 0.25 strength?

def generate_50_epochs_tables() -> None:
    # get result metrics for 50 epochs
    config_labels: list[str] = [
        "0.00 strength (no bias)",
        "0.25 strength sigmoid bias",
        "0.25 strength combo bias",
        "4.00 strength sigmoid bias",
        "4.00 strength combo bias",
    ]


    metrics_results_filepaths_sigmoid_50_0p25: list[Path] = []
    
    
    pass

def generate_150_epochs_results_tables() -> None:
    config_labels: list[str] = [
        "0.00 strength (no bias)",
        "0.25 strength sigmoid bias",
        "0.25 strength combo bias",
        "4.00 strength sigmoid bias",
        "4.00 strength combo bias",
    ]
    
    metrics_results_filepaths_sigmoid_150_0p0: list[Path] = [
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260907_084620.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260907_082722.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260907_080825.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260907_074943.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260907_073101.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260907_071217.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260907_065332.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260907_063441.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260907_061552.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260907_055704.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260907_053811.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260907_051923.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260907_050039.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260907_044203.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260907_042318.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260907_040435.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260907_034605.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260907_032722.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260907_030840.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260907_025005.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260907_023126.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260907_021303.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260907_015433.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260907_013604.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260907_005932.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260907_004113.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260828_155338.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260828_153455.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260828_151611.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260907_011739.json"),
    ]
    
    metrics_results_filepaths_combo_150_0p25: list[Path] = [
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260912_204406.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260912_202350.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260912_200337.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260912_194323.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260912_192311.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260912_190311.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260912_182311.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260912_180312.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260912_174313.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260912_172316.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260912_170318.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260912_164322.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260912_162324.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260912_160320.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260912_154324.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260912_152331.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260912_150337.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260912_144342.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260912_142350.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260912_140359.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260912_134405.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260912_132407.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260912_130408.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260912_124413.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260912_122421.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260912_120428.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260912_114438.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260912_112424.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260912_110434.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260912_184308.json"),
    ]
    
    metrics_results_filepaths_combo_150_4p0: list[Path] = [
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260908_054236.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260908_052250.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260908_050305.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260908_044321.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260908_042337.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260908_040404.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260908_034422.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260908_032440.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260908_030501.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260908_024520.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260908_022540.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260908_020601.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260908_014623.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260908_012654.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260908_010718.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260908_004739.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260908_002804.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260908_000829.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260907_232923.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260907_230952.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260907_225020.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260907_223055.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260907_221131.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260907_215210.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260907_213257.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260907_211350.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260907_205444.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260907_203528.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260907_201614.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260907_234856.json"),
    ]

    metrics_results_filepaths_sigmoid_150_0p25: list[Path] = [
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260912_104439.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260912_102444.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260912_100452.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260912_094506.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260912_092517.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260912_090531.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260912_084541.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260912_082554.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260912_080619.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260912_074638.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260912_072700.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260912_070719.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260912_064738.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260912_062754.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260912_060811.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260912_054831.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260912_052849.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260912_050912.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260912_043000.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260912_041033.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260912_035054.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260912_033117.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260912_031147.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260912_025226.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260912_023308.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260912_021337.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260912_015401.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260912_013427.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260912_011452.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260912_044936.json"),
    ]

    metrics_results_filepaths_sigmoid_150_4p0: list[Path] = [
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260907_185238.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260907_183254.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260907_181318.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260907_175336.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260907_173352.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260907_171412.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260907_165438.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260907_163457.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260907_161523.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260907_155543.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260907_153603.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260907_151631.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260907_145648.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260907_143701.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260907_141708.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260907_135726.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260907_133748.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260907_131802.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260907_125833.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260907_123912.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260907_120038.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260907_112134.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260907_110215.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260907_104305.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260907_102253.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260907_100300.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260828_205009.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260828_203023.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260828_201049.json"),
        Path("results/metrics/vit/metrics_vit_subject_4_150_epochs_20260907_114058.json"),
    ]

    test_configurations: list[dict[str, AttentionBiasType | float | list[Path]]] = [
        {
            "bias_type": AttentionBiasType.SIGMOID,
            "bias_strength": 0.0,
            "batch_filepaths": metrics_results_filepaths_sigmoid_150_0p0,
            "use_metrics_filepaths": True,
        },
        {
            "bias_type": AttentionBiasType.SIGMOID,
            "bias_strength": 0.25,
            "batch_filepaths": metrics_results_filepaths_sigmoid_150_0p25,
            "use_metrics_filepaths": True,
        },
        {
            "bias_type": AttentionBiasType.COMBO,
            "bias_strength": 0.25,
            "batch_filepaths": metrics_results_filepaths_combo_150_0p25,
            "use_metrics_filepaths": True,
        },
        {
            "bias_type": AttentionBiasType.SIGMOID,
            "bias_strength": 4.00,
            "batch_filepaths": metrics_results_filepaths_sigmoid_150_4p0,
            "use_metrics_filepaths": True,
        },
        {
            "bias_type": AttentionBiasType.COMBO,
            "bias_strength": 4.00,
            "batch_filepaths": metrics_results_filepaths_combo_150_4p0,
            "use_metrics_filepaths": True,
        },
    ]

    datasets: list[dict[PerformanceMetric, list[float]]] = []

    for test_config in test_configurations:
        print(f'adding test_config for {test_config["bias_type"]} strength {test_config["bias_strength"]}')
        metrics_values: dict[PerformanceMetric, list[float]] = {}
        for metric in PerformanceMetric:
            print(f'adding values for {metric.value}')
            metrics_values[metric] = []
            for filepath in test_config["batch_filepaths"]:
                metrics_json: dict[str, object] = get_metrics_results(filepath)
                # relevant data:
                # { ...
                # "metrics": {
                #     "accuracy": 0.085,
                #     "precision_macro": 0.09028937117417919,
                #     "recall_macro": 0.085,
                #     "f1_macro": 0.016108240933764364
                #   },
                # ...}
                metrics_values[metric].append(metrics_json["metrics"][performanceMetricToMetricsKey[metric]])
        print(f'adding metrics_values for {test_config["bias_type"]} strength {test_config["bias_strength"]} to datasets')
        # print(f'{metrics_values}')
        datasets.append(metrics_values)
        # test_accuracies: list[float] = []
        # test_accuracies = get_metrics_accuracies(test_config["batch_filepaths"])
        print(f'datasets:')
        # print(datasets)
        print(f'{test_config["bias_type"]} strength {test_config["bias_strength"]} count: {len(metrics_values[PerformanceMetric.ACCURACY])}')
    
    print("----")
        
    latex_table = generate_performance_metrics_table(
        datasets, 
        config_labels, 
        caption="Performance metrics (average over 30 trials) for test runs with 150 epochs, with and without bias", 
        label="tab:performance-metrics-150-epochs"
    )
    print(latex_table)
    
    print("----")
   
    for target_metric in PerformanceMetric:
        
        latex_summary_table = generate_summary_metrics_table(
            datasets, 
            config_labels,
            # e.g. target_performance_metric=PerformanceMetric.ACCURACY,
            target_performance_metric=target_metric,
            caption=f"{target_metric.value.capitalize()} summary metrics (avg. over 30 trials) for test runs with 150 epochs, with and without bias",
            label=f"tab:summary-metrics-{target_metric.value}-150"
        )
        print(latex_summary_table)
        
        print("----")

class PerformanceMetric(Enum):
    ACCURACY = 'accuracy'
    PRECISION = 'precision'
    RECALL = 'recall'
    F1 = 'F1'

performanceMetricToMetricsKey: dict[PerformanceMetric, str] = {
    PerformanceMetric.ACCURACY: 'accuracy',
    PerformanceMetric.PRECISION: 'precision_macro',
    PerformanceMetric.RECALL: 'recall_macro',
    PerformanceMetric.F1: 'f1_macro',
}

class SummaryMetric(Enum):
    MEAN = 'mean'
    MAX = 'max'
    MIN = 'min'
    STD = 'std'

def generate_performance_metrics_table(datasets: list[dict[PerformanceMetric, list[float]]], dataset_labels: list[str], caption: str | None = None, label: str | None = None, bold_headers: bool = True) -> str:
    """
    Generates performance metrics table (precision, recall, F1, etc.) for the given datasets
    :param datasets: list of dictionaries of data, one key per performance metric
    :param dataset_labels: list of strings representing the labels for the datasets (leftmost column)
    :param caption: optional latex caption for the table, e.g. "Performance metrics (average over all trials) for test runs with 150 epochs"
    :param label: optional latex label for the table, e.g. "tab:performance-metrics-150-epochs"
    :param bold_headers: whether to add bold latex formatting to the table headers
    """
    if len(datasets) != len(dataset_labels):
        raise ValueError(f"Datasets (length {len(datasets)}) and dataset labels (length {len(dataset_labels)}) must have the same length")
    # datasets example:
    # [
    #     {
    #         SummaryMetric.ACCURACY: [0.5, 0.65, 0.7],
    #         SummaryMetric.PRECISION: [0.5, 0.6, 0.7],
    #         SummaryMetric.RECALL: [0.55, 0.6, 0.7],
    #         SummaryMetric.F1: [0.5, 0.6, 0.7],
    #     },
    #     {
    #         SummaryMetric.ACCURACY: [0.5, 0.9, 0.7],
    #         SummaryMetric.PRECISION: [0.3, 0.6, 0.7],
    #         SummaryMetric.RECALL: [0.5, 0.6, 0.7],
    #         SummaryMetric.F1: [0.4, 0.6, 0.7],
    #     }
    # ]
    print(f'generating summary metrics table for datasets:')
    # for dataset in datasets:
    #     print(f'dataset: {dataset}')
        
    print('----')
    # print(datasets)
    print('----')
    print(f'datasets length: {len(datasets)}')
    print(f'dataset_labels: {dataset_labels}')
    
    table_data: list[list[str|float]] = []
    # build table header
    header_row: list[str] = ["configuration"] + [key.value for key in datasets[0].keys()]
    # if bold_headers:
    #     header_row = ['\\textbf{' + header + '}' for header in header_row]
    table_data.append(header_row)
    # build table body
    for dataset, dataset_label in zip(datasets, dataset_labels):
        row: list[str|float] = [dataset_label]
        for metric in dataset.keys():
            # row.append(f'{np.mean(dataset[metric]):.4f}')
            row.append(np.mean(dataset[metric]))
        table_data.append(row)
        
    # TODO: add table styles like this:
    # \begin{table}[H]
    # \centering
    # \begin{tabular}{@{}ll@{}}
    # \toprule
    # {\textbf{statistic}} & {\textbf{value}} \\ 
    # \midrule
    # {mean}               & {0.8514}         \\
    # {standard deviation} & {0.0464}         \\
    # {min}                & {0.7717}         \\
    # {max}                & {0.9525}         \\
    # \bottomrule
    # \end{tabular}
    # \caption{Summary statistics for the accuracy scores of a set of 30 vision transformers trained for 50 epochs with a sigmoid attention bias map with high weight}
    # \label{tab:50-epochs-summary-statistics}
    # \end{table}
    
    # default prints like this:
    
    # \begin{tabular}{lrrrr}
    # \hline
    #  configuration              &   accuracy &   precision &   recall &     F1 \\
    # \hline
    #  0.25 strength sigmoid bias &     0.7403 &      0.7536 &   0.7403 & 0.7140 \\
    #  0.25 strength combo bias   &     0.8370 &      0.8614 &   0.8370 & 0.8188 \\
    #  4.00 strength sigmoid bias &     0.9014 &      0.9330 &   0.9014 & 0.8916 \\
    #  4.00 strength combo bias   &     0.8756 &      0.8991 &   0.8756 & 0.8633 \\
    # \hline
    # \end{tabular}
    
    # print table
    # print(tabulate(table_data, headers="firstrow", tablefmt="fancy_grid"))
    # table_rows, column_widths = tabulate(table_data)
    # latex_table = tabulate(table_data, headers="firstrow", tablefmt="latex", floatfmt=".4f")
    latex_table: str = "\\begin{table}[H]\n\\centering\n"
    latex_table: str = latex_table + tabulate(table_data, headers="firstrow", tablefmt="latex_booktabs", floatfmt=".4f")
    if caption is not None:
        latex_table: str = latex_table + f"\n\\caption{{{caption}}}"
    if label is not None:
        latex_table: str = latex_table + f"\n\\label{{{label}}}"
    latex_table: str = latex_table + "\n\\end{table}"
    # for table_row in table_rows:
    #     print(table_row)
    if bold_headers:
        toprule_split: str = latex_table.split("\\toprule")
        table_top: str = toprule_split[0]
        # remove the first newline before the first header text
        table_bottomsplit: str = toprule_split[1].replace("\n", "", 1)
        bottomrule_split: str = table_bottomsplit.split("\\midrule")
        header_row: str = bottomrule_split[0]
        table_bottom: str = bottomrule_split[1]
        
        header_row_elements: list[str] = header_row.replace("\\", "").split("&")
        header_row_nonewline: list[str] = [element.replace("\n", "") for element in header_row_elements]
        bold_header_row_elements: list[str] = [f"\\textbf{{{element.strip()}}}" for element in header_row_nonewline]
        bold_header_row: str = " & ".join(bold_header_row_elements) + " \\\\\n"
        table_bottomsplit = table_bottomsplit.replace(header_row, bold_header_row)
        
        # latex_table: str = table_top + "\n\\toprule\n" + bold_header_row + "\n\\midrule\n" + table_bottom
        latex_table: str = table_top + "\\toprule\n" + table_bottomsplit
        
        # TODO: in table body columns, boldface the highest value in each column
        
    return latex_table


def generate_summary_metrics_table(datasets: list[dict[PerformanceMetric, list[float]]], dataset_labels: list[str], target_performance_metric: PerformanceMetric,
                                       caption: str | None = None, label: str | None = None,
                                       bold_headers: bool = True) -> str:
    """
    Generates performance metrics table (precision, recall, F1, etc.) for the given datasets
    :param datasets: list of dictionaries of data, one key per performance metric
    :param dataset_labels: list of strings representing the labels for the datasets (leftmost column)
    :param target_performance_metric: the performance metric to select from the datasets when calculating summary metrics
    :param caption: optional latex caption for the table, e.g. "Performance metrics (average over all trials) for test runs with 150 epochs"
    :param label: optional latex label for the table, e.g. "tab:performance-metrics-150-epochs"
    :param bold_headers: whether to add bold latex formatting to the table headers
    """
    if len(datasets) != len(dataset_labels):
        raise ValueError(
            f"Datasets (length {len(datasets)}) and dataset labels (length {len(dataset_labels)}) must have the same length")
    # datasets example:
    # [
    #     {
    #         SummaryMetric.ACCURACY: [0.5, 0.65, 0.7],
    #         SummaryMetric.PRECISION: [0.5, 0.6, 0.7],
    #         SummaryMetric.RECALL: [0.55, 0.6, 0.7],
    #         SummaryMetric.F1: [0.5, 0.6, 0.7],
    #     },
    #     {
    #         SummaryMetric.ACCURACY: [0.5, 0.9, 0.7],
    #         SummaryMetric.PRECISION: [0.3, 0.6, 0.7],
    #         SummaryMetric.RECALL: [0.5, 0.6, 0.7],
    #         SummaryMetric.F1: [0.4, 0.6, 0.7],
    #     }
    # ]
    print(f'generating summary metrics table for datasets:')
    # for dataset in datasets:
    #     print(f'dataset: {dataset}')

    print('----')
    # print(datasets)
    print('----')
    print(f'datasets length: {len(datasets)}')
    print(f'dataset_labels: {dataset_labels}')
    selected_summary_metrics: list[SummaryMetric] = [SummaryMetric.MEAN, SummaryMetric.MAX, SummaryMetric.MIN, SummaryMetric.STD]

    header_row: list[str] = ["configuration"] + [metric.value for metric in selected_summary_metrics]


    table_data: list[list[str | float]] = []
    # build table header
    header_row: list[str] = ["configuration"] + ["__backslash__makecell[r]__opencurly__" + target_performance_metric.value + "__backslash____backslash__" + metric.value + "__closecurly__" for metric in selected_summary_metrics]
    # if bold_headers:
    #     header_row = ['\\textbf{' + header + '}' for header in header_row]
    table_data.append(header_row)
    # build table body
    for dataset, dataset_label in zip(datasets, dataset_labels):
        row: list[str | float] = [dataset_label]
        metric_data: list[float] = dataset[target_performance_metric]
        row.append(np.mean(metric_data))
        row.append(np.max(metric_data))
        row.append(np.min(metric_data))
        row.append(np.std(metric_data))
        
        # for metric in dataset.keys():
        #     # row.append(f'{np.mean(dataset[metric]):.4f}')
        #     row.append(np.mean(dataset[metric]))
        #     row.append(np.max(dataset[metric]))
        #     row.append(np.min(dataset[metric]))
        #     row.append(np.std(dataset[metric]))
        table_data.append(row)

    # TODO: add table styles like this:
    # \begin{table}[H]
    # \centering
    # \begin{tabular}{@{}ll@{}}
    # \toprule
    # {\textbf{statistic}} & {\textbf{value}} \\
    # \midrule
    # {mean}               & {0.8514}         \\
    # {standard deviation} & {0.0464}         \\
    # {min}                & {0.7717}         \\
    # {max}                & {0.9525}         \\
    # \bottomrule
    # \end{tabular}
    # \caption{Summary statistics for the accuracy scores of a set of 30 vision transformers trained for 50 epochs with a sigmoid attention bias map with high weight}
    # \label{tab:50-epochs-summary-statistics}
    # \end{table}

    # default prints like this:

    # \begin{tabular}{lrrrr}
    # \hline
    #  configuration              &   accuracy &   precision &   recall &     F1 \\
    # \hline
    #  0.25 strength sigmoid bias &     0.7403 &      0.7536 &   0.7403 & 0.7140 \\
    #  0.25 strength combo bias   &     0.8370 &      0.8614 &   0.8370 & 0.8188 \\
    #  4.00 strength sigmoid bias &     0.9014 &      0.9330 &   0.9014 & 0.8916 \\
    #  4.00 strength combo bias   &     0.8756 &      0.8991 &   0.8756 & 0.8633 \\
    # \hline
    # \end{tabular}

    # TODO: append table and caption before and after tabular
    # TODO: boldface the header row text

    # print table
    # print(tabulate(table_data, headers="firstrow", tablefmt="fancy_grid"))
    # table_rows, column_widths = tabulate(table_data)
    # latex_table = tabulate(table_data, headers="firstrow", tablefmt="latex", floatfmt=".4f")
    latex_table: str = "\\begin{table}[H]\n\\centering\n"
    latex_table: str = latex_table + tabulate(table_data, headers="firstrow", tablefmt="latex_booktabs", floatfmt=".4f")
    if caption is not None:
        latex_table: str = latex_table + f"\n\\caption{{{caption}}}"
    if label is not None:
        latex_table: str = latex_table + f"\n\\label{{{label}}}"
    latex_table: str = latex_table + "\n\\end{table}"
    # for table_row in table_rows:
    #     print(table_row)
    if bold_headers:
        toprule_split: str = latex_table.split("\\toprule")
        table_top: str = toprule_split[0]
        # remove the first newline before the first header text
        table_bottomsplit: str = toprule_split[1].replace("\n", "", 1)
        bottomrule_split: str = table_bottomsplit.split("\\midrule")
        header_row: str = bottomrule_split[0]
        table_bottom: str = bottomrule_split[1]

        header_row_elements: list[str] = header_row.replace("\\", "").split("&")
        header_row_nonewline: list[str] = [element.replace("\n", "") for element in header_row_elements]
        bold_header_row_elements: list[str] = [f"\\textbf{{{element.strip()}}}" for element in header_row_nonewline]
        bold_header_row: str = " & ".join(bold_header_row_elements) + " \\\\\n"
        table_bottomsplit = table_bottomsplit.replace(header_row, bold_header_row)

        # latex_table: str = table_top + "\n\\toprule\n" + bold_header_row + "\n\\midrule\n" + table_bottom
        latex_table: str = table_top + "\\toprule\n" + table_bottomsplit

        # TODO: in table body columns, boldface the highest value in each column
    
    # add line breaks to headers
    latex_table = latex_table.replace("__backslash__", "\\")
    latex_table = latex_table.replace("__opencurly__", "{")
    latex_table = latex_table.replace("__closecurly__", "}")
    
    # reduce whitespace between columns
    long_spaces_regex = re.compile(r"\s{3,}")
    latex_table = long_spaces_regex.sub("   ", latex_table)

    return latex_table


if __name__ == "__main__":
    # plot_50_epochs_histogram()
    # plot_150_epochs_histogram()
    # plot_250_epochs_histogram()
    # dummy datasets:
    test_datasets: list[dict[PerformanceMetric, list[float]]] = [
        {
            PerformanceMetric.ACCURACY: [0.5, 0.65, 0.7, 0.75, 0.68],
            # PerformanceMetric.PRECISION: [0.5, 0.6, 0.7],
            # PerformanceMetric.RECALL: [0.55, 0.6, 0.7],
            # PerformanceMetric.F1: [0.2, 0.3, 0.22],
        },
        {
            PerformanceMetric.ACCURACY: [0.5, 0.9, 0.7, 0.55, 0.62],
            # PerformanceMetric.PRECISION: [0.3, 0.6, 0.7],
            # PerformanceMetric.RECALL: [0.5, 0.6, 0.7],
            # PerformanceMetric.F1: [0.4, 0.6, 0.7],
        },
        {
            PerformanceMetric.ACCURACY: [0.98, 0.9, 0.89, 0.87, 0.92],
            # PerformanceMetric.PRECISION: [0.78, 0.84, 0.92],
            # PerformanceMetric.RECALL: [0.83, 0.87, 0.90],
            # PerformanceMetric.F1: [0.94, 0.93, 0.97],
        }
    ] 
    # test_datasets: list[dict[SummaryMetric, list[float]]] = []
    # for metric in SummaryMetric:
    #     test_datasets.append({metric: np.random.rand(3).tolist()})
    print_table = generate_performance_metrics_table(test_datasets, ["strength 0.25 sigmoid bias", "strength 0.25 combo bias", "strength 4.00 sigmoid bias"])
    print(print_table)
    # generate_50_epochs_tables()

    print_summary_table = generate_summary_metrics_table(
        test_datasets, 
        ["strength 0.25 sigmoid bias", "strength 0.25 combo bias", "strength 4.00 sigmoid bias"], 
        target_performance_metric=PerformanceMetric.ACCURACY,
        caption="Summary metrics for accuracy for trials with 150 epochs, with and without bias",
        label="tab:summary-metrics-accuracy-150"
    )
    print(print_summary_table)
    
    # TODO: reconcile mean accuracy for sigmoid 0.25 150 (which 30 of 33?) etc.
    # NOTE: mean for sigmoid 4.00, combo 4.00 match. combo 0.25 does not.
    # review calculations in spreadsheet as well as those here. Is it possible some of the runs are mislabeled?
    
    generate_150_epochs_results_tables()
