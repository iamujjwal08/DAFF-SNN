
import json
import logging
from pathlib import Path

import numpy as np
import scipy.io as sio
import matplotlib.pyplot as plt

from preprocessing.tvd import tvd_eeg, HAVE_NUMBA


# =====================================================
# PATHS
# =====================================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = (
    PROJECT_DIR
    / "data"
    / "contaminated_mat"
    / "Contaminated_Data.mat"
)

OUTPUT_DIR = PROJECT_DIR / "results" / "denoised_mat"
PLOT_DIR = OUTPUT_DIR / "plots"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
PLOT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "Denoised_Data_TVD.mat"


# =====================================================
# TVD CONFIGURATION
# =====================================================

LAMBDA_SCALE = 1.0
MODE = "direct"

EXPECTED_SIMULATIONS = 54
EXPECTED_CHANNELS = 19

EPSILON = 1e-12


# =====================================================
# LOGGING
# =====================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler(OUTPUT_DIR / "processing_log.txt"),
        logging.StreamHandler()
    ],
    force=True
)

logger = logging.getLogger(__name__)


# =====================================================
# METRIC AND NOISE ESTIMATION FUNCTIONS
# =====================================================

def estimate_noise_sigma(signal):
    """
    Robust noise-scale estimate using first-difference MAD.

    This is an estimate, not a measurement against
    a known clean reference.
    """

    signal = np.asarray(signal, dtype=np.float64)

    if signal.size < 2:
        return 0.0

    difference = np.diff(signal)

    mad = np.median(
        np.abs(difference - np.median(difference))
    )

    sigma = mad / (0.6745 * np.sqrt(2))

    return float(sigma)


def calculate_signal_metrics(signal):
    """Calculate basic signal statistics."""

    signal = np.asarray(signal, dtype=np.float64)

    rms = float(np.sqrt(np.mean(signal ** 2)))

    peak = float(np.max(np.abs(signal)))

    crest_factor = (
        peak / rms if rms > EPSILON else 0.0
    )

    return {
        "rms": rms,
        "peak_amplitude": peak,
        "crest_factor": float(crest_factor)
    }


def calculate_comparison_metrics(contaminated, denoised):
    """
    Calculate comparison metrics.

    MSE and RMSE here measure the difference between
    contaminated and denoised signals. They are NOT
    errors against a clean reference.
    """

    residual = contaminated - denoised

    mse = float(np.mean(residual ** 2))
    rmse = float(np.sqrt(mse))

    rms_denoised = np.sqrt(np.mean(denoised ** 2))
    rms_residual = np.sqrt(np.mean(residual ** 2))

    if np.std(contaminated) > EPSILON and np.std(denoised) > EPSILON:
        cc = float(np.corrcoef(contaminated, denoised)[0, 1])
    else:
        cc = 0.0

    if rms_residual > EPSILON:
        estimated_snr = float(
            10 * np.log10(
                (rms_denoised ** 2) / (rms_residual ** 2)
            )
        )
    else:
        estimated_snr = float("inf")

    return {
        "mse_difference": mse,
        "rmse_difference": rmse,
        "residual_rms": rms_residual,
        "correlation_coefficient": cc,
        "residual_snr_estimate_db": estimated_snr
    }


# =====================================================
# PLOTTING FUNCTION
# =====================================================

def save_comparison_plot(
    contaminated,
    denoised,
    simulation_number,
    channel_number
):
    residual = contaminated - denoised

    fig, axes = plt.subplots(
        3, 1,
        figsize=(15, 10),
        sharex=True
    )

    axes[0].plot(contaminated, linewidth=0.7)
    axes[0].set_title("Contaminated EEG Signal")
    axes[0].set_ylabel("Amplitude")
    axes[0].grid(alpha=0.3)

    axes[1].plot(denoised, linewidth=0.7)
    axes[1].set_title("TVD Denoised EEG Signal")
    axes[1].set_ylabel("Amplitude")
    axes[1].grid(alpha=0.3)

    axes[2].plot(residual, linewidth=0.7)
    axes[2].set_title("Removed Component (Residual)")
    axes[2].set_xlabel("Samples")
    axes[2].set_ylabel("Amplitude")
    axes[2].grid(alpha=0.3)

    fig.suptitle(
        f"Simulation {simulation_number}, "
        f"Channel {channel_number}",
        fontsize=14
    )

    plt.tight_layout()

    filename = (
        f"sim{simulation_number}_"
        f"channel{channel_number}_comparison.png"
    )

    plt.savefig(
        PLOT_DIR / filename,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)


# =====================================================
# LOAD INPUT DATA
# =====================================================

if not INPUT_FILE.exists():
    raise FileNotFoundError(
        f"Input MATLAB file not found:\n{INPUT_FILE}"
    )

logger.info("Loading contaminated MATLAB data")

mat_data = sio.loadmat(INPUT_FILE)

denoised_data = {}
parameter_data = {}

channel_results = []
simulation_results = []

total_channels_processed = 0


# =====================================================
# PROCESS ALL 54 SIMULATIONS
# =====================================================

for sim in range(1, EXPECTED_SIMULATIONS + 1):

    key = f"sim{sim}_con"

    if key not in mat_data:
        raise KeyError(f"Missing MATLAB variable: {key}")

    eeg = np.asarray(
        mat_data[key],
        dtype=np.float64
    )

    if eeg.ndim != 2:
        raise ValueError(
            f"{key} must be a 2D array. Got {eeg.shape}"
        )

    # Ensure shape is (channels, samples)
    if eeg.shape[0] != EXPECTED_CHANNELS:
        if eeg.shape[1] == EXPECTED_CHANNELS:
            eeg = eeg.T
        else:
            raise ValueError(
                f"{key}: Expected {EXPECTED_CHANNELS} channels, "
                f"got shape {eeg.shape}"
            )

    if eeg.shape[1] < 2:
        raise ValueError(
            f"{key} has insufficient samples."
        )

    if not np.all(np.isfinite(eeg)):
        raise ValueError(
            f"NaN or Inf found in {key}"
        )

    logger.info(
        "Processing simulation %d/%d | Shape: %s",
        sim,
        EXPECTED_SIMULATIONS,
        eeg.shape
    )

    # -------------------------------------------------
    # APPLY TVD
    # -------------------------------------------------

    denoised = np.asarray(
        tvd_eeg(
            eeg,
            lambda_scale=LAMBDA_SCALE,
            mode=MODE
        ),
        dtype=np.float64
    )

    if denoised.shape != eeg.shape:
        raise ValueError(
            f"Shape mismatch for simulation {sim}"
        )

    if not np.all(np.isfinite(denoised)):
        raise ValueError(
            f"Invalid denoised values in simulation {sim}"
        )

    output_key = f"sim{sim}_denoised"

    denoised_data[output_key] = denoised.astype(np.float32)

    simulation_channel_metrics = []

    # -------------------------------------------------
    # CHANNEL-WISE METRICS
    # -------------------------------------------------

    channel_lambdas = []

    for ch_index in range(EXPECTED_CHANNELS):

        contaminated_channel = eeg[ch_index]
        denoised_channel = denoised[ch_index]

        residual = (
            contaminated_channel - denoised_channel
        )

        sigma = estimate_noise_sigma(
            contaminated_channel
        )

        # This is the estimated scale parameter,
        # not necessarily the exact lambda used internally.
        channel_lambdas.append(
            float(LAMBDA_SCALE * sigma)
        )

        contaminated_metrics = calculate_signal_metrics(
            contaminated_channel
        )

        denoised_metrics = calculate_signal_metrics(
            denoised_channel
        )

        comparison_metrics = calculate_comparison_metrics(
            contaminated_channel,
            denoised_channel
        )

        result = {
            "simulation": sim,
            "channel": ch_index + 1,

            "contaminated_rms":
                contaminated_metrics["rms"],

            "denoised_rms":
                denoised_metrics["rms"],

            "contaminated_cf":
                contaminated_metrics["crest_factor"],

            "denoised_cf":
                denoised_metrics["crest_factor"],

            "noise_sigma_estimate": sigma,

            "mse_difference":
                comparison_metrics["mse_difference"],

            "rmse_difference":
                comparison_metrics["rmse_difference"],

            "residual_rms":
                comparison_metrics["residual_rms"],

            "cc":
                comparison_metrics["correlation_coefficient"],

            "residual_snr_estimate_db":
                comparison_metrics["residual_snr_estimate_db"]
        }

        channel_results.append(result)
        simulation_channel_metrics.append(result)

        total_channels_processed += 1

    # -------------------------------------------------
    # SIMULATION-WISE SUMMARY
    # -------------------------------------------------

    simulation_summary = {
        "simulation": sim,
        "channels_processed": EXPECTED_CHANNELS,
        "samples_per_channel": int(eeg.shape[1]),

        "contaminated_rms": float(
            np.mean([
                x["contaminated_rms"]
                for x in simulation_channel_metrics
            ])
        ),

        "denoised_rms": float(
            np.mean([
                x["denoised_rms"]
                for x in simulation_channel_metrics
            ])
        ),

        "contaminated_cf": float(
            np.mean([
                x["contaminated_cf"]
                for x in simulation_channel_metrics
            ])
        ),

        "denoised_cf": float(
            np.mean([
                x["denoised_cf"]
                for x in simulation_channel_metrics
            ])
        ),

        "average_cc": float(
            np.mean([
                x["cc"]
                for x in simulation_channel_metrics
            ])
        ),

        "average_mse_difference": float(
            np.mean([
                x["mse_difference"]
                for x in simulation_channel_metrics
            ])
        ),

        "average_rmse_difference": float(
            np.mean([
                x["rmse_difference"]
                for x in simulation_channel_metrics
            ])
        )
    }

    simulation_results.append(simulation_summary)

    # -------------------------------------------------
    # SAVE PLOT FOR SIMULATION 1
    # -------------------------------------------------

    if sim == 1:
        save_comparison_plot(
            eeg[0],
            denoised[0],
            simulation_number=sim,
            channel_number=1
        )

    # Save additional examples without generating
    # hundreds of unnecessary plots.
    if sim in (10, 25, 40, 54):
        save_comparison_plot(
            eeg[0],
            denoised[0],
            simulation_number=sim,
            channel_number=1
        )

    parameter_data[f"sim{sim}"] = {
        "input_shape": list(eeg.shape),
        "lambda_scale": LAMBDA_SCALE,
        "mode": MODE,
        "estimated_channel_noise_sigma": channel_lambdas
    }

    logger.info(
        "Simulation %d completed successfully",
        sim
    )


# =====================================================
# SAVE DENOISED MATLAB FILE
# =====================================================

logger.info("Saving denoised MATLAB data")

sio.savemat(
    OUTPUT_FILE,
    denoised_data,
    do_compression=True
)


# =====================================================
# SAVE PARAMETERS
# =====================================================

settings = {
    "algorithm": "Condat 1D Total Variation Denoising",
    "reference": "Condat, IEEE Signal Processing Letters, 2013",
    "lambda_scale": LAMBDA_SCALE,
    "mode": MODE,
    "numba_available": HAVE_NUMBA,
    "simulations_processed": EXPECTED_SIMULATIONS,
    "channels_per_simulation": EXPECTED_CHANNELS,
    "total_channels_processed": total_channels_processed,
    "snr_note": (
        "Residual-based SNR is an estimate. "
        "True SNR requires clean reference EEG."
    ),
    "mse_rmse_note": (
        "MSE and RMSE represent contaminated-denoised "
        "signal differences, not clean-reference errors."
    ),
    "simulation_parameters": parameter_data
}

with open(
    OUTPUT_DIR / "TVD_parameters.json",
    "w",
    encoding="utf-8"
) as file:
    json.dump(settings, file, indent=4)


# =====================================================
# VERIFY SAVED MAT FILE
# =====================================================

logger.info("Verifying saved MATLAB output")

check = sio.loadmat(OUTPUT_FILE)

expected_keys = [
    f"sim{i}_denoised"
    for i in range(1, EXPECTED_SIMULATIONS + 1)
]

for key in expected_keys:

    if key not in check:
        raise RuntimeError(
            f"Missing output variable: {key}"
        )

    if check[key].ndim != 2:
        raise RuntimeError(
            f"Invalid output dimensions: {key}"
        )

if total_channels_processed != (
    EXPECTED_SIMULATIONS * EXPECTED_CHANNELS
):
    raise RuntimeError(
        "Unexpected total channel count."
    )

logger.info("--------------------------------------")
logger.info("TVD DENOISING COMPLETED SUCCESSFULLY")
logger.info("Simulations processed: %d", EXPECTED_SIMULATIONS)
logger.info("Channels processed: %d", total_channels_processed)
logger.info("Algorithm: Condat direct TVD")
logger.info("Lambda scale: %s", LAMBDA_SCALE)
logger.info("Numba available: %s", HAVE_NUMBA)
logger.info("Output: %s", OUTPUT_FILE)
logger.info("--------------------------------------")
