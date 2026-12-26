
"""1-D Total Variation Denoising using Condat's direct algorithm.

Solves:
    min_x 0.5 * ||y - x||^2 + lambda * ||D x||_1

Reference:
    L. Condat, IEEE Signal Processing Letters,
    Vol. 20, No. 11, 2013.

Supports:
    - Numba acceleration
    - Pure Python fallback
    - Channel-wise EEG denoising
    - Direct and baseline modes
    - Robust MAD noise estimation
"""

import logging
import numpy as np

try:
    from numba import njit
    HAVE_NUMBA = True
except ImportError:
    HAVE_NUMBA = False

    def njit(*args, **kwargs):
        if len(args) == 1 and callable(args[0]):
            return args[0]
        return lambda func: func


logger = logging.getLogger(__name__)


@njit(cache=True)
def _condat(y, lam, out):

    n = y.shape[0]

    if n == 0:
        return

    k = 0
    k0 = 0

    umin = lam
    umax = -lam

    vmin = y[0] - lam
    vmax = y[0] + lam

    kplus = 0
    kminus = 0

    twolam = 2.0 * lam
    minlam = -lam

    while True:

        while k == n - 1:

            if umin < 0.0:

                while True:
                    out[k0] = vmin
                    k0 += 1
                    if k0 > kminus:
                        break

                kminus = k0
                k = k0

                vmin = y[k]
                umin = lam
                umax = vmin + umin - vmax

            elif umax > 0.0:

                while True:
                    out[k0] = vmax
                    k0 += 1
                    if k0 > kplus:
                        break

                kplus = k0
                k = k0

                vmax = y[k]
                umax = minlam
                umin = vmax + umax - vmin

            else:

                vmin += umin / (k - k0 + 1)

                while True:
                    out[k0] = vmin
                    k0 += 1
                    if k0 > k:
                        break

                return

        umin += y[k + 1] - vmin

        if umin < minlam:

            while True:
                out[k0] = vmin
                k0 += 1
                if k0 > kminus:
                    break

            kplus = k0
            kminus = k0
            k = k0

            vmin = y[k]
            vmax = vmin + twolam

            umin = lam
            umax = minlam

        else:

            umax += y[k + 1] - vmax

            if umax > lam:

                while True:
                    out[k0] = vmax
                    k0 += 1
                    if k0 > kplus:
                        break

                kplus = k0
                kminus = k0
                k = k0

                vmax = y[k]
                vmin = vmax - twolam

                umin = lam
                umax = minlam

            else:

                k += 1

                if umin >= lam:
                    kminus = k
                    vmin += (umin - lam) / (kminus - k0 + 1)
                    umin = lam

                if umax <= minlam:
                    kplus = k
                    vmax += (umax + lam) / (kplus - k0 + 1)
                    umax = minlam


def tv_denoise(y, lam: float) -> np.ndarray:
    """Apply exact 1-D TV denoising."""

    y = np.ascontiguousarray(y, dtype=np.float64)

    if y.ndim != 1:
        raise ValueError("tv_denoise expects a 1-D signal")

    if not np.all(np.isfinite(y)):
        raise ValueError("Signal contains NaN or Inf")

    if lam <= 0 or y.size < 2:
        return y.copy()

    out = np.empty_like(y)

    _condat(y, float(lam), out)

    return out


def noise_sigma(y) -> float:
    """Robust noise standard deviation using MAD of first differences."""

    y = np.asarray(y, dtype=np.float64)

    d = np.diff(y)

    if d.size == 0:
        return 0.0

    mad = np.median(np.abs(d - np.median(d)))

    return float(mad / (0.6745 * np.sqrt(2)))


def tvd_eeg(
    x: np.ndarray,
    lambda_scale: float = 1.0,
    mode: str = "direct"
) -> np.ndarray:
    """
    Apply TVD independently to every channel.

    Input:
        x: (channels, samples)

    Modes:
        direct:
            Return TVD estimate.

        baseline:
            Return original signal minus TVD estimate.
    """

    x = np.asarray(x, dtype=np.float64)

    if x.ndim != 2:
        raise ValueError("Input must have shape (channels, samples)")

    if not np.all(np.isfinite(x)):
        raise ValueError("Input contains NaN or Inf")

    if lambda_scale < 0:
        raise ValueError("lambda_scale cannot be negative")

    if mode not in ("direct", "baseline"):
        raise ValueError(
            "mode must be 'direct' or 'baseline'"
        )

    if not HAVE_NUMBA and x.size > 2_000_000:
        logger.warning(
            "Numba is not installed. TVD may be slow."
        )

    out = np.empty(x.shape, dtype=np.float32)

    lambdas = []

    for c in range(x.shape[0]):

        y = np.ascontiguousarray(x[c])

        sigma = noise_sigma(y)

        lam = lambda_scale * sigma

        lambdas.append(lam)

        if lam > 0:
            estimate = tv_denoise(y, lam)
        else:
            estimate = y.copy()

        if mode == "direct":
            out[c] = estimate
        else:
            out[c] = y - estimate

    return out


if __name__ == "__main__":

    test_signal = np.random.default_rng(42).normal(
        size=1000
    )

    result = tv_denoise(test_signal, 1.0)

    print("TVD test completed")
    print("Numba available:", HAVE_NUMBA)
    print("Input shape:", test_signal.shape)
    print("Output shape:", result.shape)
