import numpy as np
import numpy.typing as npt


def _fir_basis(
    indices: npt.ArrayLike,
    frequency: float,
    *,
    odd_order: bool,
    even_symmetry: bool,
    period: int,
) -> npt.NDArray[np.float64]:
    """Return the real amplitude basis for a linear-phase FIR filter."""
    indices = np.asarray(indices)
    positions = indices + 0.5 if odd_order else indices
    angles = positions * frequency * period * np.pi
    basis = 2 * (np.cos(angles) if even_symmetry else np.sin(angles))
    if not odd_order and even_symmetry:
        basis = np.where(indices == 0, 1, basis)
    return basis


def expand(a: npt.NDArray[float], m: int) -> npt.NDArray[float]:
    """
    Insert zeros/expand array.

    Insert *m* - 1 zeros between every element of *a*.
    Useful for upsampling impulse responses.

    Parameters
    ----------
    a : 1D-array
        The array to expand.
    m : int
        Expansion factor.
    """
    # Create a new array with space for the original elements and the zeros
    result = np.zeros(m * len(a), dtype=a.dtype)

    # Place the original elements at the correct positions
    result[::m] = a
    return result


def magnitude_response(
    impulse_response: npt.NDArray[float], frequencies: npt.NDArray[float]
) -> npt.NDArray[float]:
    """
    Determine magnitude response from impulse response.

    Parameters
    ----------
    impulse_response : array-like
        Impulse response.
    frequencies : array-like
        Frequency-points.

    Returns
    -------
    magnitude_response : ndarray
        The frequency response.
    """
    wexp = np.exp(-1j * frequencies * np.pi)
    return np.abs(
        np.polynomial.polynomial.polyval(wexp, impulse_response, tensor=False)
    )


def _plot_mag(
    a: npt.NDArray[float], zero_phase: bool, plot_db: bool
) -> npt.NDArray[float]:
    """
    Adapt magnitude values for plotting based on the *zero_phase* and *plot_db* arguments.
    """
    if plot_db:
        with np.errstate(divide="ignore"):
            return 20 * np.log10(np.abs(a))
    if not zero_phase:
        return np.abs(a)
    return a
