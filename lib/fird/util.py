import numpy as np
import numpy.typing as npt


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
):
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
    magnitude_response = np.abs(
        np.polynomial.polynomial.polyval(wexp, impulse_response, tensor=False)
    )
    return magnitude_response


def _plot_mag(
    a: npt.NDArray[float], zero_phase: bool, plot_db: bool
) -> npt.NDArray[float]:
    """
    Adapt magnitude values for plotting based on the *zero_phase* and *plot_db* arguments.
    """
    if plot_db:
        return -20 * np.log10(np.abs(a))
    if not zero_phase:
        return np.abs(a)
    return a
