import numpy as np
import numpy.typing as npt


def insert_zeros(a: npt.NDArray[float], number_of_zeros) -> npt.NDArray[float]:
    # Create a new array with space for the original elements and the zeros
    result = np.zeros(len(a) + number_of_zeros * len(a), dtype=a.dtype)

    # Place the original elements at the correct positions
    result[:: number_of_zeros + 1] = a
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
