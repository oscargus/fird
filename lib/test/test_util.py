import numpy as np

from fird.util import _plot_mag


def test_plot_mag_decibels() -> None:
    np.testing.assert_allclose(
        _plot_mag(np.array([1.0, 0.1, -0.01, 0]), False, True),
        [0, -20, -40, -np.inf],
    )
