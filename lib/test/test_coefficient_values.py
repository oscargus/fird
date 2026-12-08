from unittest.mock import Mock, patch

import numpy as np
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.collections import PathCollection
from matplotlib.figure import Figure

from fird.bound import Bound, ComplexBound
from fird.util import coefficient_values


def test_sparse_enumeration_large_interval() -> None:
    powers = 2.0 ** np.arange(61)
    expected = np.concatenate((-powers[::-1], [0], powers))
    np.testing.assert_array_equal(
        coefficient_values(-(2**60), 2**60, 0, max_spt_terms=1), expected
    )


@pytest.mark.parametrize(
    ("lower", "upper", "limit", "expected"),
    [
        (0.26, 0.49, None, []),
        (0.26, 0.51, None, [0.5]),
        (-0.51, -0.26, 1, [-0.5]),
        (-1, 1, 0, [0]),
        (0.1, 1, 0, []),
        (1, -1, None, []),
        (-1, 1, None, np.arange(-4, 5) / 4),
    ],
)
def test_grid_rounding_and_empty_sets(
    lower: float, upper: float, limit: int | None, expected: object
) -> None:
    values = coefficient_values(lower, upper, np.int64(2), max_spt_terms=limit)
    np.testing.assert_array_equal(values, expected)
    assert values.dtype == np.float64
    assert values.ndim == 1


@pytest.mark.parametrize(
    "kwargs",
    [
        {"lower": np.nan},
        {"upper": np.inf},
        {"fractional_bits": -1},
        {"fractional_bits": True},
        {"fractional_bits": 1.5},
        {"max_spt_terms": -1},
        {"max_spt_terms": True},
        {"max_spt_terms": 1.5},
        {"max_values": 0},
        {"max_values": True},
        {"max_values": 1.5},
    ],
)
def test_invalid_enumeration_parameters(kwargs: dict) -> None:
    options = {"lower": -1, "upper": 1, "fractional_bits": 2} | kwargs
    with pytest.raises(
        ValueError, match=r"finite|fractional_bits|max_spt_terms|max_values"
    ):
        coefficient_values(**options)


def test_enumeration_limit_checked_before_allocation() -> None:
    with patch("fird.util.np.empty", side_effect=AssertionError("allocated")):
        with pytest.raises(ValueError, match="max_values"):
            coefficient_values(-1, 1, 30)
    np.testing.assert_array_equal(coefficient_values(0, 1, 0, max_values=2), [0, 1])


@pytest.mark.parametrize("odd_length", [True, False])
@pytest.mark.parametrize("even_symmetry", [True, False])
@pytest.mark.parametrize("whole", [True, False])
def test_scatter_symmetry_and_order(
    odd_length: bool, even_symmetry: bool, whole: bool
) -> None:
    bounds = Bound(
        lower=[0, 0.1],
        upper=[0.25, 1],
        odd_length=odd_length,
        even_symmetry=even_symmetry,
    )
    candidates = [[0, 0.25], [0.25, 0.5, 1]]
    if odd_length and not even_symmetry:
        candidates[0] = [0]
    if whole:
        reflected = candidates[1:] if odd_length else candidates
        sign = 1 if even_symmetry else -1
        candidates = [
            sorted(sign * v for v in tap) for tap in reflected[::-1]
        ] + candidates
    axes = Mock()
    collection = bounds.plot_values(
        axes,
        fractional_bits=2,
        max_spt_terms=1,
        whole=whole,
        color="C2",
        s=12,
    )
    x, y = axes.scatter.call_args.args
    np.testing.assert_array_equal(
        x, [i for i, tap in enumerate(candidates) for _ in tap]
    )
    np.testing.assert_array_equal(y, [v for tap in candidates for v in tap])
    assert axes.scatter.call_args.kwargs == {"color": "C2", "s": 12}
    assert collection is axes.scatter.return_value
    np.testing.assert_array_equal(bounds._lower, [0, 0.1])
    np.testing.assert_array_equal(bounds._upper, [0.25, 1])


def test_scatter_limits_include_mirrored_taps() -> None:
    bounds = Bound(lower=[0, 0], upper=[1, 1])
    axes = Mock()
    with patch(
        "fird.bound.coefficient_values", side_effect=AssertionError("enumerated")
    ):
        with pytest.raises(ValueError, match=r"6 candidate points.*max_points=4"):
            bounds.plot_values(axes, fractional_bits=0, max_points=4)
    axes.scatter.assert_not_called()
    bounds.plot_values(axes, fractional_bits=0, whole=False, max_points=4)
    assert len(axes.scatter.call_args.args[0]) == 4


@pytest.mark.parametrize("max_points", [0, -1, True, 1.5])
def test_scatter_invalid_point_limit(max_points: object) -> None:
    with pytest.raises(ValueError, match="max_points"):
        Bound(lower=[0], upper=[1]).plot_values(
            Mock(), fractional_bits=2, max_points=max_points
        )


@pytest.mark.parametrize(
    "bounds",
    [Bound(lower=[0]), Bound(upper=[1]), Bound(lower=[np.nan], upper=[1])],
)
def test_scatter_requires_finite_endpoints(bounds: Bound) -> None:
    axes = Mock()
    with pytest.raises(ValueError, match="finite"):
        bounds.plot_values(axes, fractional_bits=2)
    axes.scatter.assert_not_called()


def test_scatter_scalar_bounds_and_empty_candidates() -> None:
    bounds = Bound(lower=0.26, upper=0.49)
    with pytest.raises(ValueError, match="num_coefficients"):
        bounds.plot_values(Mock(), fractional_bits=2)
    axes = Mock()
    bounds.plot_values(axes, fractional_bits=2, num_coefficients=2)
    x, y = axes.scatter.call_args.args
    assert len(x) == len(y) == 0


def test_scatter_complex_components_and_collection() -> None:
    bounds = ComplexBound(
        real=Bound(lower=[-0.5, 0.25], upper=[0.5, 0.5]),
        imag=Bound(lower=[0, 0.25], upper=[0, 0.5], even_symmetry=False),
    )
    fig = Figure()
    FigureCanvasAgg(fig)
    axes = fig.subplots(2)
    for component, ax in zip((bounds.real, bounds.imag), axes, strict=True):
        component.plot(ax, color="0.8")
        collection = component.plot_values(ax, fractional_bits=2, max_spt_terms=1)
        assert isinstance(collection, PathCollection)
        assert collection.get_offsets().shape[1] == 2
    np.testing.assert_array_equal(
        axes[1].collections[-1].get_offsets(),
        [[0, -0.5], [0, -0.25], [1, 0], [2, 0.25], [2, 0.5]],
    )
    fig.canvas.draw()
