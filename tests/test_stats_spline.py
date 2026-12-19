"""The natural cubic spline basis: contains x, is linear beyond the boundary knots, zero curvature terms below them."""

import numpy as np

from analytics_cup.stats import natural_spline_basis

KNOTS = [2.0, 6.0, 10.0, 15.0]


def test_first_column_is_x_and_shape() -> None:
    x = np.linspace(0, 20, 41)
    b = natural_spline_basis(x, KNOTS)
    assert b.shape == (41, 3)
    np.testing.assert_allclose(b[:, 0], x)


def test_linear_beyond_last_knot_and_zero_below_first() -> None:
    hi = np.linspace(16, 30, 15)
    b = natural_spline_basis(hi, KNOTS)
    np.testing.assert_allclose(np.diff(b, n=2, axis=0), 0.0, atol=1e-9)
    lo = np.linspace(-5, 2, 8)
    np.testing.assert_allclose(natural_spline_basis(lo, KNOTS)[:, 1:], 0.0, atol=1e-12)


def test_curved_between_knots() -> None:
    mid = np.linspace(3, 14, 12)
    assert np.abs(np.diff(natural_spline_basis(mid, KNOTS)[:, 1:], n=2, axis=0)).max() > 1e-6
