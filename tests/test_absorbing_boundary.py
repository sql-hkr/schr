"""Unit tests for absorbing boundary conditions."""

import jax.numpy as jnp
import pytest

from schr.utils.absorbing_boundary import (
    complex_absorbing_potential,
    create_absorbing_boundary,
    exponential_absorbing_mask,
    mask_absorbing_potential,
    polynomial_absorbing_mask,
)


class TestPolynomialAbsorbingMask:
    """Test polynomial absorbing mask."""

    def test_1d_mask_shape(self):
        """Test 1D mask has correct shape."""
        x = jnp.linspace(-10, 10, 100)
        mask = polynomial_absorbing_mask(x, (-10, 10), width=2.0)
        assert mask.shape == x.shape

    def test_2d_mask_shape(self):
        """Test 2D mask has correct shape."""
        x = jnp.linspace(-5, 5, 50)
        y = jnp.linspace(-3, 3, 30)
        X, Y = jnp.meshgrid(x, y)
        mask = polynomial_absorbing_mask((X, Y), ((-5, 5), (-3, 3)), width=1.0)
        assert mask.shape == X.shape

    def test_mask_range(self):
        """Test mask values are in [0, 1]."""
        x = jnp.linspace(-10, 10, 100)
        mask = polynomial_absorbing_mask(x, (-10, 10), width=2.0, order=6)
        assert float(jnp.min(mask)) >= 0.0
        assert float(jnp.max(mask)) <= 1.0

    def test_interior_is_one(self):
        """Test interior region has mask value ~1."""
        x = jnp.linspace(-10, 10, 1000)
        mask = polynomial_absorbing_mask(x, (-10, 10), width=2.0)
        # Check center is close to 1
        center_idx = len(x) // 2
        assert float(mask[center_idx]) > 0.99

    def test_boundary_is_zero(self):
        """Test boundary region has mask value ~0."""
        x = jnp.linspace(-10, 10, 1000)
        mask = polynomial_absorbing_mask(x, (-10, 10), width=2.0, order=6)
        # Check edges are close to 0
        assert float(mask[0]) < 0.01
        assert float(mask[-1]) < 0.01

    def test_different_orders(self):
        """Test different polynomial orders."""
        x = jnp.linspace(-10, 10, 100)
        mask3 = polynomial_absorbing_mask(x, (-10, 10), width=2.0, order=3)
        mask6 = polynomial_absorbing_mask(x, (-10, 10), width=2.0, order=6)
        # Higher order should absorb more strongly (lower values at boundaries)
        # Use index 5 which is in the absorption region
        assert float(mask6[5]) < float(mask3[5])


class TestExponentialAbsorbingMask:
    """Test exponential absorbing mask."""

    def test_1d_mask_shape(self):
        """Test 1D mask has correct shape."""
        x = jnp.linspace(-10, 10, 100)
        mask = exponential_absorbing_mask(x, (-10, 10), width=2.0, strength=5.0)
        assert mask.shape == x.shape

    def test_mask_range(self):
        """Test mask values are in [0, 1]."""
        x = jnp.linspace(-10, 10, 100)
        mask = exponential_absorbing_mask(x, (-10, 10), width=2.0, strength=5.0)
        assert float(jnp.min(mask)) >= 0.0
        assert float(jnp.max(mask)) <= 1.0

    def test_stronger_absorption(self):
        """Test higher strength gives stronger absorption."""
        x = jnp.linspace(-10, 10, 100)
        mask_weak = exponential_absorbing_mask(x, (-10, 10), width=2.0, strength=3.0)
        mask_strong = exponential_absorbing_mask(x, (-10, 10), width=2.0, strength=10.0)
        # Stronger absorption should give lower values near boundary
        # Use index 5 which is in the absorption region
        assert float(mask_strong[5]) < float(mask_weak[5])


class TestComplexAbsorbingPotential:
    """Test complex absorbing potential."""

    def test_1d_cap_shape(self):
        """Test 1D CAP has correct shape."""
        x = jnp.linspace(-10, 10, 100)
        cap = complex_absorbing_potential(x, (-10, 10), width=2.0, strength=0.5)
        assert cap.shape == x.shape

    def test_cap_is_complex(self):
        """Test CAP is complex-valued."""
        x = jnp.linspace(-10, 10, 100)
        cap = complex_absorbing_potential(x, (-10, 10), width=2.0, strength=0.5)
        assert jnp.issubdtype(cap.dtype, jnp.complexfloating)

    def test_cap_is_imaginary(self):
        """Test CAP is purely imaginary."""
        x = jnp.linspace(-10, 10, 100)
        cap = complex_absorbing_potential(x, (-10, 10), width=2.0, strength=0.5)
        # Real part should be ~0
        assert float(jnp.max(jnp.abs(jnp.real(cap)))) < 1e-6

    def test_cap_is_negative_imaginary(self):
        """Test CAP imaginary part is negative (absorbing)."""
        x = jnp.linspace(-10, 10, 100)
        cap = complex_absorbing_potential(x, (-10, 10), width=2.0, strength=0.5)
        # Imaginary part should be <= 0
        assert float(jnp.max(jnp.imag(cap))) <= 0.0

    def test_interior_is_zero(self):
        """Test interior region has zero CAP."""
        x = jnp.linspace(-10, 10, 1000)
        cap = complex_absorbing_potential(x, (-10, 10), width=2.0, strength=0.5)
        center_idx = len(x) // 2
        assert float(jnp.abs(cap[center_idx])) < 1e-6


class TestMaskAbsorbingPotential:
    """Test real absorbing potential."""

    def test_1d_potential_shape(self):
        """Test 1D potential has correct shape."""
        x = jnp.linspace(-10, 10, 100)
        V = mask_absorbing_potential(x, (-10, 10), width=2.0, strength=100.0)
        assert V.shape == x.shape

    def test_potential_is_real(self):
        """Test potential is real-valued."""
        x = jnp.linspace(-10, 10, 100)
        V = mask_absorbing_potential(x, (-10, 10), width=2.0, strength=100.0)
        assert jnp.issubdtype(V.dtype, jnp.floating)

    def test_potential_is_positive(self):
        """Test potential is non-negative (absorbing)."""
        x = jnp.linspace(-10, 10, 100)
        V = mask_absorbing_potential(x, (-10, 10), width=2.0, strength=100.0)
        assert float(jnp.min(V)) >= 0.0

    def test_interior_is_zero(self):
        """Test interior region has zero potential."""
        x = jnp.linspace(-10, 10, 1000)
        V = mask_absorbing_potential(x, (-10, 10), width=2.0, strength=100.0)
        center_idx = len(x) // 2
        assert float(V[center_idx]) < 1e-6


class TestConvenienceAPI:
    """Test convenience API."""

    def test_polynomial_method(self):
        """Test polynomial method via convenience function."""
        x = jnp.linspace(-10, 10, 100)
        mask = create_absorbing_boundary(x, (-10, 10), 2.0, method="polynomial", order=4)
        assert mask.shape == x.shape
        assert jnp.issubdtype(mask.dtype, jnp.floating)

    def test_exponential_method(self):
        """Test exponential method via convenience function."""
        x = jnp.linspace(-10, 10, 100)
        mask = create_absorbing_boundary(x, (-10, 10), 2.0, method="exponential", strength=5.0)
        assert mask.shape == x.shape
        assert jnp.issubdtype(mask.dtype, jnp.floating)

    def test_cap_method(self):
        """Test CAP method via convenience function."""
        x = jnp.linspace(-10, 10, 100)
        cap = create_absorbing_boundary(x, (-10, 10), 2.0, method="cap", strength=0.5)
        assert cap.shape == x.shape
        assert jnp.issubdtype(cap.dtype, jnp.complexfloating)

    def test_mask_potential_method(self):
        """Test mask potential method via convenience function."""
        x = jnp.linspace(-10, 10, 100)
        V = create_absorbing_boundary(x, (-10, 10), 2.0, method="mask_potential", strength=100.0)
        assert V.shape == x.shape
        assert jnp.issubdtype(V.dtype, jnp.floating)

    def test_invalid_method(self):
        """Test invalid method raises error."""
        x = jnp.linspace(-10, 10, 100)
        with pytest.raises(ValueError, match="Unknown method"):
            create_absorbing_boundary(x, (-10, 10), 2.0, method="invalid")


class TestMultiDimensional:
    """Test multi-dimensional absorbing boundaries."""

    def test_2d_polynomial(self):
        """Test 2D polynomial mask."""
        x = jnp.linspace(-5, 5, 50)
        y = jnp.linspace(-3, 3, 30)
        X, Y = jnp.meshgrid(x, y)
        mask = polynomial_absorbing_mask((X, Y), ((-5, 5), (-3, 3)), 1.0, order=4)
        assert mask.shape == X.shape

    def test_2d_different_widths(self):
        """Test 2D with different widths per dimension."""
        x = jnp.linspace(-5, 5, 50)
        y = jnp.linspace(-3, 3, 30)
        X, Y = jnp.meshgrid(x, y)
        mask = polynomial_absorbing_mask(
            (X, Y),
            ((-5, 5), (-3, 3)),
            (1.0, 0.5),  # Different widths
            order=4,
        )
        assert mask.shape == X.shape

    def test_3d_polynomial(self):
        """Test 3D polynomial mask."""
        x = jnp.linspace(-2, 2, 20)
        y = jnp.linspace(-2, 2, 20)
        z = jnp.linspace(-2, 2, 20)
        X, Y, Z = jnp.meshgrid(x, y, z, indexing="ij")
        mask = polynomial_absorbing_mask((X, Y, Z), ((-2, 2), (-2, 2), (-2, 2)), 0.5, order=4)
        assert mask.shape == X.shape


class TestEdgeCases:
    """Test edge cases and error handling."""

    def test_dimension_mismatch_error(self):
        """Test error when dimensions don't match."""
        x = jnp.linspace(-10, 10, 100)
        with pytest.raises(ValueError, match="dimensions mismatch"):
            polynomial_absorbing_mask(x, ((-10, 10), (-5, 5)), 1.0)

    def test_width_dimension_mismatch_error(self):
        """Test error when width dimensions don't match."""
        x = jnp.linspace(-10, 10, 100)
        y = jnp.linspace(-5, 5, 50)
        X, Y = jnp.meshgrid(x, y)
        with pytest.raises(ValueError, match="Width dimensions"):
            polynomial_absorbing_mask((X, Y), ((-10, 10), (-5, 5)), (1.0, 0.5, 0.3))

    def test_very_narrow_width(self):
        """Test with very narrow absorption width."""
        x = jnp.linspace(-10, 10, 1000)
        mask = polynomial_absorbing_mask(x, (-10, 10), width=0.1, order=4)
        # Should still work, just very steep
        assert mask.shape == x.shape
        assert float(jnp.min(mask)) >= 0.0

    def test_very_wide_width(self):
        """Test with very wide absorption width."""
        x = jnp.linspace(-10, 10, 100)
        mask = polynomial_absorbing_mask(x, (-10, 10), width=10.0, order=4)
        # Should work but absorb strongly at boundaries
        assert mask.shape == x.shape
        # At boundaries (index 0 and -1), should be strongly absorbed (near 0)
        assert float(mask[0]) < 0.01
        assert float(mask[-1]) < 0.01
