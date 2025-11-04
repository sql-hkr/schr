"""Tests for core base classes."""

import jax.numpy as jnp
import pytest

from schr.core.base import Field, Hamiltonian, Solver


class MockHamiltonian(Hamiltonian):
    def apply(self, psi, t):
        return psi


class MockField(Field):
    def __init__(self):
        super().__init__()
        self._state = jnp.array([1.0 + 0j])

    def get_state(self):
        return self._state

    def set_state(self, state):
        self._state = state


class MockSolver(Solver):
    def step(self, psi, t, dt):
        return psi


def test_hamiltonian_initialization():
    H = MockHamiltonian()
    assert H.dtype == jnp.complex64  # Default is now complex64

    H = MockHamiltonian(dtype=jnp.complex128)
    assert H.dtype == jnp.complex128


def test_hamiltonian_apply():
    H = MockHamiltonian()
    psi = jnp.array([1.0 + 0j, 0.0 + 1.0j])
    result = H.apply(psi, 0.0)
    assert jnp.allclose(result, psi)


def test_hamiltonian_energy():
    H = MockHamiltonian()
    psi = jnp.array([1.0 + 0j, 0.0])
    energy = H.energy(psi, 0.0)
    assert abs(energy - 1.0) < 1e-10


def test_field_initialization():
    field = MockField()
    assert field.dtype == jnp.complex64  # Default is now complex64


def test_field_get_set_state():
    field = MockField()
    state = field.get_state()
    assert jnp.allclose(state, jnp.array([1.0 + 0j]))

    new_state = jnp.array([2.0 + 1j])
    field.set_state(new_state)
    assert jnp.allclose(field.get_state(), new_state)


def test_solver_initialization():
    H = MockHamiltonian()
    solver = MockSolver(H)
    assert solver.hamiltonian is H


def test_solver_step():
    H = MockHamiltonian()
    solver = MockSolver(H)
    psi = jnp.array([1.0 + 0j, 0.0])
    result = solver.step(psi, 0.0, 0.01)
    assert jnp.allclose(result, psi)


def test_solver_evolve():
    H = MockHamiltonian()
    solver = MockSolver(H)
    psi0 = jnp.array([1.0 + 0j, 0.0])

    psi_final = solver.evolve(psi0, (0.0, 1.0), dt=0.1)
    assert jnp.allclose(psi_final, psi0)


def test_solver_evolve_with_callback():
    """Test Solver evolve with callback."""
    H = MockHamiltonian()
    solver = MockSolver(H)
    psi0 = jnp.array([1.0 + 0j, 0.0])

    times = []

    def callback(psi, t):
        times.append(t)

    solver.evolve(psi0, (0.0, 1.0), dt=0.1, callback=callback)
    assert len(times) > 0


def test_solver_evolve_invalid_time_span():
    """Test Solver with invalid time span."""
    H = MockHamiltonian()
    solver = MockSolver(H)
    psi0 = jnp.array([1.0 + 0j, 0.0])

    with pytest.raises(ValueError, match="Invalid time span"):
        solver.evolve(psi0, (1.0, 0.0), dt=0.1)


def test_solver_evolve_invalid_dt():
    """Test Solver with invalid dt."""
    H = MockHamiltonian()
    solver = MockSolver(H)
    psi0 = jnp.array([1.0 + 0j, 0.0])

    with pytest.raises(ValueError, match="Time step dt must be positive"):
        solver.evolve(psi0, (0.0, 1.0), dt=-0.1)
