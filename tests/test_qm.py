"""Tests for quantum mechanics solvers and Hamiltonians."""

import jax.numpy as jnp

from schr.qm.hamiltonian import FreeParticle, HarmonicOscillator, ParticleInPotential
from schr.qm.solvers import RungeKutta4, SplitStepFourier, compute_energy, compute_norm
from schr.qm.wavefunction import gaussian_wavepacket, normalize
from schr.utils.grid import create_grid_1d, create_grid_2d


def test_free_particle_hamiltonian_1d():
    x, dx = create_grid_1d(-10, 10, 256)
    H = FreeParticle(grid_shape=(256,), dx=dx)

    p0 = 2.0
    sigma = 2.0
    psi = gaussian_wavepacket(x, x0=0.0, p0=p0, sigma=sigma)
    psi = normalize(psi, dx)

    expected_energy = (p0**2 + 1 / (4 * sigma**2)) / 2
    actual_energy = H.energy(psi, 0.0)

    assert abs(actual_energy - expected_energy) < 0.05


def test_gaussian_wavepacket_1d():
    x, dx = create_grid_1d(-10, 10, 256)
    psi = gaussian_wavepacket(x, x0=0.0, p0=0.0, sigma=1.0)
    psi = normalize(psi, dx)

    norm = jnp.sqrt(jnp.sum(jnp.abs(psi) ** 2) * dx)
    assert abs(norm - 1.0) < 1e-6


def test_gaussian_wavepacket_2d():
    X, Y, dx, dy = create_grid_2d(-5, 5, 64, -5, 5, 64)
    psi = gaussian_wavepacket((X, Y), x0=(0, 0), p0=(0, 0), sigma=1.0)
    psi = normalize(psi, dx)

    norm = jnp.sqrt(jnp.sum(jnp.abs(psi) ** 2) * dx * dy)
    assert abs(norm - 1.0) < 1e-6


def test_split_step_fourier_norm_conservation():
    x, dx = create_grid_1d(-10, 10, 256)

    H = FreeParticle(grid_shape=(256,), dx=dx)

    psi0 = gaussian_wavepacket(x, x0=0.0, p0=2.0, sigma=1.0)
    psi0 = normalize(psi0, dx)

    solver = SplitStepFourier(H)

    psi = psi0
    dt = 0.01
    for _ in range(100):
        psi = solver.step(psi, 0.0, dt)

    norm_initial = compute_norm(psi0, dx)
    norm_final = compute_norm(psi, dx)
    assert abs(norm_final - norm_initial) < 5e-6


def test_split_step_fourier_energy_conservation():
    x, dx = create_grid_1d(-20, 20, 512)

    H = FreeParticle(grid_shape=(512,), dx=dx)

    psi0 = gaussian_wavepacket(x, x0=0.0, p0=2.0, sigma=1.0)
    psi0 = normalize(psi0, dx)

    solver = SplitStepFourier(H)

    psi = psi0
    dt = 0.005
    E_initial = compute_energy(psi0, H, 0.0, dx)

    for _ in range(100):
        psi = solver.step(psi, 0.0, dt)

    E_final = compute_energy(psi, H, 0.0, dx)

    # Energy should be conserved (allow small numerical error)
    assert abs(E_final - E_initial) / abs(E_initial) < 0.01


def test_runge_kutta4_norm_conservation():
    """Test that RK4 conserves norm."""
    x, dx = create_grid_1d(-10, 10, 128)

    # Create free particle Hamiltonian
    H = FreeParticle(grid_shape=(128,), dx=dx)

    # Create initial state
    psi0 = gaussian_wavepacket(x, x0=0.0, p0=1.0, sigma=1.0)
    psi0 = normalize(psi0, dx)

    # Create solver
    solver = RungeKutta4(H)

    # Evolve
    psi = psi0
    dt = 0.01
    for _ in range(50):
        psi = solver.step(psi, 0.0, dt)

    # Check norm conservation
    norm_initial = compute_norm(psi0, dx)
    norm_final = compute_norm(psi, dx)
    assert abs(norm_final - norm_initial) < 1e-5


def test_harmonic_oscillator_ground_state():
    """Test harmonic oscillator with ground state."""
    # Create grid
    x, dx = create_grid_1d(-10, 10, 256)

    # Harmonic oscillator parameters
    omega = 1.0

    # Create Hamiltonian
    H = HarmonicOscillator(omega=omega, grid_shape=(256,), dx=dx, grid_coords=x, mass=1.0, hbar=1.0)

    # Ground state of harmonic oscillator: ψ₀(x) = (mω/πℏ)^(1/4) exp(-mωx²/2ℏ)
    # With m=1, ℏ=1, ω=1: ψ₀(x) = π^(-1/4) exp(-x²/2)
    psi0 = jnp.pi ** (-0.25) * jnp.exp(-(x**2) / 2)
    psi0 = normalize(psi0, dx)

    # Energy should be ℏω/2 = 0.5
    E = compute_energy(psi0, H, 0.0, dx)
    assert abs(E - 0.5) < 0.01


def test_particle_in_potential_with_barrier():
    """Test particle encountering a potential barrier."""
    x, dx = create_grid_1d(-10, 10, 512)

    # Create barrier potential
    def barrier_potential(psi, t):
        V = jnp.where((x > -0.5) & (x < 0.5), 10.0, 0.0)
        return V

    H = ParticleInPotential(potential=barrier_potential, grid_shape=(512,), dx=dx)

    # Create wave packet approaching barrier from left
    psi0 = gaussian_wavepacket(x, x0=-5.0, p0=2.0, sigma=1.0)
    psi0 = normalize(psi0, dx)

    # Evolve
    solver = SplitStepFourier(H)
    psi = psi0
    dt = 0.01

    for _ in range(200):
        psi = solver.step(psi, 0.0, dt)

    # Check norm conservation
    norm_final = compute_norm(psi, dx)
    assert abs(norm_final - 1.0) < 1e-5


def test_solver_2d():
    """Test 2D solver."""
    X, Y, dx, dy = create_grid_2d(-5, 5, 64, -5, 5, 64)

    # Create free particle Hamiltonian
    H = FreeParticle(grid_shape=(64, 64), dx=dx)

    # Create initial state
    psi0 = gaussian_wavepacket((X, Y), x0=(0, 0), p0=(1, 1), sigma=1.0)
    psi0 = normalize(psi0, dx)

    # Create solver
    solver = SplitStepFourier(H)

    # Evolve
    psi = solver.step(psi0, 0.0, 0.01)

    # Check norm conservation
    norm_initial = compute_norm(psi0, dx)
    norm_final = compute_norm(psi, dx)
    assert abs(norm_final - norm_initial) < 1e-6


def test_compute_norm():
    """Test norm computation."""
    x, dx = create_grid_1d(-5, 5, 128)
    psi = jnp.exp(-(x**2))
    psi = psi / jnp.sqrt(jnp.sum(jnp.abs(psi) ** 2) * dx)

    norm = compute_norm(psi, dx)
    assert abs(norm - 1.0) < 1e-6


def test_compute_energy():
    """Test energy computation."""
    x, dx = create_grid_1d(-10, 10, 256)
    H = FreeParticle(grid_shape=(256,), dx=dx)

    # Use Gaussian wave packet for better FFT accuracy
    p0 = 2.0
    sigma = 2.0
    psi = gaussian_wavepacket(x, x0=0.0, p0=p0, sigma=sigma)
    psi = normalize(psi, dx)

    E = compute_energy(psi, H, 0.0, dx)
    expected = (p0**2 + 1 / (4 * sigma**2)) / 2  # ⟨p²⟩/(2m)
    assert abs(E - expected) < 0.05
