import os

import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm

from schr.qm.hamiltonian import ParticleInPotential
from schr.qm.solvers import SplitStepFourier
from schr.qm.wavefunction import gaussian_wavepacket, normalize
from schr.utils import visualization as viz
from schr.utils.absorbing_boundary import create_absorbing_boundary
from schr.utils.grid import create_grid_2d


def create_double_slit_potential(
    X: jnp.ndarray,
    Y: jnp.ndarray,
    slit_x: float = 0.0,
    slit_separation: float = 200.0,
    slit_width: float = 50.0,
    barrier_thickness: float = 10.0,
    barrier_height: float = 1e5,
) -> jnp.ndarray:
    r"""Create double-slit barrier: :math:`V(x,y) = V_0` in barrier, 0 elsewhere.

    Args:
        X: X-coordinate grid (nm).
        Y: Y-coordinate grid (nm).
        slit_x: Barrier x-position (nm).
        slit_separation: d, center-to-center (nm).
        slit_width: w, opening width (nm).
        barrier_thickness: Barrier thickness (nm).
        barrier_height: :math:`V_0` (a.u.).

    Returns:
        Potential :math:`V(x, y)` (a.u.).
    """
    barrier_mask = jnp.abs(X - slit_x) < barrier_thickness / 2
    upper_slit = jnp.abs(Y - slit_separation / 2) < slit_width / 2
    lower_slit = jnp.abs(Y + slit_separation / 2) < slit_width / 2
    slit_mask = upper_slit | lower_slit
    return jnp.where(barrier_mask & ~slit_mask, barrier_height, 0.0)


def run_double_slit(
    nx: int = 1024,
    ny: int = 1024,
    x_min: float = -600.0,
    x_max: float = 600.0,
    y_min: float = -600.0,
    y_max: float = 600.0,
    slit_x: float = 0.0,
    slit_separation: float = 200.0,
    slit_width: float = 50.0,
    barrier_thickness: float = 10.0,
    sigma: float = 100.0,
    x0: float = -200.0,
    y0: float = 0.0,
    kx0: float = 0.1,
    ky0: float = 0.0,
    dt: float = 2.5,
    num_steps: int = 2500,
    save_every: int = 20,
    mass: float = 1.0,
    hbar: float = 1.0,
    output_dir: str = "double_slit_output",
) -> None:
    r"""Run double-slit electron diffraction simulation.

    Args:
        nx: Number of x grid points.
        ny: Number of y grid points.
        x_min: Minimum x coordinate (nm).
        x_max: Maximum x coordinate (nm).
        y_min: Minimum y coordinate (nm).
        y_max: Maximum y coordinate (nm).
        slit_x: Barrier position (nm).
        slit_separation: d (nm).
        slit_width: w (nm).
        barrier_thickness: Barrier thickness (nm).
        sigma: Wavepacket width (nm).
        x0: Initial x position (nm).
        y0: Initial y position (nm).
        kx0: Momentum :math:`k_x` (1/a.u.).
        ky0: Momentum :math:`k_y` (1/a.u.).
        dt: Time step (a.u.).
        num_steps: Number of evolution steps.
        save_every: Save interval.
        mass: Particle mass (a.u.).
        hbar: Reduced Planck constant (a.u.).
        output_dir: Output directory.
    """
    E = hbar**2 * kx0**2 / (2 * mass)
    wavelength = 2 * np.pi / kx0

    print("Double-Slit Quantum Interference")
    print("=" * 50)
    print(f"Physics: E = {E:.4f} a.u. = {E * 27.211:.3f} eV")
    print(f"         λ = {wavelength:.1f} nm, d = {slit_separation:.0f} nm")
    print(f"Grid: {nx}×{ny}, Δx = {(x_max - x_min) / nx:.2f} nm")
    print(f"Time: Δt = {dt:.1f} a.u. = {dt * 0.0242:.2f} fs")
    print("=" * 50)

    X, Y, dx, dy = create_grid_2d(x_min, x_max, nx, y_min, y_max, ny, dtype=jnp.float32)

    V = create_double_slit_potential(X, Y, slit_x, slit_separation, slit_width, barrier_thickness)

    absorption_mask = create_absorbing_boundary(
        (X, Y),
        ((x_min, x_max), (y_min, y_max)),
        width=100.0,
        method="polynomial",
        order=6,
        dtype=jnp.float32,
    )

    psi0 = gaussian_wavepacket((X, Y), x0=(x0, y0), p0=(kx0, ky0), sigma=sigma)
    psi0 = psi0.astype(jnp.complex64)
    psi0 = normalize(psi0, dx)

    def potential(psi, t):
        return V

    hamiltonian = ParticleInPotential(
        potential=potential, grid_shape=(ny, nx), dx=dx, mass=mass, hbar=hbar
    )

    solver = SplitStepFourier(hamiltonian)

    print(f"Evolving {num_steps} steps...")
    psi = psi0
    psi_frames = [np.array(psi)]
    times = [0.0]

    for step in tqdm(range(1, num_steps + 1), desc="Time evolution", unit="step"):
        psi = solver.step(psi, (step - 1) * dt, dt)
        psi = psi * absorption_mask

        if step % save_every == 0:
            psi_frames.append(np.array(psi))
            times.append(step * dt)

    print(f"Complete. Saved {len(psi_frames)} frames.")

    os.makedirs(output_dir, exist_ok=True)

    # Create visualization with custom barrier rendering
    print("Creating animation...")

    anim = viz.animate_wavefunction_2d(
        X,
        Y,
        psi_frames,
        times,
        plot_type="probability",
    )

    plt.show()
    return anim  # Return to keep reference alive


if __name__ == "__main__":
    run_double_slit()
