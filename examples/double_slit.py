"""Double-slit quantum interference experiment.

Demonstrates wave-particle duality through quantum interference of a wavepacket
passing through two slits. All physical quantities are in atomic units (a.u.).
"""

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
from schr.utils.paths import get_output_path


def create_double_slit_potential(
    X: jnp.ndarray,
    Y: jnp.ndarray,
    slit_x: float = 0.0,
    slit_separation: float = 3780.0,
    slit_width: float = 567.0,
    barrier_thickness: float = 189.0,
    barrier_height: float = 1e5,
) -> jnp.ndarray:
    r"""Create double-slit barrier: :math:`V(x,y) = V_0` in barrier, 0 elsewhere.

    Default parameters correspond to realistic electron diffraction experiment:
    - Slit separation d ≈ 200 nm (3780 a.u.)
    - Slit width w ≈ 30 nm (567 a.u.), giving d/w ≈ 6.7
    - Barrier thickness ≈ 10 nm (189 a.u.)

    Note: 1 a.u. (Bohr radius) = 0.0529177 nm

    Args:
        X: X-coordinate grid (a.u.).
        Y: Y-coordinate grid (a.u.).
        slit_x: Barrier x-position (a.u.).
        slit_separation: d, center-to-center (a.u.).
        slit_width: w, opening width (a.u.).
        barrier_thickness: Barrier thickness (a.u.).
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
    x_min: float = -10000.0,
    x_max: float = 20000.0,
    y_min: float = -15000.0,
    y_max: float = 15000.0,
    slit_x: float = 0.0,
    slit_separation: float = 3780.0,
    slit_width: float = 567.0,
    barrier_thickness: float = 189.0,
    sigma: float = 1890.0,
    x0: float = -3780.0,
    y0: float = 0.0,
    kx0: float = 0.05,
    ky0: float = 0.0,
    dt: float = 100.0,
    num_steps: int = 5000,
    save_every: int = 100,
    mass: float = 1.0,
    hbar: float = 1.0,
    filename: str | None = None,
) -> None:
    r"""Run double-slit electron diffraction simulation.

    Args:
        nx: Number of x grid points.
        ny: Number of y grid points.
        x_min: Minimum x coordinate (a.u.).
        x_max: Maximum x coordinate (a.u.).
        y_min: Minimum y coordinate (a.u.).
        y_max: Maximum y coordinate (a.u.).
        slit_x: Barrier position (a.u.).
        slit_separation: d (a.u.).
        slit_width: w (a.u.).
        barrier_thickness: Barrier thickness (a.u.).
        sigma: Wavepacket width (a.u.).
        x0: Initial x position (a.u.).
        y0: Initial y position (a.u.).
        kx0: Momentum :math:`k_x` (1/a.u.).
        ky0: Momentum :math:`k_y` (1/a.u.).
        dt: Time step (a.u.).
        num_steps: Number of evolution steps.
        save_every: Save interval.
        mass: Particle mass (a.u.).
        hbar: Reduced Planck constant (a.u.).
        filename: Output filename for animation.
    """
    E = hbar**2 * kx0**2 / (2 * mass)
    wavelength = 2 * np.pi / kx0

    X, Y, dx, dy = create_grid_2d(x_min, x_max, nx, y_min, y_max, ny, dtype=jnp.float32)

    V = create_double_slit_potential(X, Y, slit_x, slit_separation, slit_width, barrier_thickness)

    absorption_mask = create_absorbing_boundary(
        (X, Y),
        ((x_min, x_max), (y_min, y_max)),
        width=1890.0,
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

    # Create visualization with custom barrier rendering
    print("Creating animation...")

    anim = viz.animate_wavefunction_2d(
        X,
        Y,
        psi_frames,
        times,
        plot_type="probability",
        title="Double-Slit",
    )

    if filename:
        print(f"Saving animation to {filename}...")
        anim.save(get_output_path("double_slit", filename), fps=30)
    else:
        plt.show()

    return anim  # Return to keep reference alive


if __name__ == "__main__":
    run_double_slit(filename="double_slit.mp4")
