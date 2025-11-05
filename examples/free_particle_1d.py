"""Free particle wavepacket evolution in 1D.

Demonstrates quantum dispersion of a Gaussian wavepacket with animations.
"""

import jax.numpy as jnp
import matplotlib.pyplot as plt
from tqdm import tqdm

from schr.qm.hamiltonian import ParticleInPotential
from schr.qm.solvers import SplitStepFourier
from schr.qm.wavefunction import gaussian_wavepacket, normalize
from schr.utils.grid import create_grid_1d
from schr.utils.paths import get_output_path
from schr.utils.visualization import animate_wavefunction

sigma0 = 2.0
p0 = 5.0
mass = 1.0
hbar = 1.0

x, dx = create_grid_1d(-50.0, 50.0, 2048, dtype=jnp.float32)


def potential(psi, t):
    return jnp.zeros_like(psi, dtype=jnp.float32)


hamiltonian = ParticleInPotential(
    potential=potential, grid_shape=(2048,), dx=dx, mass=mass, hbar=hbar
)

psi0 = gaussian_wavepacket(x, x0=0.0, p0=p0, sigma=sigma0)
psi0 = normalize(psi0, dx)

solver = SplitStepFourier(hamiltonian)

dt = 0.01
num_steps = 600
save_every = 10

psi = psi0
psi_frames = [psi]
times = [0.0]

print("Evolving free particle...")
for step in tqdm(range(1, num_steps + 1), desc="Time evolution", unit="step"):
    psi = solver.step(psi, (step - 1) * dt, dt)

    if step % save_every == 0:
        psi_frames.append(psi)
        times.append(step * dt)

print(f"Generated {len(psi_frames)} frames")

print("Creating animation...")
anim = animate_wavefunction(
    x,
    psi_frames,
    dt * save_every,
    title="Free Particle Wavepacket Dispersion",
    show_real_imag=False,
    show_probability=True,
    interval=50,
)

print("Saving animation...")
anim.save(get_output_path("free_particle_1d", "animation.mp4"), writer="ffmpeg", fps=20, dpi=150)
print("Animation saved to free_particle_1d/animation.mp4")

print("Creating width comparison plot...")


def theoretical_width(t):
    return sigma0 * jnp.sqrt(1 + (hbar * t / (2 * mass * sigma0**2)) ** 2)


numerical_widths = []
for psi_t in psi_frames:
    rho = jnp.abs(psi_t) ** 2
    x_mean = jnp.sum(x * rho) * dx
    x2_mean = jnp.sum(x**2 * rho) * dx
    width = jnp.sqrt(x2_mean - x_mean**2)
    numerical_widths.append(float(width))

fig, ax = plt.subplots(figsize=(10, 6))
ax.plot(times, numerical_widths, "o-", label="Numerical", markersize=3, linewidth=2)
ax.plot(
    times,
    [theoretical_width(t) for t in times],
    "--",
    label="Theoretical",
    linewidth=2,
)
ax.set_xlabel("Time (a.u.)")
ax.set_ylabel("Width $\\sigma(t)$ (a.u.)")
ax.legend()
ax.set_title("Wavepacket Width Evolution")
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(get_output_path("free_particle_1d", "width.png"), dpi=150)
print("Width plot saved to free_particle_1d/width.png")

print(f"\nFinal width: {numerical_widths[-1]:.3f} (numerical)")
print(f"Final width: {theoretical_width(times[-1]):.3f} (theoretical)")
plt.show()
