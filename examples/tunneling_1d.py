"""Quantum tunneling through a rectangular barrier.

Demonstrates tunneling phenomenon with animated visualization showing
the wavepacket encountering and tunneling through a potential barrier.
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

V0 = 6.0
a = 2.0
x_barrier = 0.0

E = 5.0
k0 = float(jnp.sqrt(2 * E))

x, dx = create_grid_1d(-50.0, 50.0, 4096, dtype=jnp.float32)


def potential(psi, t):
    barrier = jnp.abs(x - x_barrier) < a / 2
    return jnp.where(barrier, V0, 0.0)


V = potential(None, 0.0)

hamiltonian = ParticleInPotential(potential=potential, grid_shape=(4096,), dx=dx)

psi0 = gaussian_wavepacket(x, x0=-25.0, p0=k0, sigma=5.0)
psi0 = normalize(psi0, dx)

solver = SplitStepFourier(hamiltonian)

dt = 0.01
num_steps = 1500
save_every = 50

psi = psi0
psi_frames = [psi]
times = [0.0]

print("Simulating tunneling...")
for step in tqdm(range(1, num_steps + 1), desc="Time evolution", unit="step"):
    psi = solver.step(psi, (step - 1) * dt, dt)

    if step % save_every == 0:
        psi_frames.append(psi)
        times.append(step * dt)

print(f"Generated {len(psi_frames)} frames")

print("Creating animation...")

barrier_left = x_barrier - a / 2
barrier_right = x_barrier + a / 2


def setup_barrier(fig, axes, x, psi0):
    """Add barrier visualization to animation."""
    if not isinstance(axes, list):
        axes = [axes]
    for ax in axes:
        ax.axvspan(barrier_left, barrier_right, alpha=0.15, color="red", label="Barrier")
        ax.legend(loc="upper right")
    return {}


anim = animate_wavefunction(
    x,
    psi_frames,
    dt * save_every,
    title="Quantum Tunneling Through Potential Barrier",
    show_real_imag=False,
    show_probability=True,
    interval=50,
    setup_callback=setup_barrier,
)

print("Saving animation...")
anim.save(get_output_path("tunneling_1d", "animation.mp4"), writer="ffmpeg", fps=20, dpi=150)
print("Animation saved to tunneling_1d/animation.mp4")

psi_final = psi_frames[-1]
rho_final = jnp.abs(psi_final) ** 2

transmitted = jnp.sum(rho_final[x > barrier_right + 5]) * dx
reflected = jnp.sum(rho_final[x < barrier_left - 5]) * dx

# Theoretical transmission coefficient
kappa = jnp.sqrt(2 * (V0 - E))
T_theory = 1 / (1 + V0**2 * jnp.sinh(kappa * a) ** 2 / (4 * E * (V0 - E)))

print("\nTransmission coefficient:")
print(f"  Numerical: {transmitted:.4f}")
print(f"  Theoretical: {T_theory:.4f}")
print("\nReflection coefficient:")
print(f"  Numerical: {reflected:.4f}")
print(f"  Theoretical: {1 - T_theory:.4f}")

plt.show()
