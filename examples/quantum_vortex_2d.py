"""2D quantum vortex state.

Demonstrates a quantum vortex in a harmonic trap with animation showing
the phase structure and vortex rotation.
"""

import jax.numpy as jnp
import matplotlib.pyplot as plt

from schr.qm.hamiltonian import ParticleInPotential
from schr.qm.solvers import SplitStepFourier
from schr.qm.wavefunction import normalize
from schr.utils.grid import create_grid_2d
from schr.utils.paths import get_output_path
from schr.utils.visualization import animate_wavefunction_2d

X, Y, dx, dy = create_grid_2d(-20, 20, 256, -20, 20, 256, dtype=jnp.float32)
r = jnp.sqrt(X**2 + Y**2)
theta = jnp.arctan2(Y, X)

m_vortex = 3
omega = 0.1


def potential(psi, t):
    return 0.5 * omega**2 * (X**2 + Y**2)


hamiltonian = ParticleInPotential(potential=potential, grid_shape=(256, 256), dx=dx)

sigma = 5.0
psi0 = r ** jnp.abs(m_vortex) * jnp.exp(-(r**2) / (2 * sigma**2)) * jnp.exp(1j * m_vortex * theta)
psi0 = normalize(psi0, dx)

solver = SplitStepFourier(hamiltonian)

dt = 0.2
num_steps = 200
save_every = 2

psi = psi0
psi_frames = [psi]
times = [0.0]

print(f"Evolving vortex with winding number m = {m_vortex}...")
for step in range(1, num_steps + 1):
    psi = solver.step(psi, (step - 1) * dt, dt)
    if step % save_every == 0:
        psi_frames.append(psi)
        times.append(step * dt)

print(f"Generated {len(psi_frames)} frames")

print("Creating probability density animation...")
anim_prob = animate_wavefunction_2d(
    X,
    Y,
    psi_frames,
    times,
    plot_type="probability",
    title=f"Quantum Vortex (m={m_vortex})",
    interval=50,
)

anim_prob.save(
    get_output_path("quantum_vortex_2d", "density.mp4"), writer="ffmpeg", fps=20, dpi=100
)
print("Density animation saved to quantum_vortex_2d/density.mp4")

print("Creating phase animation...")
anim_phase = animate_wavefunction_2d(
    X,
    Y,
    psi_frames,
    times,
    plot_type="phase",
    title=f"Quantum Vortex Phase (m={m_vortex})",
    interval=50,
)

anim_phase.save(get_output_path("quantum_vortex_2d", "phase.mp4"), writer="ffmpeg", fps=20, dpi=100)
print("Phase animation saved to quantum_vortex_2d/phase.mp4")

psi_final = psi_frames[-1]
psi_x = jnp.gradient(psi_final, axis=1) / dx
psi_y = jnp.gradient(psi_final, axis=0) / dy
Lz_expectation = jnp.sum(jnp.conj(psi_final) * (X * psi_y - Y * psi_x)).real * dx**2
print(f"\nFinal angular momentum <Lz> = {Lz_expectation:.2f}")
print(f"Expected value approximately {m_vortex} × (total norm)")

plt.show()
