"""Jaynes-Cummings model: atom-cavity coupling.

This example demonstrates Rabi oscillations in the Jaynes-Cummings model
with animated visualization of probability dynamics.
"""

import jax.numpy as jnp
import matplotlib.pyplot as plt
from matplotlib import animation

omega_a = 1.0
omega_c = 1.0
g = 0.1
max_photons = 20

dim = 2 * (max_photons + 1)


def build_jc_hamiltonian():
    """Build the Jaynes-Cummings Hamiltonian matrix.

    H = omega_a/2 sigma_z + omega_c a† a + g(a sigma_+ + a† sigma_-)
    """
    H = jnp.zeros((dim, dim), dtype=jnp.complex64)

    for n in range(max_photons + 1):
        idx_g_n = n
        idx_e_n = max_photons + 1 + n

        H = H.at[idx_e_n, idx_e_n].add(omega_a / 2)
        H = H.at[idx_g_n, idx_g_n].add(-omega_a / 2)

        H = H.at[idx_g_n, idx_g_n].add(omega_c * n)
        H = H.at[idx_e_n, idx_e_n].add(omega_c * n)

        if n > 0:
            idx_g_nm1 = n - 1
            idx_e_n = max_photons + 1 + n
            H = H.at[idx_e_n, idx_g_nm1].add(g * jnp.sqrt(n))

        if n < max_photons:
            idx_g_np1 = n + 1
            idx_e_n = max_photons + 1 + n
            H = H.at[idx_g_np1, idx_e_n].add(g * jnp.sqrt(n + 1))

    return H


H_jc = build_jc_hamiltonian()

psi0 = jnp.zeros(dim, dtype=jnp.complex64)
psi0 = psi0.at[max_photons + 1].set(1.0)

dt = 0.1
num_steps = 1000

psi = psi0
excited_prob = [1.0]
photon_number = [0.0]
times = [0.0]

print("Evolving Jaynes-Cummings system...")

psi_states = [psi0]

for step in range(1, num_steps + 1):
    psi = psi - 1j * dt * (H_jc @ psi)
    psi = psi / jnp.linalg.norm(psi)

    psi_states.append(psi)

    P_e = jnp.sum(jnp.abs(psi[max_photons + 1 :]) ** 2)
    excited_prob.append(float(P_e))

    n_avg = sum(
        n * (jnp.abs(psi[n]) ** 2 + jnp.abs(psi[max_photons + 1 + n]) ** 2)
        for n in range(max_photons + 1)
    )
    photon_number.append(float(n_avg))

    times.append(step * dt)

print(f"Generated {len(psi_states)} state snapshots")

# Theoretical Rabi frequency (for resonant case)
Omega_R = 2 * g  # For initial state |e,0>

# Create animated visualization
print("Creating animation...")
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8))

# Initialize plots
(line1,) = ax1.plot([], [], "b-", linewidth=2, label="Excited State Probability")
(line_theory,) = ax1.plot(
    times,
    jnp.cos(Omega_R * jnp.array(times) / 2) ** 2,
    "r--",
    alpha=0.5,
    linewidth=1.5,
    label="Theory: cos^2(Omega*t/2)",
)
ax1.set_xlim(0, times[-1])
ax1.set_ylim(-0.1, 1.1)
ax1.set_xlabel("Time (a.u.)")
ax1.set_ylabel("Excited State Probability")
ax1.legend()
ax1.set_title("Rabi Oscillations in Jaynes-Cummings Model")
ax1.grid(True, alpha=0.3)

(line2,) = ax2.plot([], [], "g-", linewidth=2)
ax2.set_xlim(0, times[-1])
ax2.set_ylim(-0.1, max(photon_number) * 1.1)
ax2.set_xlabel("Time (a.u.)")
ax2.set_ylabel("Average Photon Number")
ax2.set_title("Photon Number Evolution")
ax2.grid(True, alpha=0.3)

plt.tight_layout()


def init():
    line1.set_data([], [])
    line2.set_data([], [])
    return line1, line2


def animate(frame):
    line1.set_data(times[: frame + 1], excited_prob[: frame + 1])
    line2.set_data(times[: frame + 1], photon_number[: frame + 1])
    return line1, line2


anim = animation.FuncAnimation(
    fig, animate, init_func=init, frames=len(times), interval=20, blit=True
)

# Save animation
print("Saving animation...")
anim.save("jaynes_cummings.mp4", writer="ffmpeg", fps=30, dpi=150)
print("Animation saved to jaynes_cummings.mp4")

# Also save static plot
fig2, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8))

ax1.plot(times, excited_prob, label="Numerical", linewidth=2)
ax1.plot(
    times,
    jnp.cos(Omega_R * jnp.array(times) / 2) ** 2,
    "--",
    label=f"Theory: cos^2(Omega*t/2), Omega={Omega_R:.2f}",
    linewidth=2,
)
ax1.set_xlabel("Time (a.u.)")
ax1.set_ylabel("Excited State Probability")
ax1.legend()
ax1.set_title("Rabi Oscillations in Jaynes-Cummings Model")
ax1.grid(True, alpha=0.3)
ax1.set_ylim([-0.1, 1.1])

ax2.plot(times, photon_number, linewidth=2)
ax2.set_xlabel("Time (a.u.)")
ax2.set_ylabel("Average Photon Number")
ax2.set_title("Photon Number Evolution")
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("jaynes_cummings.png", dpi=150)

print(f"\nRabi frequency: Omega = {Omega_R:.4f}")
print(f"Oscillation period: T = {2 * jnp.pi / Omega_R:.2f}")

plt.show()
