"""Jaynes-Cummings model: atom-cavity coupling with Rabi oscillations."""

import jax.numpy as jnp
import matplotlib.pyplot as plt
from scipy.linalg import expm

from schr.utils.paths import get_output_path

omega_a = 1.0
omega_c = 1.0
g = 0.1
max_photons = 20
dim = 2 * (max_photons + 1)


def build_jc_hamiltonian():
    """Build Jaynes-Cummings Hamiltonian"""
    H = jnp.zeros((dim, dim), dtype=jnp.complex64)

    for n in range(max_photons + 1):
        idx_g_n = n
        idx_e_n = max_photons + 1 + n

        H = H.at[idx_e_n, idx_e_n].add(omega_a / 2)
        H = H.at[idx_g_n, idx_g_n].add(-omega_a / 2)
        H = H.at[idx_g_n, idx_g_n].add(omega_c * n)
        H = H.at[idx_e_n, idx_e_n].add(omega_c * n)

        if n > 0:
            idx_e_nm1 = max_photons + 1 + (n - 1)
            H = H.at[idx_e_nm1, idx_g_n].add(g * jnp.sqrt(n))
            H = H.at[idx_g_n, idx_e_nm1].add(g * jnp.sqrt(n))

    return H


H_jc = build_jc_hamiltonian()

psi0 = jnp.zeros(dim, dtype=jnp.complex64)
psi0 = psi0.at[max_photons + 1].set(1.0)

dt = 0.1
num_steps = 1000

# Compute time evolution operator using matrix exponential
# U(dt) = exp(-i H dt)
U_dt = expm(-1j * dt * H_jc)

psi = psi0
excited_prob = [1.0]
photon_number = [0.0]
times = [0.0]

print("Evolving Jaynes-Cummings system...")

psi_states = [psi0]

for step in range(1, num_steps + 1):
    # Exact unitary evolution
    psi = U_dt @ psi

    psi_states.append(psi)

    P_e = jnp.sum(jnp.abs(psi[max_photons + 1 :]) ** 2)
    excited_prob.append(float(P_e))

    n_avg = sum(
        n * (jnp.abs(psi[n]) ** 2 + jnp.abs(psi[max_photons + 1 + n]) ** 2)
        for n in range(max_photons + 1)
    )
    photon_number.append(float(n_avg))

    times.append(step * dt)

Omega_R = 2 * g
theory_excited = jnp.cos(Omega_R * jnp.array(times) / 2) ** 2
max_error = jnp.max(jnp.abs(jnp.array(excited_prob) - theory_excited))

energies = [float(jnp.real(jnp.conj(psi) @ H_jc @ psi)) for psi in psi_states]
energy_drift = max(energies) - min(energies)

print(f"Rabi oscillations: Omega_R = {Omega_R:.4f}, Period = {2 * jnp.pi / Omega_R:.2f}")
print(f"Max error from theory: {max_error:.6f}")
print(f"Energy drift: {energy_drift:.2e} (relative: {energy_drift / abs(energies[0]):.2e})")

fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(10, 12))

ax1.plot(times, excited_prob, "b-", label="Numerical", linewidth=2)
ax1.plot(
    times, theory_excited, "r--", label=r"Theory: $\cos^2(\Omega_R t/2)$", linewidth=2, alpha=0.7
)
ax1.set_xlabel("Time (a.u.)")
ax1.set_ylabel("Excited State Probability")
ax1.legend()
ax1.set_title("Rabi Oscillations")
ax1.grid(True, alpha=0.3)
ax1.set_ylim([-0.05, 1.05])

ax2.plot(times, photon_number, "g-", linewidth=2)
ax2.set_xlabel("Time (a.u.)")
ax2.set_ylabel("Average Photon Number ⟨n⟩")
ax2.set_title("Photon Number Evolution")
ax2.grid(True, alpha=0.3)

ax3.plot(times, energies, "purple", linewidth=2)
ax3.set_xlabel("Time (a.u.)")
ax3.set_ylabel("Total Energy (a.u.)")
ax3.set_title(f"Energy Conservation (drift = {energy_drift:.2e})")
ax3.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(get_output_path("jaynes_cummings", "jaynes_cummings.png"), dpi=150, bbox_inches="tight")
print("Figure saved to jaynes_cummings/jaynes_cummings.png")

norms = [jnp.linalg.norm(psi) for psi in psi_states]
norm_drift = max(norms) - min(norms)

if max_error < 0.01 and energy_drift / abs(energies[0]) < 0.01 and norm_drift < 1e-4:
    print("✓ All verification checks passed")
else:
    print("⚠ Some checks failed:")
    if max_error >= 0.01:
        print(f"  - Theory error: {max_error:.6f}")
    if energy_drift / abs(energies[0]) >= 0.01:
        print(f"  - Energy drift: {energy_drift / abs(energies[0]):.2e}")
    if norm_drift >= 1e-4:
        print(f"  - Norm drift: {norm_drift:.2e}")

plt.show()
