"""Basic photon field operations."""

import jax.numpy as jnp

from schr.qed.field import PhotonField

n_modes = 1
frequencies = jnp.array([1.0])
max_photons = 5

field = PhotonField(n_modes=n_modes, frequencies=frequencies, max_photons=max_photons)

print(f"Field state shape: {field.state.shape}")
print("Initially in vacuum: |0⟩")

a_dag_0 = field.creation_operator(0)

state_flat = field.state.flatten()
state_1 = a_dag_0 @ state_flat

print("\nAfter a†|0⟩:")
print(f"  Norm: {jnp.linalg.norm(state_1):.4f}")

state_2 = a_dag_0 @ state_1
state_2 = state_2 / jnp.linalg.norm(state_2)

print("\nAfter a†|1⟩ (normalized):")
print(f"  Norm: {jnp.linalg.norm(state_2):.4f}")

a_0 = field.annihilation_operator(0)

test_state = a_0 @ (a_dag_0 @ state_flat)
overlap = jnp.abs(jnp.dot(test_state.conj(), state_flat))
print(f"\n⟨0|a a†|0⟩ = {overlap:.4f} (should be 1)")

comm_result = (a_0 @ a_dag_0 @ state_flat) - (a_dag_0 @ a_0 @ state_flat)
norm_comm = jnp.linalg.norm(comm_result - state_flat)
print(f"\n||[a, a†]|0⟩ - |0⟩|| = {norm_comm:.4f} (should be 0)")

n_0 = field.number_operator(0)

print("\nPhoton number expectation values:")
for state, label in [(state_flat, "|0⟩"), (state_1, "|1⟩"), (state_2, "|2⟩")]:
    state_norm = state / jnp.linalg.norm(state)
    n0_avg = jnp.real(state_norm.conj() @ n_0 @ state_norm)
    print(f"  {label}: ⟨n⟩ = {n0_avg:.4f}")

state_3 = a_dag_0 @ a_dag_0 @ a_dag_0 @ state_flat
state_3 = state_3 / jnp.linalg.norm(state_3)
n3_avg = jnp.real(state_3.conj() @ n_0 @ state_3)
print(f"  |3⟩: ⟨n⟩ = {n3_avg:.4f}")
