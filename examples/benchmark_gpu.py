"""Benchmark CPU vs GPU performance."""

import time

import jax
import jax.numpy as jnp

from schr.qm.hamiltonian import ParticleInPotential
from schr.qm.solvers import SplitStepFourier
from schr.qm.wavefunction import gaussian_wavepacket
from schr.utils.grid import create_grid_2d


def benchmark(grid_size, device="cpu"):
    jax.config.update("jax_platform_name", device)

    X, Y, dx, dy = create_grid_2d(-50, 50, grid_size, -50, 50, grid_size)

    def potential(psi, t):
        return jnp.zeros_like(psi, dtype=jnp.float32)

    hamiltonian = ParticleInPotential(potential=potential, grid_shape=(grid_size, grid_size), dx=dx)

    psi0 = gaussian_wavepacket((X, Y), x0=(0, 0), p0=(1, 0), sigma=5.0)
    solver = SplitStepFourier(hamiltonian)

    psi = solver.step(psi0, 0.0, 0.01)
    jax.block_until_ready(psi)

    num_steps = 100
    start = time.time()

    psi = psi0
    for step in range(num_steps):
        psi = solver.step(psi, step * 0.01, 0.01)

    jax.block_until_ready(psi)
    elapsed = time.time() - start

    return elapsed, num_steps


grid_sizes = [256, 512, 1024]

print("GPU vs CPU Benchmark")
print("=" * 50)

for size in grid_sizes:
    print(f"\nGrid size: {size}×{size}")

    # CPU
    time_cpu, steps = benchmark(size, "cpu")
    print(f"  CPU: {time_cpu:.2f}s ({time_cpu / steps * 1000:.1f}ms/step)")

    # GPU (if available)
    try:
        time_gpu, steps = benchmark(size, "gpu")
        print(f"  GPU: {time_gpu:.2f}s ({time_gpu / steps * 1000:.1f}ms/step)")
        print(f"  Speedup: {time_cpu / time_gpu:.1f}×")
    except Exception:
        print("  GPU: Not available")
