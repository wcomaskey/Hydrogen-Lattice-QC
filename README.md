# Hydrogen Lattice VQE/QITE Quantum Simulation

A comprehensive quantum simulation framework for studying 2D hydrogen lattices using Variational Quantum Eigensolver (VQE) and Quantum Imaginary Time Evolution (QITE) algorithms, optimized for the 8-qubit ring topology of the Advanced Quantum Testbed (AQT).

## Project Overview

This project implements quantum algorithms for simulating the Fermi-Hubbard model on a 2D hydrogen lattice, with specific optimizations for the [Advanced Quantum Testbed (AQT)](https://aqt.lbl.gov/) at Lawrence Berkeley National Laboratory — a superconducting transmon platform.

> **Note on the acronym:** AQT here refers to LBL's *Advanced Quantum Testbed*, not
> Alpine Quantum Technologies, a separate trapped-ion company. All hardware parameters
> below are transmon parameters.

### Scope relative to the research proposal

The associated proposal targets solutions of the **Dirac equation** in periodic systems,
including a gauge field $A_\mu$. This repository currently implements the
**non-relativistic Fermi-Hubbard model** only; the Dirac kinetic term, staggered mass,
and gauge-field coupling are not yet implemented. Results here should not be described as
relativistic.

### Key Features

- **Hubbard Hamiltonian Construction**: Flexible 2D lattice Hamiltonians with configurable parameters
- **Fermionic Transformations**: Both Jordan-Wigner and Bravyi-Kitaev mappings
- **Hardware-Efficient Ansätze**: Ring topology-optimized circuits requiring zero SWAP overhead
- **VQE Implementation**: Multiple optimizer support (COBYLA, SPSA, L-BFGS-B)
- **QITE Implementation**: Variational quantum imaginary time evolution
- **Error Mitigation**: Zero-noise extrapolation, symmetry verification, dynamical decoupling
- **Exact Diagonalization**: Classical benchmarking for validation
- **Publication-Quality Visualization**: Comprehensive plotting utilities

## Installation

### Requirements

- Python ≥ 3.10
- Qiskit SDK ≥ 2.0 (verified against 2.5.1)
- Qiskit Aer ≥ 0.15 (for noisy simulation with V2 primitives)
- NumPy, SciPy, Matplotlib ≥ 3.9

### Setup

```bash
# Clone the repository
git clone https://github.com/wcomaskey/Hydrogen-Lattice-QC.git
cd Hydrogen-Lattice-QC

# Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Install package in development mode
pip install -e .
```

## Quick Start

```python
from src import (
    create_hubbard_hamiltonian,
    create_hardware_efficient_ansatz,
    VQEEngine,
    ExactDiagonalization,
    plot_convergence
)

# Create Hubbard Hamiltonian for a 2x2 lattice.
# Note: qubits = 2 x sites (spin-up and spin-down per site), so 2x2 -> 8 qubits,
# which matches AQT's 8-qubit ring. A 2x4 lattice would require 16 qubits.
H = create_hubbard_hamiltonian(n_sites_x=2, n_sites_y=2, t=1.0, U=4.0)
hamiltonian = H.to_qubit_operator('jordan_wigner')

# Get exact solution for benchmarking
ed = ExactDiagonalization(hamiltonian)
exact = ed.solve()
print(f"Exact ground energy: {exact.ground_energy:.8f}")

# Create hardware-efficient ansatz for ring topology
ansatz = create_hardware_efficient_ansatz(n_qubits=8, n_layers=3)
circuit = ansatz.build()

# Run VQE
vqe = VQEEngine(hamiltonian, circuit)
result = vqe.run()
print(f"VQE energy: {result.optimal_energy:.8f}")
print(f"Error: {abs(result.optimal_energy - exact.ground_energy):.2e}")

# Visualize convergence
fig, ax = plot_convergence(
    result.convergence_history,
    exact_energy=exact.ground_energy,
    title="VQE Convergence for 2x2 Hubbard Model"
)
```

> ⚠️ **Known limitation — VQE does not reach the ground state.** For the 2×2 / U=4 system
> above, exact diagonalization gives **−3.418551** (in the N=2 particle sector), but the
> hardware-efficient ansatz converges to **−2.000000** — precisely the minimum of the
> **N=1** sector — for a residual error of ~41%. This is *not* an iteration-budget issue:
> the value is unchanged from `maxiter=500` to `maxiter=2000`, at 3 or 5 layers, and with
> vacuum, half-filling, Néel, or 2-particle initial states. The ansatz appears unable to
> reach the correct particle-number sector. This matches the critique already recorded in
> `Proposal/Circuit Ansatz vs References.md` ("Missing: number operator conservation",
> "Didn't account for particle number conservation"). Treat VQE numbers from this
> repository as unconverged pending a particle-number-preserving ansatz.

## Project Structure

```
Hydrogen-Lattice-QC/
├── src/
│   ├── __init__.py           # Package initialization
│   ├── hamiltonian.py        # Hubbard model + JW/BK transformations
│   ├── ansatz.py             # Hardware-efficient circuits
│   ├── vqe_engine.py         # VQE implementation
│   ├── qite_engine.py        # QITE implementation
│   ├── error_mitigation.py   # ZNE, symmetry, DD
│   ├── verification.py       # Exact diagonalization
│   └── visualization.py      # Plotting utilities
├── notebooks/
│   ├── 01_introduction.ipynb
│   ├── 02_hamiltonian_construction.ipynb
│   ├── 03_ansatz_design.ipynb
│   ├── 04_vqe_simulation.ipynb
│   ├── 05_qite_simulation.ipynb
│   ├── 06_error_mitigation.ipynb
│   └── 07_full_benchmark.ipynb
├── tests/
│   └── test_modules.py
├── docs/
│   └── references.md
├── requirements.txt
├── setup.py
└── README.md
```

## Physical Background

### Fermi-Hubbard Model

The Fermi-Hubbard Hamiltonian captures essential physics of strongly correlated electrons:

```
H = -t Σ_{<i,j>,σ} (c†_{iσ} c_{jσ} + h.c.) + U Σ_i n_{i↑} n_{i↓}
```

where:
- t: hopping integral (electron mobility)
- U: on-site Coulomb repulsion
- <i,j>: nearest-neighbor sites

### Recommended Parameters

For hydrogen lattices in the intermediate correlation regime:
- **t = 1.0 eV** (energy unit)
- **U/t = 4-8** (metal-insulator transition region)

## AQT Hardware Specifications

The circuits are optimized for AQT's superconducting transmon processor:

| Parameter | Value |
|-----------|-------|
| Qubits | 8 (ring topology); AQT provides 8–12 |
| T1, T2 | ~100 μs |
| Resonance frequency | 5.2–5.8 GHz |
| CZ fidelity | 99.0-99.5% |
| SX fidelity | 99.95% |
| CZ gate time | ~200 ns |
| SX (X90) gate time | ~20 ns |
| Three-state readout fidelity | >95% |

Source: `Proposal/ErrorMitigation.md`. Note that `AQTHardwareConfig` in
[`src/ansatz.py`](src/ansatz.py) uses the optimistic end of the CZ fidelity range
(99.5%); resource estimates are correspondingly optimistic.

## Error Mitigation Strategy

Three-pronged approach based on the research proposal:

1. **Zero-Noise Extrapolation (ZNE)**: Scale noise via identity insertion, extrapolate to zero
2. **Symmetry Verification**: Post-select on valid symmetry sectors
3. **Dynamical Decoupling**: XY4/CPMG sequences during idle periods

**Projected** improvement: 16.5% base error → 2.7-4% final error.

⚠️ These are *a priori* estimates from the error budget in `Proposal/ErrorMitigation.md`,
not measured results. No hardware run has been performed; all figures in this repository
come from statevector simulation or a synthetic Aer depolarizing model. Do not cite them
as experimental outcomes.

## Notebooks

1. **Introduction**: Physics background, algorithm overview
2. **Hamiltonian Construction**: Building Hubbard models, JW vs BK comparison
3. **Ansatz Design**: Ring-optimized circuits, resource analysis
4. **VQE Simulation**: Optimizer comparison, convergence analysis
5. **QITE Simulation**: Imaginary time evolution, VQE comparison
6. **Error Mitigation**: ZNE implementation, mitigation benchmarks
7. **Full Benchmark**: Comprehensive performance evaluation

## References

### Core Papers

1. Kandala et al., "Hardware-efficient variational quantum eigensolver for small molecules and quantum magnets", Nature 549, 242 (2017)
2. Motta et al., "Determining eigenstates and thermal states on a quantum computer using quantum imaginary time evolution", Nature Physics 16, 205 (2020)
3. Temme et al., "Error Mitigation for Short-Depth Quantum Circuits", Phys. Rev. Lett. 119, 180509 (2017)

### Hubbard Model

4. Lin & Hirsch, "Quantum lattice-gas model for hydrogen-bonded materials", Phys. Rev. B 35, 3359 (1987)
5. Motta et al., "Ground-State Properties of the Hydrogen Chain", Phys. Rev. X 10, 031058 (2020)

## Author

**William P. Comaskey**  
University of Nevada, Las Vegas  
Computational Materials Science

## License

MIT License - see LICENSE file for details.

## Acknowledgments

This project is part of the AQT User Research Proposal: "Quantum-Enhanced Circuit
Optimization for Dirac Equation Solutions in Periodic Systems: A Collaborative Approach
with AQT" (W. P. Comaskey, University of Nevada Las Vegas; Co-PI J. Mendoza Cortes,
Michigan State University; November 2024).
