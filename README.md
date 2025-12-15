# Hydrogen Lattice VQE/QITE Quantum Simulation

A comprehensive quantum simulation framework for studying 2D hydrogen lattices using Variational Quantum Eigensolver (VQE) and Quantum Imaginary Time Evolution (QITE) algorithms, optimized for AQT's 8-qubit ring topology hardware.

## Project Overview

This project implements quantum algorithms for simulating the Fermi-Hubbard model on a 2D hydrogen lattice, with specific optimizations for Alpine Quantum Technologies (AQT) trapped-ion quantum hardware.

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
- Qiskit SDK ≥ 2.0 (tested with 2.2.3)
- Qiskit Aer ≥ 0.15 (for noisy simulation with V2 primitives)
- NumPy, SciPy, Matplotlib

### Setup

```bash
# Clone the repository
git clone https://github.com/yourusername/hydrogen_lattice_vqe.git
cd hydrogen_lattice_vqe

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

# Create Hubbard Hamiltonian for 2x4 lattice
H = create_hubbard_hamiltonian(n_sites_x=2, n_sites_y=4, t=1.0, U=4.0)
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
    title="VQE Convergence for 2x4 Hubbard Model"
)
```

## Project Structure

```
hydrogen_lattice_vqe/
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

The circuits are optimized for AQT's trapped-ion quantum processor:

| Parameter | Value |
|-----------|-------|
| Qubits | 8 (ring topology) |
| T1, T2 | ~100 μs |
| CZ fidelity | 99.0-99.5% |
| SX fidelity | 99.95% |
| CZ gate time | ~200 ns |

## Error Mitigation Strategy

Three-pronged approach based on the research proposal:

1. **Zero-Noise Extrapolation (ZNE)**: Scale noise via identity insertion, extrapolate to zero
2. **Symmetry Verification**: Post-select on valid symmetry sectors
3. **Dynamical Decoupling**: XY4/CPMG sequences during idle periods

Expected improvement: 16.5% base error → 2.7-4% final error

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

4. Lin & Hirsch, "Two-dimensional Hubbard model", Phys. Rev. B 35, 3359 (1987)
5. Motta et al., "Ground-State Properties of the Hydrogen Chain", Phys. Rev. X 10, 031058 (2020)

## Author

**William P. Comaskey**  
University of Nevada, Las Vegas  
Computational Materials Science

## License

MIT License - see LICENSE file for details.

## Acknowledgments

This project is part of the AQT User Research Proposal: "Quantum-Enhanced Circuit Optimization for Simulating Hydrogen Lattices."
