"""
Hydrogen Lattice VQE/QITE Quantum Simulation Package

A comprehensive quantum simulation framework for studying 2D hydrogen lattices
using Variational Quantum Eigensolver (VQE) and Quantum Imaginary Time Evolution (QITE)
algorithms, optimized for the 8-qubit ring topology of LBL's Advanced Quantum Testbed
(AQT, https://aqt.lbl.gov/) -- a superconducting transmon platform.

Scope note: the associated research proposal targets Dirac-equation solutions in
periodic systems; this package currently implements the non-relativistic Fermi-Hubbard
model only.

Modules:
    hamiltonian: Hubbard model construction and fermionic transformations
    ansatz: Hardware-efficient variational circuits for ring topology
    vqe_engine: VQE algorithm implementation with V2 primitives
    qite_engine: QITE/VarQITE implementation
    error_mitigation: ZNE, symmetry verification, dynamical decoupling
    verification: Exact diagonalization and benchmarking
    visualization: Plotting and analysis utilities

Author: William P. Comaskey
Institution: University of Nevada, Las Vegas
Project: AQT User Research Proposal - "Quantum-Enhanced Circuit Optimization for
         Dirac Equation Solutions in Periodic Systems" (November 2024)
"""

__version__ = "0.1.0"
__author__ = "William P. Comaskey"

from .hamiltonian import (
    HubbardHamiltonian,
    create_hubbard_hamiltonian,
    jordan_wigner_transform,
    bravyi_kitaev_transform,
)
from .ansatz import (
    RingAnsatz,
    HVAAnsatz,
    create_hardware_efficient_ansatz,
    create_hva_ansatz,
)
from .vqe_engine import VQEEngine, VQEResult
from .qite_engine import QITEEngine, QITEResult
from .error_mitigation import (
    ZeroNoiseExtrapolator,
    SymmetryVerifier,
    DynamicalDecoupler,
    ErrorMitigationPipeline,
)
from .verification import ExactDiagonalization, BenchmarkSuite
from .visualization import (
    plot_convergence,
    plot_energy_landscape,
    plot_error_mitigation_comparison,
    plot_circuit_analysis,
)

__all__ = [
    # Hamiltonian
    "HubbardHamiltonian",
    "create_hubbard_hamiltonian",
    "jordan_wigner_transform",
    "bravyi_kitaev_transform",
    # Ansatz
    "RingAnsatz",
    "HVAAnsatz", 
    "create_hardware_efficient_ansatz",
    "create_hva_ansatz",
    # Engines
    "VQEEngine",
    "VQEResult",
    "QITEEngine",
    "QITEResult",
    # Error Mitigation
    "ZeroNoiseExtrapolator",
    "SymmetryVerifier",
    "DynamicalDecoupler",
    "ErrorMitigationPipeline",
    # Verification
    "ExactDiagonalization",
    "BenchmarkSuite",
    # Visualization
    "plot_convergence",
    "plot_energy_landscape",
    "plot_error_mitigation_comparison",
    "plot_circuit_analysis",
]
