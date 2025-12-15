"""
Verification Module

Provides exact classical solutions for benchmarking quantum results:
- Exact diagonalization of Hubbard Hamiltonians
- Comparison metrics (energy error, fidelity)
- Statistical analysis of VQE/QITE performance

These tools are essential for validating quantum simulation results
against known classical solutions.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Any, Union
import numpy as np
from scipy.sparse import csr_matrix, eye as sparse_eye
from scipy.sparse.linalg import eigsh, LinearOperator
from scipy.linalg import eigh
import time
import warnings

from qiskit.quantum_info import SparsePauliOp, Statevector


@dataclass
class ExactSolution:
    """Container for exact diagonalization results.
    
    Attributes:
        ground_energy: Ground state energy
        ground_state: Ground state wavefunction
        excited_energies: List of excited state energies
        excited_states: List of excited state wavefunctions
        gap: Energy gap to first excited state
        computation_time: Time for diagonalization
        n_qubits: Number of qubits in system
    """
    
    ground_energy: float
    ground_state: np.ndarray
    excited_energies: List[float] = field(default_factory=list)
    excited_states: List[np.ndarray] = field(default_factory=list)
    gap: float = 0.0
    computation_time: float = 0.0
    n_qubits: int = 0
    
    def __str__(self) -> str:
        return (
            f"Exact Solution:\n"
            f"  Ground Energy: {self.ground_energy:.10f}\n"
            f"  Energy Gap: {self.gap:.6f}\n"
            f"  Computation Time: {self.computation_time:.2f} s\n"
            f"  System Size: {self.n_qubits} qubits"
        )
    
    def to_dict(self) -> Dict:
        """Convert to dictionary (without wavefunctions)."""
        return {
            'ground_energy': float(self.ground_energy),
            'excited_energies': [float(e) for e in self.excited_energies],
            'gap': float(self.gap),
            'computation_time': self.computation_time,
            'n_qubits': self.n_qubits,
        }


class ExactDiagonalization:
    """Exact diagonalization solver for quantum Hamiltonians.
    
    Uses scipy's sparse eigensolvers for efficiency on moderately
    sized systems (up to ~16 qubits with careful memory management).
    
    WARNING: Dense matrix conversion is only used for systems <= 12 qubits.
    For larger systems, sparse methods are used exclusively.
    
    Example:
        >>> from src.hamiltonian import create_hubbard_hamiltonian
        >>> H = create_hubbard_hamiltonian(2, 4, t=1.0, U=4.0)
        >>> hamiltonian = H.to_qubit_operator('jordan_wigner')
        >>> 
        >>> ed = ExactDiagonalization(hamiltonian)
        >>> solution = ed.solve()
        >>> print(f"Ground energy: {solution.ground_energy}")
    """
    
    # Maximum qubits for dense matrix operations (2^12 = 4096 dim, ~270 MB)
    MAX_DENSE_QUBITS = 12
    # Maximum qubits we'll attempt at all (2^20 = 1M dim)
    MAX_QUBITS = 20
    
    def __init__(
        self,
        hamiltonian: Union[SparsePauliOp, np.ndarray],
        n_excited: int = 5
    ):
        """Initialize exact diagonalization solver.
        
        Args:
            hamiltonian: Hamiltonian as SparsePauliOp or matrix
            n_excited: Number of excited states to compute
        """
        if isinstance(hamiltonian, SparsePauliOp):
            self.hamiltonian = hamiltonian
            self.n_qubits = hamiltonian.num_qubits
            
            # Check size limits
            if self.n_qubits > self.MAX_QUBITS:
                raise ValueError(
                    f"System too large: {self.n_qubits} qubits. "
                    f"Maximum supported is {self.MAX_QUBITS} qubits."
                )
            
            # Only convert to dense matrix for small systems
            if self.n_qubits <= self.MAX_DENSE_QUBITS:
                self.H_matrix = hamiltonian.to_matrix()
                self.H_sparse = None
            else:
                # Keep sparse representation for large systems
                self.H_matrix = None
                self.H_sparse = self._to_sparse_matrix(hamiltonian)
                warnings.warn(
                    f"System has {self.n_qubits} qubits (dim={2**self.n_qubits}). "
                    f"Using sparse methods only to conserve memory."
                )
        else:
            self.hamiltonian = None
            self.H_matrix = hamiltonian
            self.H_sparse = None
            self.n_qubits = int(np.log2(hamiltonian.shape[0]))
        
        self.n_excited = n_excited
        self._solution: Optional[ExactSolution] = None
    
    def _to_sparse_matrix(self, hamiltonian: SparsePauliOp) -> csr_matrix:
        """Convert SparsePauliOp to scipy sparse matrix.
        
        Uses Qiskit's built-in sparse conversion which is optimized
        and avoids dense intermediate representations.
        """
        return hamiltonian.to_matrix(sparse=True)
    
    def solve(
        self,
        use_sparse: bool = True,
        k: Optional[int] = None
    ) -> ExactSolution:
        """Compute ground and excited states.
        
        Args:
            use_sparse: Use sparse eigensolvers (recommended for n > 10)
            k: Number of eigenvalues to compute (default: n_excited + 1)
            
        Returns:
            ExactSolution with energies and wavefunctions
        """
        if k is None:
            k = min(self.n_excited + 1, 2**self.n_qubits - 1)
        
        start_time = time.time()
        
        # Determine which matrix representation to use
        if self.H_sparse is not None:
            # Large system: use sparse solver only
            try:
                eigenvalues, eigenvectors = eigsh(
                    self.H_sparse,
                    k=k,
                    which='SA',  # Smallest algebraic
                    return_eigenvectors=True
                )
                
                # Sort by eigenvalue
                idx = np.argsort(eigenvalues)
                eigenvalues = eigenvalues[idx]
                eigenvectors = eigenvectors[:, idx]
                
            except Exception as e:
                raise RuntimeError(
                    f"Sparse diagonalization failed for {self.n_qubits}-qubit system: {e}"
                )
        elif use_sparse and self.n_qubits >= 8:
            # Medium system: try sparse first
            H_sparse = csr_matrix(self.H_matrix)
            
            try:
                eigenvalues, eigenvectors = eigsh(
                    H_sparse,
                    k=k,
                    which='SA',  # Smallest algebraic
                    return_eigenvectors=True
                )
                
                # Sort by eigenvalue
                idx = np.argsort(eigenvalues)
                eigenvalues = eigenvalues[idx]
                eigenvectors = eigenvectors[:, idx]
                
            except Exception as e:
                warnings.warn(f"Sparse solver failed: {e}. Using dense.")
                eigenvalues, eigenvectors = eigh(self.H_matrix)
        else:
            # Small system: dense solver
            eigenvalues, eigenvectors = eigh(self.H_matrix)
        
        computation_time = time.time() - start_time
        
        # Extract results
        ground_energy = float(eigenvalues[0])
        ground_state = eigenvectors[:, 0]
        
        excited_energies = [float(e) for e in eigenvalues[1:k]]
        excited_states = [eigenvectors[:, i] for i in range(1, k)]
        
        gap = float(eigenvalues[1] - eigenvalues[0]) if len(eigenvalues) > 1 else 0.0
        
        self._solution = ExactSolution(
            ground_energy=ground_energy,
            ground_state=ground_state,
            excited_energies=excited_energies,
            excited_states=excited_states,
            gap=gap,
            computation_time=computation_time,
            n_qubits=self.n_qubits
        )
        
        return self._solution
    
    @property
    def solution(self) -> ExactSolution:
        """Get cached solution or compute if needed."""
        if self._solution is None:
            return self.solve()
        return self._solution
    
    def get_ground_energy(self) -> float:
        """Get ground state energy."""
        return self.solution.ground_energy
    
    def get_ground_state(self) -> np.ndarray:
        """Get ground state wavefunction."""
        return self.solution.ground_state
    
    def compute_expectation(
        self,
        observable: Union[SparsePauliOp, np.ndarray],
        state: Optional[np.ndarray] = None
    ) -> float:
        """Compute expectation value of observable.
        
        Args:
            observable: Observable operator
            state: State vector (default: ground state)
            
        Returns:
            Expectation value
        """
        if state is None:
            state = self.solution.ground_state
        
        if isinstance(observable, SparsePauliOp):
            O_matrix = observable.to_matrix()
        else:
            O_matrix = observable
        
        return float(np.real(np.vdot(state, O_matrix @ state)))
    
    def compute_variance(
        self,
        observable: Union[SparsePauliOp, np.ndarray],
        state: Optional[np.ndarray] = None
    ) -> float:
        """Compute variance of observable.
        
        Args:
            observable: Observable operator
            state: State vector (default: ground state)
            
        Returns:
            Variance ⟨O²⟩ - ⟨O⟩²
        """
        if state is None:
            state = self.solution.ground_state
        
        if isinstance(observable, SparsePauliOp):
            O_matrix = observable.to_matrix()
        else:
            O_matrix = observable
        
        O_state = O_matrix @ state
        expectation = np.real(np.vdot(state, O_state))
        expectation_sq = np.real(np.vdot(O_state, O_state))
        
        return float(expectation_sq - expectation**2)


@dataclass
class BenchmarkResult:
    """Results from benchmarking quantum algorithm against exact solution.
    
    Attributes:
        energy_error: Absolute error in energy
        relative_error: Relative error in energy
        fidelity: Overlap with exact ground state
        chemical_accuracy: Whether error < 1.6 mHa (for chemistry)
        algorithm: Name of algorithm tested
    """
    
    energy_error: float
    relative_error: float
    fidelity: float
    chemical_accuracy: bool
    algorithm: str
    exact_energy: float
    computed_energy: float
    
    # Chemical accuracy threshold (1.6 mHa ≈ 0.0016 Ha)
    CHEMICAL_ACCURACY_THRESHOLD = 0.0016
    
    def __str__(self) -> str:
        return (
            f"Benchmark Result ({self.algorithm}):\n"
            f"  Exact Energy: {self.exact_energy:.8f}\n"
            f"  Computed Energy: {self.computed_energy:.8f}\n"
            f"  Energy Error: {self.energy_error:.2e}\n"
            f"  Relative Error: {self.relative_error:.2%}\n"
            f"  State Fidelity: {self.fidelity:.4f}\n"
            f"  Chemical Accuracy: {'✓' if self.chemical_accuracy else '✗'}"
        )
    
    def to_dict(self) -> Dict:
        """Convert to dictionary."""
        return {
            'algorithm': self.algorithm,
            'exact_energy': float(self.exact_energy),
            'computed_energy': float(self.computed_energy),
            'energy_error': float(self.energy_error),
            'relative_error': float(self.relative_error),
            'fidelity': float(self.fidelity),
            'chemical_accuracy': self.chemical_accuracy,
        }


class BenchmarkSuite:
    """Suite for benchmarking VQE/QITE results against exact solutions.
    
    Provides comprehensive comparison metrics and statistical analysis.
    
    Example:
        >>> benchmark = BenchmarkSuite(hamiltonian)
        >>> result = benchmark.evaluate_vqe_result(vqe_result)
        >>> print(result)
    """
    
    def __init__(
        self,
        hamiltonian: SparsePauliOp,
        exact_solution: Optional[ExactSolution] = None
    ):
        """Initialize benchmark suite.
        
        Args:
            hamiltonian: System Hamiltonian
            exact_solution: Pre-computed exact solution (optional)
        """
        self.hamiltonian = hamiltonian
        self.H_matrix = hamiltonian.to_matrix()
        self.n_qubits = int(np.log2(self.H_matrix.shape[0]))
        
        if exact_solution is not None:
            self.exact = exact_solution
        else:
            ed = ExactDiagonalization(hamiltonian)
            self.exact = ed.solve()
    
    def compute_state_fidelity(
        self,
        state: Union[np.ndarray, Statevector]
    ) -> float:
        """Compute fidelity with exact ground state.
        
        Fidelity F = |⟨ψ_exact|ψ_computed⟩|²
        
        Args:
            state: Computed quantum state
            
        Returns:
            Fidelity (0 to 1)
        """
        if isinstance(state, Statevector):
            state = state.data
        
        overlap = np.abs(np.vdot(self.exact.ground_state, state))
        return float(overlap ** 2)
    
    def evaluate_energy(
        self,
        computed_energy: float,
        algorithm: str = 'Unknown'
    ) -> BenchmarkResult:
        """Evaluate computed energy against exact solution.
        
        Args:
            computed_energy: Energy from quantum algorithm
            algorithm: Name of algorithm
            
        Returns:
            BenchmarkResult with comparison metrics
        """
        exact_energy = self.exact.ground_energy
        
        energy_error = abs(computed_energy - exact_energy)
        relative_error = energy_error / abs(exact_energy) if exact_energy != 0 else float('inf')
        
        chemical_accuracy = energy_error < BenchmarkResult.CHEMICAL_ACCURACY_THRESHOLD
        
        return BenchmarkResult(
            energy_error=energy_error,
            relative_error=relative_error,
            fidelity=0.0,  # Can't compute without state
            chemical_accuracy=chemical_accuracy,
            algorithm=algorithm,
            exact_energy=exact_energy,
            computed_energy=computed_energy
        )
    
    def evaluate_vqe_result(
        self,
        vqe_result: Any,  # VQEResult
        compute_fidelity: bool = True
    ) -> BenchmarkResult:
        """Evaluate VQE result against exact solution.
        
        Args:
            vqe_result: Result from VQE optimization
            compute_fidelity: Whether to compute state fidelity
            
        Returns:
            BenchmarkResult with full comparison
        """
        exact_energy = self.exact.ground_energy
        computed_energy = vqe_result.optimal_energy
        
        energy_error = abs(computed_energy - exact_energy)
        relative_error = energy_error / abs(exact_energy) if exact_energy != 0 else float('inf')
        
        # Compute fidelity if circuit available
        fidelity = 0.0
        if compute_fidelity and hasattr(vqe_result, 'final_circuit') and vqe_result.final_circuit is not None:
            try:
                sv = Statevector.from_instruction(vqe_result.final_circuit)
                fidelity = self.compute_state_fidelity(sv)
            except Exception:
                pass
        
        chemical_accuracy = energy_error < BenchmarkResult.CHEMICAL_ACCURACY_THRESHOLD
        
        return BenchmarkResult(
            energy_error=energy_error,
            relative_error=relative_error,
            fidelity=fidelity,
            chemical_accuracy=chemical_accuracy,
            algorithm='VQE',
            exact_energy=exact_energy,
            computed_energy=computed_energy
        )
    
    def evaluate_qite_result(
        self,
        qite_result: Any,  # QITEResult
        compute_fidelity: bool = True
    ) -> BenchmarkResult:
        """Evaluate QITE result against exact solution.
        
        Args:
            qite_result: Result from QITE evolution
            compute_fidelity: Whether to compute state fidelity
            
        Returns:
            BenchmarkResult with full comparison
        """
        exact_energy = self.exact.ground_energy
        computed_energy = qite_result.final_energy
        
        energy_error = abs(computed_energy - exact_energy)
        relative_error = energy_error / abs(exact_energy) if exact_energy != 0 else float('inf')
        
        # Compute fidelity if state available
        fidelity = 0.0
        if compute_fidelity and qite_result.final_state is not None:
            fidelity = self.compute_state_fidelity(qite_result.final_state)
        elif compute_fidelity and qite_result.final_circuit is not None:
            try:
                sv = Statevector.from_instruction(qite_result.final_circuit)
                fidelity = self.compute_state_fidelity(sv)
            except Exception:
                pass
        
        chemical_accuracy = energy_error < BenchmarkResult.CHEMICAL_ACCURACY_THRESHOLD
        
        return BenchmarkResult(
            energy_error=energy_error,
            relative_error=relative_error,
            fidelity=fidelity,
            chemical_accuracy=chemical_accuracy,
            algorithm='QITE',
            exact_energy=exact_energy,
            computed_energy=computed_energy
        )
    
    def compare_multiple_runs(
        self,
        results: List[Any],
        algorithm: str = 'VQE'
    ) -> Dict[str, Any]:
        """Compare statistics across multiple runs.
        
        Args:
            results: List of VQE or QITE results
            algorithm: Algorithm name for labeling
            
        Returns:
            Dictionary with statistical summary
        """
        if algorithm.upper() == 'VQE':
            energies = [r.optimal_energy for r in results]
            times = [r.total_time for r in results]
        else:  # QITE
            energies = [r.final_energy for r in results]
            times = [r.total_time for r in results]
        
        exact_energy = self.exact.ground_energy
        errors = [abs(e - exact_energy) for e in energies]
        
        return {
            'algorithm': algorithm,
            'n_runs': len(results),
            'exact_energy': exact_energy,
            'mean_energy': np.mean(energies),
            'std_energy': np.std(energies),
            'best_energy': min(energies),
            'worst_energy': max(energies),
            'mean_error': np.mean(errors),
            'std_error': np.std(errors),
            'min_error': min(errors),
            'max_error': max(errors),
            'mean_time': np.mean(times),
            'total_time': sum(times),
            'success_rate': sum(1 for e in errors if e < 0.01) / len(errors),
        }
    
    def generate_report(
        self,
        vqe_results: Optional[List[Any]] = None,
        qite_results: Optional[List[Any]] = None
    ) -> str:
        """Generate comprehensive benchmark report.
        
        Args:
            vqe_results: List of VQE results
            qite_results: List of QITE results
            
        Returns:
            Formatted report string
        """
        lines = [
            "=" * 60,
            "QUANTUM SIMULATION BENCHMARK REPORT",
            "=" * 60,
            "",
            f"System: {self.n_qubits} qubits",
            f"Exact Ground Energy: {self.exact.ground_energy:.10f}",
            f"Energy Gap: {self.exact.gap:.6f}",
            "",
        ]
        
        if vqe_results:
            stats = self.compare_multiple_runs(vqe_results, 'VQE')
            lines.extend([
                "-" * 40,
                "VQE RESULTS",
                "-" * 40,
                f"Number of runs: {stats['n_runs']}",
                f"Mean energy: {stats['mean_energy']:.8f} ± {stats['std_energy']:.2e}",
                f"Best energy: {stats['best_energy']:.8f}",
                f"Mean error: {stats['mean_error']:.2e}",
                f"Success rate (error < 0.01): {stats['success_rate']:.1%}",
                f"Mean time: {stats['mean_time']:.2f} s",
                "",
            ])
        
        if qite_results:
            stats = self.compare_multiple_runs(qite_results, 'QITE')
            lines.extend([
                "-" * 40,
                "QITE RESULTS",
                "-" * 40,
                f"Number of runs: {stats['n_runs']}",
                f"Mean energy: {stats['mean_energy']:.8f} ± {stats['std_energy']:.2e}",
                f"Best energy: {stats['best_energy']:.8f}",
                f"Mean error: {stats['mean_error']:.2e}",
                f"Success rate (error < 0.01): {stats['success_rate']:.1%}",
                f"Mean time: {stats['mean_time']:.2f} s",
                "",
            ])
        
        lines.append("=" * 60)
        
        return "\n".join(lines)


def compute_correlation_functions(
    state: np.ndarray,
    n_qubits: int
) -> Dict[str, np.ndarray]:
    """Compute various correlation functions for analysis.
    
    Args:
        state: Quantum state vector
        n_qubits: Number of qubits
        
    Returns:
        Dictionary of correlation matrices
    """
    from qiskit.quantum_info import SparsePauliOp
    
    # Single-site expectations ⟨Z_i⟩
    z_expectations = np.zeros(n_qubits)
    for i in range(n_qubits):
        pauli_str = 'I' * i + 'Z' + 'I' * (n_qubits - i - 1)
        Z_i = SparsePauliOp.from_list([(pauli_str, 1)]).to_matrix()
        z_expectations[i] = np.real(np.vdot(state, Z_i @ state))
    
    # Two-site correlations ⟨Z_i Z_j⟩
    zz_correlations = np.zeros((n_qubits, n_qubits))
    for i in range(n_qubits):
        for j in range(n_qubits):
            if i == j:
                zz_correlations[i, j] = 1.0
            else:
                pauli_str = ['I'] * n_qubits
                pauli_str[i] = 'Z'
                pauli_str[j] = 'Z'
                ZZ = SparsePauliOp.from_list([(''.join(pauli_str), 1)]).to_matrix()
                zz_correlations[i, j] = np.real(np.vdot(state, ZZ @ state))
    
    # Connected correlations ⟨Z_i Z_j⟩ - ⟨Z_i⟩⟨Z_j⟩
    connected = zz_correlations - np.outer(z_expectations, z_expectations)
    
    return {
        'z_expectations': z_expectations,
        'zz_correlations': zz_correlations,
        'connected_correlations': connected,
    }
