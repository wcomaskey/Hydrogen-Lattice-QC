"""
QITE Engine Module

Implements Quantum Imaginary Time Evolution (QITE) algorithms including:
- VarQITE: Variational Quantum Imaginary Time Evolution
- Exact QITE (for small systems)

Compatible with Qiskit SDK 2.0+ using V2 primitives.

QITE drives a quantum state toward the ground state by approximating
the imaginary-time evolution operator e^{-τH} through unitary operations.

Key advantages over VQE:
- Guaranteed convergence (with sufficient initial overlap)
- No classical optimizer pathology
- Reduced sensitivity to barren plateaus

References:
    - Motta et al., Nature Physics 16, 205-210 (2020)
    - McArdle et al., Rev. Mod. Phys. 92, 015003 (2020)
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Callable, Any, Literal
import numpy as np
from scipy.linalg import solve, lstsq
from scipy.sparse.linalg import expm_multiply
from scipy.integrate import solve_ivp
import time
import warnings

from qiskit import QuantumCircuit

#: Cap for local method validation. Exact (state-vector) methods are for checking
#: that an algorithm is correct, not for reaching scale -- 12 qubits keeps every
#: local run fast and well clear of the memory cliff. Anything larger belongs on
#: hardware or in a variational method.
MAX_LOCAL_VALIDATION_QUBITS = 12
from qiskit.quantum_info import SparsePauliOp, Statevector, Operator
from qiskit.primitives import StatevectorEstimator
from qiskit.circuit import Parameter, ParameterVector


@dataclass
class QITEResult:
    """Container for QITE evolution results.
    
    Attributes:
        final_energy: Energy at final time
        energy_history: Energy at each time step
        time_points: Imaginary time values
        parameter_history: Parameters at each time step
        final_parameters: Final optimized parameters
        final_state: Final quantum state (if available)
        total_time: Wall-clock computation time
        converged: Whether energy converged
        convergence_threshold: Energy change threshold used
    """
    
    final_energy: float
    energy_history: List[float]
    time_points: List[float]
    parameter_history: List[np.ndarray]
    final_parameters: np.ndarray
    final_state: Optional[np.ndarray] = None
    total_time: float = 0.0
    converged: bool = False
    convergence_threshold: float = 1e-6
    final_circuit: Optional[QuantumCircuit] = None
    
    def __str__(self) -> str:
        return (
            f"QITE Result:\n"
            f"  Final Energy: {self.final_energy:.8f}\n"
            f"  Time Points: {len(self.time_points)}\n"
            f"  Converged: {self.converged}\n"
            f"  Computation Time: {self.total_time:.2f} s"
        )
    
    def to_dict(self) -> Dict:
        """Convert to dictionary for serialization."""
        return {
            'final_energy': float(self.final_energy),
            'energy_history': [float(e) for e in self.energy_history],
            'time_points': [float(t) for t in self.time_points],
            'final_parameters': self.final_parameters.tolist(),
            'total_time': self.total_time,
            'converged': self.converged,
        }


@dataclass
class QITEConfig:
    """Configuration for QITE evolution.
    
    Attributes:
        total_time: Total imaginary time to evolve
        dt: Time step for evolution
        convergence_threshold: Energy change threshold for convergence
        regularization: Regularization for QGT inversion
        max_steps: Maximum number of time steps
        use_mclachlan: Use McLachlan variational principle
    """
    
    total_time: float = 5.0
    dt: float = 0.05
    convergence_threshold: float = 1e-6
    regularization: float = 1e-4
    max_steps: int = 500
    use_mclachlan: bool = True
    store_states: bool = False


class QITEEngine:
    """Quantum Imaginary Time Evolution engine.
    
    Implements VarQITE using McLachlan's variational principle:
    
    The normalized imaginary time evolution follows:
        |ψ(τ+dτ)⟩ = e^{-dτH}|ψ(τ)⟩ / ||e^{-dτH}|ψ(τ)⟩||
    
    For a parameterized ansatz |ψ(θ)⟩, the parameter update is:
        A · dθ/dτ = -C
    
    where:
        A_ij = Re[⟨∂_i ψ|∂_j ψ⟩] (Quantum Geometric Tensor)
        C_i = Re[⟨∂_i ψ|H|ψ⟩] (Energy gradient)
    
    Example:
        >>> from src.hamiltonian import create_hubbard_hamiltonian
        >>> from src.ansatz import create_hardware_efficient_ansatz
        >>> 
        >>> H = create_hubbard_hamiltonian(2, 4, t=1.0, U=4.0)
        >>> hamiltonian = H.to_qubit_operator('jordan_wigner')
        >>> ansatz = create_hardware_efficient_ansatz(8, 3)
        >>> 
        >>> qite = QITEEngine(hamiltonian, ansatz.build())
        >>> result = qite.evolve()
        >>> print(f"Ground state energy: {result.final_energy}")
    """
    
    def __init__(
        self,
        hamiltonian: SparsePauliOp,
        ansatz: QuantumCircuit,
        initial_state: Optional[QuantumCircuit] = None,
        config: Optional[QITEConfig] = None,
        estimator: Optional[Any] = None
    ):
        """Initialize QITE engine.
        
        Args:
            hamiltonian: Qubit Hamiltonian as SparsePauliOp
            ansatz: Parameterized ansatz circuit
            initial_state: Optional initial state preparation
            config: QITE configuration
            estimator: Custom estimator (defaults to StatevectorEstimator)
        """
        self.hamiltonian = hamiltonian
        self.ansatz = ansatz
        self.initial_state = initial_state
        self.config = config or QITEConfig()
        
        # Build full circuit
        if initial_state is not None:
            self.full_circuit = initial_state.compose(ansatz)
        else:
            self.full_circuit = ansatz
        
        # Initialize estimator
        if estimator is not None:
            self.estimator = estimator
        else:
            self.estimator = StatevectorEstimator()
        
        # Get parameter list
        self.parameters = list(self.full_circuit.parameters)
        self.n_parameters = len(self.parameters)
        
        # Storage
        self._energy_history: List[float] = []
        self._time_points: List[float] = []
        self._parameter_history: List[np.ndarray] = []
    
    def _get_statevector(self, params: np.ndarray) -> np.ndarray:
        """Get statevector for given parameters.
        
        Args:
            params: Parameter values
            
        Returns:
            Statevector as numpy array
        """
        param_dict = dict(zip(self.parameters, params))
        bound_circuit = self.full_circuit.assign_parameters(param_dict)
        sv = Statevector.from_instruction(bound_circuit)
        return sv.data
    
    def _compute_energy(self, params: np.ndarray) -> float:
        """Compute energy expectation value.
        
        Args:
            params: Parameter values
            
        Returns:
            Energy expectation value
        """
        pub = (self.full_circuit, self.hamiltonian, params)
        job = self.estimator.run([pub])
        result = job.result()
        
        # Handle various return types: scalar, 0-d array, or 1-d array
        energy = result[0].data.evs
        energy = float(np.asarray(energy).flat[0])
        
        return energy
    
    def _get_h_matrix(self):
        """Sparse Hamiltonian matrix, built once and cached.

        Sparse rather than dense for the same reason as ExactQITE: a dense
        2^n x 2^n complex array is 68 GB at 16 qubits.
        """
        if getattr(self, '_h_matrix_cache', None) is None:
            self._h_matrix_cache = self.hamiltonian.to_matrix(sparse=True)
        return self._h_matrix_cache

    def _compute_qgt_and_gradient(
        self,
        params: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Compute Quantum Geometric Tensor and energy gradient.
        
        The QGT (Fubini-Study metric tensor) is:
            A_ij = Re[⟨∂_i ψ|∂_j ψ⟩ - ⟨∂_i ψ|ψ⟩⟨ψ|∂_j ψ⟩]
        
        The gradient is:
            C_i = Re[⟨∂_i ψ|H|ψ⟩ - E⟨∂_i ψ|ψ⟩]
        
        For McLachlan principle: A · dθ/dτ = -C
        
        Args:
            params: Current parameter values
            
        Returns:
            Tuple of (QGT matrix, gradient vector)
        """
        n = self.n_parameters
        eps = 1e-5  # Finite difference step
        
        # Get current state and energy. The Hamiltonian is built once and cached
        # sparsely -- this runs inside the optimisation loop, and the previous
        # code rebuilt a dense 2^n x 2^n matrix on every single gradient
        # evaluation.
        psi = self._get_statevector(params)
        H_matrix = self._get_h_matrix()
        energy = np.real(np.vdot(psi, H_matrix @ psi))
        
        # Compute parameter derivatives using finite differences
        dpsi = np.zeros((n, len(psi)), dtype=complex)
        for i in range(n):
            params_plus = params.copy()
            params_minus = params.copy()
            params_plus[i] += eps
            params_minus[i] -= eps
            
            psi_plus = self._get_statevector(params_plus)
            psi_minus = self._get_statevector(params_minus)
            
            dpsi[i] = (psi_plus - psi_minus) / (2 * eps)
        
        # Compute QGT: A_ij = Re[⟨∂_i ψ|∂_j ψ⟩ - ⟨∂_i ψ|ψ⟩⟨ψ|∂_j ψ⟩]
        A = np.zeros((n, n))
        for i in range(n):
            for j in range(n):
                overlap_ij = np.vdot(dpsi[i], dpsi[j])
                overlap_i = np.vdot(dpsi[i], psi)
                overlap_j = np.vdot(psi, dpsi[j])
                A[i, j] = np.real(overlap_ij - overlap_i * overlap_j)
        
        # Compute gradient: C_i = Re[⟨∂_i ψ|H|ψ⟩]
        H_psi = H_matrix @ psi
        C = np.zeros(n)
        for i in range(n):
            overlap_i = np.vdot(dpsi[i], psi)
            C[i] = np.real(np.vdot(dpsi[i], H_psi) - energy * overlap_i)
        
        return A, C
    
    def _solve_qite_step(
        self, 
        A: np.ndarray, 
        C: np.ndarray
    ) -> np.ndarray:
        """Solve for parameter update: A · dθ = -C.
        
        Uses regularization for numerical stability.
        
        Args:
            A: Quantum Geometric Tensor
            C: Energy gradient
            
        Returns:
            Parameter change vector dθ
        """
        # Add regularization
        reg = self.config.regularization
        A_reg = A + reg * np.eye(len(A))
        
        try:
            # Try direct solve
            dtheta = solve(A_reg, -C)
        except np.linalg.LinAlgError:
            # Fall back to least squares
            dtheta, _, _, _ = lstsq(A_reg, -C, rcond=None)
        
        return dtheta
    
    def evolve(
        self,
        initial_parameters: Optional[np.ndarray] = None,
        callback: Optional[Callable[[int, float, np.ndarray], None]] = None
    ) -> QITEResult:
        """Run QITE evolution.
        
        Args:
            initial_parameters: Starting parameter values
            callback: Optional callback(step, energy, params)
            
        Returns:
            QITEResult with evolution results
        """
        # Initialize parameters
        if initial_parameters is None:
            params = np.random.uniform(-0.1, 0.1, self.n_parameters)
        else:
            params = initial_parameters.copy()
        
        # Storage
        self._energy_history = []
        self._time_points = []
        self._parameter_history = []
        
        dt = self.config.dt
        tau = 0.0
        converged = False
        
        start_time = time.time()
        
        # Initial energy
        energy = self._compute_energy(params)
        self._energy_history.append(energy)
        self._time_points.append(tau)
        self._parameter_history.append(params.copy())
        
        step = 0
        while tau < self.config.total_time and step < self.config.max_steps:
            # Compute QGT and gradient
            A, C = self._compute_qgt_and_gradient(params)
            
            # Solve for parameter update
            dtheta = self._solve_qite_step(A, C)
            
            # Update parameters
            params = params + dt * dtheta
            tau += dt
            step += 1
            
            # Compute new energy
            new_energy = self._compute_energy(params)
            
            # Store history
            self._energy_history.append(new_energy)
            self._time_points.append(tau)
            self._parameter_history.append(params.copy())
            
            # Callback
            if callback is not None:
                callback(step, new_energy, params)
            
            # Check convergence
            energy_change = abs(new_energy - energy)
            if energy_change < self.config.convergence_threshold:
                converged = True
                break
            
            energy = new_energy
        
        total_time = time.time() - start_time
        
        # Build final circuit
        param_dict = dict(zip(self.parameters, params))
        final_circuit = self.full_circuit.assign_parameters(param_dict)
        
        # Get final state if requested
        final_state = None
        if self.config.store_states:
            final_state = self._get_statevector(params)
        
        return QITEResult(
            final_energy=float(energy),
            energy_history=self._energy_history,
            time_points=self._time_points,
            parameter_history=self._parameter_history,
            final_parameters=params,
            final_state=final_state,
            total_time=total_time,
            converged=converged,
            convergence_threshold=self.config.convergence_threshold,
            final_circuit=final_circuit
        )
    
    def evolve_ode(
        self,
        initial_parameters: Optional[np.ndarray] = None
    ) -> QITEResult:
        """Run QITE using ODE solver for smoother integration.
        
        Uses scipy's solve_ivp for adaptive step size control.
        
        Args:
            initial_parameters: Starting parameter values
            
        Returns:
            QITEResult with evolution results
        """
        if initial_parameters is None:
            params0 = np.random.uniform(-0.1, 0.1, self.n_parameters)
        else:
            params0 = initial_parameters.copy()
        
        # Storage for callback
        self._energy_history = []
        self._time_points = []
        self._parameter_history = []
        
        start_time = time.time()
        
        def rhs(tau, params):
            """Right-hand side of QITE ODE: dθ/dτ = -A^{-1} C"""
            A, C = self._compute_qgt_and_gradient(params)
            dtheta = self._solve_qite_step(A, C)
            
            # Store history
            energy = self._compute_energy(params)
            self._energy_history.append(energy)
            self._time_points.append(tau)
            self._parameter_history.append(params.copy())
            
            return dtheta
        
        # Solve ODE
        t_span = (0, self.config.total_time)
        solution = solve_ivp(
            rhs,
            t_span,
            params0,
            method='RK45',
            max_step=self.config.dt,
            atol=1e-6,
            rtol=1e-4
        )
        
        total_time = time.time() - start_time
        
        final_params = solution.y[:, -1]
        final_energy = self._compute_energy(final_params)
        
        # Build final circuit
        param_dict = dict(zip(self.parameters, final_params))
        final_circuit = self.full_circuit.assign_parameters(param_dict)
        
        # Check convergence
        converged = False
        if len(self._energy_history) > 1:
            energy_change = abs(self._energy_history[-1] - self._energy_history[-2])
            converged = energy_change < self.config.convergence_threshold
        
        return QITEResult(
            final_energy=final_energy,
            energy_history=self._energy_history,
            time_points=self._time_points,
            parameter_history=self._parameter_history,
            final_parameters=final_params,
            final_state=None,
            total_time=total_time,
            converged=converged,
            convergence_threshold=self.config.convergence_threshold,
            final_circuit=final_circuit
        )


class ExactQITE:
    """Exact Quantum Imaginary Time Evolution (for small systems).

    Directly applies e^{-τH} to the state vector without variational
    approximation. Only feasible for small qubit counts due to
    exponential scaling.

    Useful for:
    - Validating VarQITE results
    - Understanding convergence behavior
    - Systems with ≤ MAX_LOCAL_VALIDATION_QUBITS (12) qubits

    Sizes above that limit are refused; pass ``allow_large=True`` to override
    deliberately.
    """

    def __init__(
        self,
        hamiltonian: SparsePauliOp,
        config: Optional[QITEConfig] = None,
        allow_large: bool = False
    ):
        """Initialize exact QITE.

        Args:
            hamiltonian: Qubit Hamiltonian
            config: Evolution configuration
            allow_large: Bypass the MAX_LOCAL_VALIDATION_QUBITS cap

        Raises:
            ValueError: If the system exceeds the local validation cap and
                allow_large is False
        """
        self.hamiltonian = hamiltonian
        self.config = config or QITEConfig()
        self.n_qubits = hamiltonian.num_qubits

        # Check the size BEFORE allocating anything.
        if self.n_qubits > MAX_LOCAL_VALIDATION_QUBITS and not allow_large:
            dim = 2 ** self.n_qubits
            raise ValueError(
                f"ExactQITE requested on {self.n_qubits} qubits, above the local "
                f"validation cap of {MAX_LOCAL_VALIDATION_QUBITS}. "
                f"Hilbert space dimension {dim:,}; a dense operator at this size "
                f"would be {dim * dim * 16 / 1e9:,.1f} GB. Methods are validated "
                f"locally at <= {MAX_LOCAL_VALIDATION_QUBITS} qubits; use QITEEngine "
                f"(variational) for larger systems, or pass allow_large=True to "
                f"override deliberately."
            )

        # Sparse, never dense. A dense 2^n x 2^n complex matrix is 68 GB at 16
        # qubits, and feeding one to scipy.linalg.expm segfaults the interpreter
        # rather than raising -- it dies inside matrix_exponential_z with SIGSEGV,
        # so there is no traceback to diagnose. evolve() uses expm_multiply, which
        # only ever needs H applied to a vector.
        self.H_matrix = hamiltonian.to_matrix(sparse=True)
    
    def evolve(
        self,
        initial_state: Optional[np.ndarray] = None
    ) -> QITEResult:
        """Run exact imaginary time evolution.
        
        Args:
            initial_state: Initial state vector (default: |0...0⟩)
            
        Returns:
            QITEResult with evolution data
        """
        dim = 2 ** self.n_qubits
        
        # Initialize state
        if initial_state is None:
            state = np.zeros(dim, dtype=complex)
            state[0] = 1.0  # |0...0⟩
        else:
            state = initial_state.copy()
            state = state / np.linalg.norm(state)
        
        dt = self.config.dt
        energy_history = []
        time_points = []
        state_history = []
        
        start_time = time.time()
        tau = 0.0

        # e^{-dt*H} is applied to the state directly via a Krylov method rather
        # than being formed as a matrix. Building the operator once and reusing it
        # is cheaper per step, but requires the dense exponential that crashes
        # above ~12 qubits; this stays sparse at every size.
        while tau <= self.config.total_time:
            # Compute energy
            energy = np.real(np.vdot(state, self.H_matrix @ state))
            energy_history.append(energy)
            time_points.append(tau)
            
            if self.config.store_states:
                state_history.append(state.copy())
            
            # Apply imaginary time evolution
            state = expm_multiply(-dt * self.H_matrix, state)
            state = state / np.linalg.norm(state)  # Normalize
            
            tau += dt
            
            # Check convergence
            if len(energy_history) > 1:
                if abs(energy_history[-1] - energy_history[-2]) < self.config.convergence_threshold:
                    break
        
        total_time = time.time() - start_time
        
        # Final energy
        final_energy = np.real(np.vdot(state, self.H_matrix @ state))
        
        return QITEResult(
            final_energy=final_energy,
            energy_history=energy_history,
            time_points=time_points,
            parameter_history=[],  # No parameters for exact QITE
            final_parameters=np.array([]),
            final_state=state,
            total_time=total_time,
            converged=True,
            convergence_threshold=self.config.convergence_threshold
        )


def create_qite_engine(
    hamiltonian: SparsePauliOp,
    ansatz: QuantumCircuit,
    total_time: float = 5.0,
    dt: float = 0.05,
    regularization: float = 1e-4
) -> QITEEngine:
    """Convenience function to create a QITE engine.
    
    Args:
        hamiltonian: Qubit Hamiltonian
        ansatz: Parameterized circuit
        total_time: Total imaginary time
        dt: Time step
        regularization: QGT regularization
        
    Returns:
        Configured QITEEngine instance
    """
    config = QITEConfig(
        total_time=total_time,
        dt=dt,
        regularization=regularization
    )
    
    return QITEEngine(
        hamiltonian=hamiltonian,
        ansatz=ansatz,
        config=config
    )


def compare_vqe_qite(
    hamiltonian: SparsePauliOp,
    ansatz: QuantumCircuit,
    vqe_maxiter: int = 200,
    qite_total_time: float = 5.0,
    n_runs: int = 3,
    seed: int = 42
) -> Dict[str, Any]:
    """Compare VQE and QITE performance.
    
    Args:
        hamiltonian: Qubit Hamiltonian
        ansatz: Parameterized circuit
        vqe_maxiter: Maximum VQE iterations
        qite_total_time: Total QITE evolution time
        n_runs: Number of runs for statistics
        seed: Random seed
        
    Returns:
        Dictionary with comparison results
    """
    from .vqe_engine import VQEEngine, VQEConfig
    
    np.random.seed(seed)
    results = {'vqe': [], 'qite': []}
    
    for run in range(n_runs):
        init_params = np.random.uniform(-0.1, 0.1, ansatz.num_parameters)
        
        # Run VQE
        vqe_config = VQEConfig(optimizer='COBYLA', maxiter=vqe_maxiter)
        vqe = VQEEngine(hamiltonian, ansatz, config=vqe_config)
        vqe_result = vqe.run(initial_parameters=init_params.copy())
        results['vqe'].append(vqe_result)
        
        # Run QITE
        qite_config = QITEConfig(total_time=qite_total_time, dt=0.05)
        qite = QITEEngine(hamiltonian, ansatz, config=qite_config)
        qite_result = qite.evolve(initial_parameters=init_params.copy())
        results['qite'].append(qite_result)
    
    # Compute statistics
    vqe_energies = [r.optimal_energy for r in results['vqe']]
    qite_energies = [r.final_energy for r in results['qite']]
    vqe_times = [r.total_time for r in results['vqe']]
    qite_times = [r.total_time for r in results['qite']]
    
    return {
        'vqe_results': results['vqe'],
        'qite_results': results['qite'],
        'vqe_energy_mean': np.mean(vqe_energies),
        'vqe_energy_std': np.std(vqe_energies),
        'qite_energy_mean': np.mean(qite_energies),
        'qite_energy_std': np.std(qite_energies),
        'vqe_time_mean': np.mean(vqe_times),
        'qite_time_mean': np.mean(qite_times),
    }