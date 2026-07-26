"""
VQE Engine Module

Implements the Variational Quantum Eigensolver (VQE) algorithm using
Qiskit's V2 primitives (StatevectorEstimator for ideal simulation,
EstimatorV2 for hardware/noisy simulation).

Compatible with Qiskit SDK 2.0+ and qiskit-aer 0.15+.

The VQE algorithm finds ground state energies by:
1. Preparing a parameterized trial state |ψ(θ)⟩
2. Measuring ⟨ψ(θ)|H|ψ(θ)⟩
3. Classically optimizing θ to minimize the energy

References:
    - Peruzzo et al., Nature Communications 5, 4213 (2014)
    - Kandala et al., Nature 549, 242-246 (2017)
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import (
    Callable, Dict, List, Optional, Tuple, Union, Any, Literal
)
import numpy as np
from scipy.optimize import minimize, OptimizeResult
import time
import warnings

from qiskit import QuantumCircuit
from qiskit.quantum_info import SparsePauliOp
from qiskit.primitives import StatevectorEstimator

# Try importing Qiskit Aer for noisy simulation
try:
    from qiskit_aer import AerSimulator
    from qiskit_aer.primitives import EstimatorV2 as AerEstimator
    HAS_AER = True
except ImportError:
    HAS_AER = False
    AerEstimator = None

# Try importing qiskit-algorithms for advanced optimizers
try:
    from qiskit_algorithms.optimizers import (
        COBYLA, SPSA, L_BFGS_B, ADAM, SLSQP, NELDER_MEAD
    )
    HAS_QISKIT_ALGORITHMS = True
except ImportError:
    HAS_QISKIT_ALGORITHMS = False


@dataclass
class VQEResult:
    """Container for VQE optimization results.
    
    Attributes:
        optimal_energy: Final optimized energy value
        optimal_parameters: Optimal parameter values
        n_iterations: Number of optimization iterations
        n_function_evals: Number of function evaluations
        convergence_history: Energy values at each iteration
        parameter_history: Parameters at each iteration
        success: Whether optimization converged
        message: Optimization termination message
        total_time: Total optimization time in seconds
        final_circuit: Circuit with optimal parameters bound
    """
    
    optimal_energy: float
    optimal_parameters: np.ndarray
    n_iterations: int
    n_function_evals: int
    convergence_history: List[float]
    parameter_history: List[np.ndarray]
    success: bool
    message: str
    total_time: float
    final_circuit: Optional[QuantumCircuit] = None
    
    def __str__(self) -> str:
        return (
            f"VQE Result:\n"
            f"  Optimal Energy: {self.optimal_energy:.8f}\n"
            f"  Iterations: {self.n_iterations}\n"
            f"  Function Evaluations: {self.n_function_evals}\n"
            f"  Converged: {self.success}\n"
            f"  Time: {self.total_time:.2f} s"
        )
    
    def to_dict(self) -> Dict:
        """Convert to dictionary for serialization."""
        return {
            'optimal_energy': float(self.optimal_energy),
            'optimal_parameters': self.optimal_parameters.tolist(),
            'n_iterations': self.n_iterations,
            'n_function_evals': self.n_function_evals,
            'convergence_history': self.convergence_history,
            'success': self.success,
            'message': self.message,
            'total_time': self.total_time,
        }


@dataclass
class VQEConfig:
    """Configuration for VQE optimization.
    
    Attributes:
        optimizer: Optimization method ('COBYLA', 'SPSA', 'L-BFGS-B', etc.)
        maxiter: Maximum optimization iterations
        tol: Convergence tolerance
        shots: Number of shots for hardware/noisy simulation (None for statevector)
        use_noise_model: Whether to use noise model
        callback_frequency: How often to call the callback function
    """
    
    optimizer: str = 'COBYLA'
    maxiter: int = 200
    tol: float = 1e-6
    shots: Optional[int] = None
    use_noise_model: bool = False
    callback_frequency: int = 1
    
    # SPSA-specific parameters
    spsa_c0: float = 0.1
    spsa_c1: float = 0.1
    
    # L-BFGS-B specific parameters
    gradient_method: Literal['finite_diff', 'parameter_shift'] = 'finite_diff'
    finite_diff_eps: float = 1e-8


class VQEEngine:
    """Variational Quantum Eigensolver implementation.
    
    This engine uses Qiskit's V2 primitives for expectation value estimation
    and supports both ideal (statevector) and noisy simulation modes.
    
    Example:
        >>> from src.hamiltonian import create_hubbard_hamiltonian
        >>> from src.ansatz import create_hardware_efficient_ansatz
        >>> 
        >>> H = create_hubbard_hamiltonian(2, 4, t=1.0, U=4.0)
        >>> hamiltonian = H.to_qubit_operator('jordan_wigner')
        >>> ansatz = create_hardware_efficient_ansatz(8, 3)
        >>> 
        >>> vqe = VQEEngine(hamiltonian, ansatz.build())
        >>> result = vqe.run()
        >>> print(f"Ground state energy: {result.optimal_energy}")
    """
    
    def __init__(
        self,
        hamiltonian: SparsePauliOp,
        ansatz: QuantumCircuit,
        initial_state: Optional[QuantumCircuit] = None,
        config: Optional[VQEConfig] = None,
        estimator: Optional[Any] = None
    ):
        """Initialize VQE engine.
        
        Args:
            hamiltonian: Qubit Hamiltonian as SparsePauliOp
            ansatz: Parameterized ansatz circuit
            initial_state: Optional initial state preparation circuit
            config: VQE configuration
            estimator: Custom estimator (defaults to StatevectorEstimator)
        """
        self.hamiltonian = hamiltonian
        self.ansatz = ansatz
        self.initial_state = initial_state
        self.config = config or VQEConfig()
        
        # Build full circuit with initial state if provided
        if initial_state is not None:
            self.full_circuit = initial_state.compose(ansatz)
        else:
            self.full_circuit = ansatz
        
        # Initialize estimator
        if estimator is not None:
            self.estimator = estimator
        else:
            self.estimator = StatevectorEstimator()
        
        # Storage for optimization history
        self._iteration = 0
        self._convergence_history: List[float] = []
        self._parameter_history: List[np.ndarray] = []
        self._eval_history: List[Tuple[np.ndarray, float]] = []
        self._n_function_evals = 0
        self._callback: Optional[Callable] = None
    
    @property
    def n_parameters(self) -> int:
        """Number of variational parameters."""
        return self.full_circuit.num_parameters
    
    def _evaluate_energy(self, parameters: np.ndarray) -> float:
        """Evaluate energy expectation value for given parameters.
        
        Args:
            parameters: Array of parameter values
            
        Returns:
            Energy expectation value
        """
        self._n_function_evals += 1
        
        # Create a circuit with parameters bound
        if len(parameters) != self.n_parameters:
            raise ValueError(
                f"Expected {self.n_parameters} parameters, got {len(parameters)}"
            )
        
        # Use V2 primitive interface
        # StatevectorEstimator.run() takes list of tuples: (circuit, observable, params)
        pub = (self.full_circuit, self.hamiltonian, parameters)
        job = self.estimator.run([pub])
        result = job.result()
        
        # Extract energy value from V2 result
        # Handle various return types: scalar, 0-d array, or 1-d array
        energy = result[0].data.evs
        energy = float(np.asarray(energy).flat[0])

        # Record every evaluation. Optimizer callbacks are not a reliable
        # source of history: scipy's L-BFGS-B/SLSQP paths below pass no
        # callback at all, and since scipy 1.18 COBYLA (PRIMA) spends its
        # first n+2 evaluations building the initial simplex without
        # invoking the callback once. This trace is the fallback used by
        # run() whenever the callback produced nothing.
        self._eval_history.append((np.asarray(parameters).copy(), energy))

        return energy
    
    def _optimization_callback(
        self, 
        parameters: np.ndarray,
        energy: Optional[float] = None
    ):
        """Callback function during optimization.
        
        Args:
            parameters: Current parameter values
            energy: Current energy (if available)
        """
        self._iteration += 1
        
        if energy is None:
            energy = self._evaluate_energy(parameters)
        
        if self._iteration % self.config.callback_frequency == 0:
            self._convergence_history.append(energy)
            self._parameter_history.append(parameters.copy())
            
            if self._callback is not None:
                self._callback(self._iteration, energy, parameters)
    
    def _lookup_energy(self, parameters: np.ndarray) -> Optional[float]:
        """Find the energy already computed for these parameters, if any.

        scipy hands the callback a point it has just evaluated, so scanning
        back through the evaluation trace avoids paying for a second
        circuit evaluation at every iteration.
        """
        target = np.asarray(parameters)
        for params, energy in reversed(self._eval_history):
            if params.shape == target.shape and np.allclose(params, target):
                return energy
        return None

    def _get_scipy_callback(self) -> Callable:
        """Get callback function compatible with scipy.optimize."""
        def callback(xk):
            energy = self._lookup_energy(xk)
            self._optimization_callback(xk, energy)
        return callback
    
    def run(
        self,
        initial_parameters: Optional[np.ndarray] = None,
        callback: Optional[Callable[[int, float, np.ndarray], None]] = None
    ) -> VQEResult:
        """Run VQE optimization.
        
        Args:
            initial_parameters: Starting point for optimization
            callback: Optional callback function(iteration, energy, parameters)
            
        Returns:
            VQEResult with optimization results
        """
        # Initialize
        self._iteration = 0
        self._convergence_history = []
        self._parameter_history = []
        self._eval_history = []
        self._n_function_evals = 0
        self._callback = callback
        
        # Set initial parameters
        if initial_parameters is None:
            initial_parameters = np.random.uniform(
                -0.1, 0.1, self.n_parameters
            )
        
        start_time = time.time()
        
        # Run optimization
        if self.config.optimizer.upper() == 'COBYLA':
            result = minimize(
                self._evaluate_energy,
                initial_parameters,
                method='COBYLA',
                options={
                    'maxiter': self.config.maxiter,
                    'rhobeg': 0.5,
                    'tol': self.config.tol,
                },
                callback=self._get_scipy_callback()
            )
        
        elif self.config.optimizer.upper() == 'NELDER-MEAD':
            result = minimize(
                self._evaluate_energy,
                initial_parameters,
                method='Nelder-Mead',
                options={
                    'maxiter': self.config.maxiter,
                    'xatol': self.config.tol,
                    'fatol': self.config.tol,
                },
                callback=self._get_scipy_callback()
            )
        
        elif self.config.optimizer.upper() == 'L-BFGS-B':
            result = minimize(
                self._evaluate_energy,
                initial_parameters,
                method='L-BFGS-B',
                options={
                    'maxiter': self.config.maxiter,
                    'ftol': self.config.tol,
                },
                jac='2-point' if self.config.gradient_method == 'finite_diff' else None,
            )
        
        elif self.config.optimizer.upper() == 'SLSQP':
            result = minimize(
                self._evaluate_energy,
                initial_parameters,
                method='SLSQP',
                options={
                    'maxiter': self.config.maxiter,
                    'ftol': self.config.tol,
                },
            )
        
        elif self.config.optimizer.upper() == 'SPSA':
            result = self._run_spsa(initial_parameters)
        
        elif self.config.optimizer.upper() == 'POWELL':
            result = minimize(
                self._evaluate_energy,
                initial_parameters,
                method='Powell',
                options={
                    'maxiter': self.config.maxiter,
                    'ftol': self.config.tol,
                },
                callback=self._get_scipy_callback()
            )
        
        else:
            # Try scipy minimize with specified method
            result = minimize(
                self._evaluate_energy,
                initial_parameters,
                method=self.config.optimizer,
                options={'maxiter': self.config.maxiter},
                callback=self._get_scipy_callback()
            )
        
        total_time = time.time() - start_time

        # Fall back to the per-evaluation trace when the optimizer never
        # invoked the callback (L-BFGS-B/SLSQP pass none; COBYLA may exhaust
        # its budget on the initial simplex). Without this the caller gets an
        # empty convergence curve even though the run succeeded.
        if not self._convergence_history and self._eval_history:
            stride = max(1, self.config.callback_frequency)
            for i, (params, energy) in enumerate(self._eval_history):
                if i % stride == 0:
                    self._convergence_history.append(energy)
                    self._parameter_history.append(params.copy())
            self._iteration = self._iteration or len(self._convergence_history)

        # Create result object
        optimal_params = result.x if hasattr(result, 'x') else result['x']
        optimal_energy = result.fun if hasattr(result, 'fun') else result['fun']
        
        # Bind optimal parameters to circuit
        param_dict = dict(zip(self.full_circuit.parameters, optimal_params))
        final_circuit = self.full_circuit.assign_parameters(param_dict)
        
        return VQEResult(
            optimal_energy=float(optimal_energy),
            optimal_parameters=np.array(optimal_params),
            n_iterations=self._iteration,
            n_function_evals=self._n_function_evals,
            convergence_history=self._convergence_history,
            parameter_history=self._parameter_history,
            success=result.success if hasattr(result, 'success') else True,
            message=result.message if hasattr(result, 'message') else 'Optimization completed',
            total_time=total_time,
            final_circuit=final_circuit
        )
    
    def _run_spsa(self, initial_parameters: np.ndarray) -> OptimizeResult:
        """Run SPSA (Simultaneous Perturbation Stochastic Approximation).
        
        SPSA is well-suited for noisy optimization as it only requires
        two function evaluations per iteration regardless of dimension.
        
        Args:
            initial_parameters: Starting parameters
            
        Returns:
            OptimizeResult-like object
        """
        params = initial_parameters.copy()
        n_params = len(params)
        
        # SPSA parameters
        a = self.config.spsa_c0
        c = self.config.spsa_c1
        A = self.config.maxiter * 0.1  # Stability constant
        alpha = 0.602
        gamma = 0.101
        
        best_energy = float('inf')
        best_params = params.copy()
        
        for k in range(self.config.maxiter):
            # Decay learning rates
            ak = a / (k + 1 + A) ** alpha
            ck = c / (k + 1) ** gamma
            
            # Random perturbation direction (Bernoulli ±1)
            delta = 2 * np.random.randint(0, 2, n_params) - 1
            
            # Evaluate at perturbed points
            params_plus = params + ck * delta
            params_minus = params - ck * delta
            
            energy_plus = self._evaluate_energy(params_plus)
            energy_minus = self._evaluate_energy(params_minus)
            
            # Estimate gradient
            gradient = (energy_plus - energy_minus) / (2 * ck * delta)
            
            # Update parameters
            params = params - ak * gradient
            
            # Track best
            current_energy = (energy_plus + energy_minus) / 2
            if current_energy < best_energy:
                best_energy = current_energy
                best_params = params.copy()
            
            # Callback
            self._optimization_callback(params, current_energy)
            
            # Check convergence
            if k > 10 and len(self._convergence_history) > 10:
                recent_std = np.std(self._convergence_history[-10:])
                if recent_std < self.config.tol:
                    break
        
        # Return result in OptimizeResult format
        class SPSAResult:
            def __init__(self, x, fun, nit, success, message):
                self.x = x
                self.fun = fun
                self.nit = nit
                self.success = success
                self.message = message
        
        return SPSAResult(
            x=best_params,
            fun=best_energy,
            nit=k + 1,
            success=True,
            message='SPSA optimization completed'
        )
    
    def compute_gradient(
        self, 
        parameters: np.ndarray,
        method: Literal['finite_diff', 'parameter_shift'] = 'finite_diff'
    ) -> np.ndarray:
        """Compute gradient of energy with respect to parameters.
        
        Args:
            parameters: Current parameter values
            method: Gradient computation method
            
        Returns:
            Gradient array
        """
        if method == 'finite_diff':
            eps = self.config.finite_diff_eps
            gradient = np.zeros_like(parameters)
            
            for i in range(len(parameters)):
                params_plus = parameters.copy()
                params_minus = parameters.copy()
                params_plus[i] += eps
                params_minus[i] -= eps
                
                e_plus = self._evaluate_energy(params_plus)
                e_minus = self._evaluate_energy(params_minus)
                
                gradient[i] = (e_plus - e_minus) / (2 * eps)
            
            return gradient
        
        elif method == 'parameter_shift':
            # Parameter shift rule for rotation gates
            shift = np.pi / 2
            gradient = np.zeros_like(parameters)
            
            for i in range(len(parameters)):
                params_plus = parameters.copy()
                params_minus = parameters.copy()
                params_plus[i] += shift
                params_minus[i] -= shift
                
                e_plus = self._evaluate_energy(params_plus)
                e_minus = self._evaluate_energy(params_minus)
                
                gradient[i] = (e_plus - e_minus) / 2
            
            return gradient
        
        else:
            raise ValueError(f"Unknown gradient method: {method}")


def create_vqe_engine(
    hamiltonian: SparsePauliOp,
    ansatz: QuantumCircuit,
    optimizer: str = 'COBYLA',
    maxiter: int = 200,
    use_noise: bool = False,
    shots: Optional[int] = None
) -> VQEEngine:
    """Convenience function to create a VQE engine.
    
    Args:
        hamiltonian: Qubit Hamiltonian
        ansatz: Parameterized circuit
        optimizer: Optimization method
        maxiter: Maximum iterations
        use_noise: Whether to use noisy simulation
        shots: Number of shots for noisy simulation
        
    Returns:
        Configured VQEEngine instance
    """
    config = VQEConfig(
        optimizer=optimizer,
        maxiter=maxiter,
        shots=shots,
        use_noise_model=use_noise
    )
    
    # Select appropriate estimator
    if use_noise and HAS_AER:
        estimator = AerEstimator()
    else:
        estimator = StatevectorEstimator()
    
    return VQEEngine(
        hamiltonian=hamiltonian,
        ansatz=ansatz,
        config=config,
        estimator=estimator
    )


def run_vqe_comparison(
    hamiltonian: SparsePauliOp,
    ansatz: QuantumCircuit,
    optimizers: List[str] = None,
    maxiter: int = 100,
    n_runs: int = 3,
    seed: int = 42
) -> Dict[str, List[VQEResult]]:
    """Run VQE with multiple optimizers for comparison.
    
    Args:
        hamiltonian: Qubit Hamiltonian
        ansatz: Parameterized circuit
        optimizers: List of optimizer names to compare
        maxiter: Maximum iterations per run
        n_runs: Number of runs per optimizer
        seed: Random seed for reproducibility
        
    Returns:
        Dictionary mapping optimizer names to lists of results
    """
    if optimizers is None:
        optimizers = ['COBYLA', 'SPSA', 'NELDER-MEAD', 'POWELL']
    
    results = {}
    np.random.seed(seed)
    
    for opt_name in optimizers:
        results[opt_name] = []
        
        for run in range(n_runs):
            config = VQEConfig(optimizer=opt_name, maxiter=maxiter)
            engine = VQEEngine(hamiltonian, ansatz, config=config)
            
            # Random initial parameters
            init_params = np.random.uniform(-0.1, 0.1, ansatz.num_parameters)
            
            try:
                result = engine.run(initial_parameters=init_params)
                results[opt_name].append(result)
            except Exception as e:
                warnings.warn(f"Run {run} with {opt_name} failed: {e}")
    
    return results