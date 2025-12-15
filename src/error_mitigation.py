"""
Error Mitigation Module

Implements error mitigation strategies for NISQ quantum simulations:
- Zero-Noise Extrapolation (ZNE)
- Symmetry Verification
- Dynamical Decoupling
- Combined mitigation pipelines

These techniques are critical for obtaining reliable results from
near-term quantum hardware with significant noise.

References:
    - Temme et al., Phys. Rev. Lett. 119, 180509 (2017) - ZNE
    - Bonet-Monroig et al., Phys. Rev. A 98, 062339 (2018) - Symmetry verification
    - Pokharel et al., Phys. Rev. Lett. 121, 220502 (2018) - Dynamical decoupling
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import List, Tuple, Optional, Dict, Callable, Any, Literal
import numpy as np
from scipy.optimize import curve_fit
import warnings

from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister
from qiskit.circuit import Barrier
from qiskit.quantum_info import SparsePauliOp
from qiskit.primitives import StatevectorEstimator

# Try importing Qiskit Aer for noisy simulation
try:
    from qiskit_aer import AerSimulator
    from qiskit_aer.noise import NoiseModel, depolarizing_error, thermal_relaxation_error
    HAS_AER = True
except ImportError:
    HAS_AER = False


@dataclass
class AQTNoiseModel:
    """Noise model based on AQT hardware specifications.
    
    Default values from AQT documentation:
        - T1, T2 ~ 100 μs
        - Single-qubit gate error: 5×10⁻⁴
        - Two-qubit gate error: 0.5-1%
    """
    
    t1: float = 100e-6  # T1 relaxation time (seconds)
    t2: float = 100e-6  # T2 dephasing time (seconds)
    single_qubit_error: float = 5e-4
    two_qubit_error: float = 0.01
    readout_error: float = 0.05
    gate_time_1q: float = 40e-9  # Single-qubit gate time
    gate_time_2q: float = 200e-9  # Two-qubit gate time
    
    def build_noise_model(self) -> Optional[Any]:
        """Build Qiskit Aer noise model.
        
        Returns:
            NoiseModel instance or None if Aer not available
        """
        if not HAS_AER:
            warnings.warn("qiskit-aer not installed, returning None")
            return None
        
        noise_model = NoiseModel()
        
        # Single-qubit depolarizing error
        error_1q = depolarizing_error(self.single_qubit_error, 1)
        noise_model.add_all_qubit_quantum_error(error_1q, ['sx', 'x', 'rx', 'ry', 'rz'])
        
        # Two-qubit depolarizing error
        error_2q = depolarizing_error(self.two_qubit_error, 2)
        noise_model.add_all_qubit_quantum_error(
            error_2q, 
            ['cx', 'cz', 'swap', 'rzz', 'rxx', 'ryy']
        )
        
        # Thermal relaxation (optional, more realistic)
        # error_thermal = thermal_relaxation_error(
        #     self.t1, self.t2, self.gate_time_1q
        # )
        
        return noise_model


@dataclass
class ZNEResult:
    """Results from Zero-Noise Extrapolation.
    
    Attributes:
        extrapolated_value: Value extrapolated to zero noise
        raw_values: Values at each noise scale
        noise_scales: Noise scaling factors used
        fit_parameters: Parameters of the extrapolation fit
        fit_function: Type of fit function used
        std_error: Standard error of extrapolation
    """
    
    extrapolated_value: float
    raw_values: List[float]
    noise_scales: List[float]
    fit_parameters: np.ndarray
    fit_function: str
    std_error: Optional[float] = None
    
    def __str__(self) -> str:
        return (
            f"ZNE Result:\n"
            f"  Extrapolated Value: {self.extrapolated_value:.8f}\n"
            f"  Raw Values: {[f'{v:.6f}' for v in self.raw_values]}\n"
            f"  Noise Scales: {self.noise_scales}\n"
            f"  Fit: {self.fit_function}"
        )


class ZeroNoiseExtrapolator:
    """Zero-Noise Extrapolation (ZNE) implementation.
    
    ZNE works by:
    1. Running the circuit at multiple noise levels
    2. Fitting the results to a model (linear, polynomial, exponential)
    3. Extrapolating to the zero-noise limit
    
    Noise scaling is achieved by inserting identity gate pairs,
    which maintain the logical operation but increase the effective
    noise level.
    
    Example:
        >>> zne = ZeroNoiseExtrapolator(noise_scales=[1, 2, 3])
        >>> result = zne.extrapolate(circuit, hamiltonian, estimator)
        >>> print(f"Mitigated energy: {result.extrapolated_value}")
    """
    
    def __init__(
        self,
        noise_scales: List[float] = None,
        fit_type: Literal['linear', 'quadratic', 'exponential', 'richardson'] = 'quadratic',
        folding_method: Literal['circuit', 'gate'] = 'circuit'
    ):
        """Initialize ZNE extrapolator.
        
        Args:
            noise_scales: Noise scaling factors (default [1, 2, 3])
            fit_type: Type of extrapolation fit
            folding_method: How to scale noise ('circuit' or 'gate')
        """
        self.noise_scales = noise_scales or [1.0, 2.0, 3.0]
        self.fit_type = fit_type
        self.folding_method = folding_method
    
    def scale_circuit(
        self, 
        circuit: QuantumCircuit, 
        scale_factor: float
    ) -> QuantumCircuit:
        """Scale circuit noise by inserting identity pairs.
        
        For scale factor n, each gate G is replaced by G(G†G)^(n-1).
        
        Args:
            circuit: Original circuit
            scale_factor: Noise scaling factor (integer ≥ 1)
            
        Returns:
            Scaled circuit
        """
        if scale_factor == 1:
            return circuit.copy()
        
        n = int(scale_factor)
        if n != scale_factor:
            warnings.warn(f"Rounding scale factor {scale_factor} to {n}")
        
        if self.folding_method == 'circuit':
            return self._fold_circuit(circuit, n)
        else:
            return self._fold_gates(circuit, n)
    
    def _fold_circuit(
        self, 
        circuit: QuantumCircuit, 
        n: int
    ) -> QuantumCircuit:
        """Fold entire circuit n times: C → C(C†C)^(n-1)."""
        scaled = circuit.copy()
        
        for _ in range(n - 1):
            # Add inverse
            scaled.compose(circuit.inverse(), inplace=True)
            # Add original again
            scaled.compose(circuit, inplace=True)
        
        return scaled
    
    def _fold_gates(
        self, 
        circuit: QuantumCircuit, 
        n: int
    ) -> QuantumCircuit:
        """Fold individual gates: each G → G(G†G)^(n-1)."""
        scaled = QuantumCircuit(circuit.num_qubits, name=f'scaled_{n}x')
        
        for instruction in circuit.data:
            gate = instruction.operation
            qubits = instruction.qubits
            
            # Skip barriers and measurements
            if gate.name in ['barrier', 'measure']:
                if gate.name == 'barrier':
                    scaled.barrier(*qubits)
                continue
            
            # Apply original gate
            scaled.append(gate, qubits)
            
            # Insert (n-1) identity pairs
            for _ in range(n - 1):
                # G†
                scaled.append(gate.inverse(), qubits)
                # G
                scaled.append(gate, qubits)
        
        return scaled
    
    def _fit_and_extrapolate(
        self, 
        scales: np.ndarray, 
        values: np.ndarray
    ) -> Tuple[float, np.ndarray, Optional[float]]:
        """Fit data and extrapolate to zero noise.
        
        Args:
            scales: Noise scale factors
            values: Measured values at each scale
            
        Returns:
            Tuple of (extrapolated_value, fit_params, std_error)
        """
        if self.fit_type == 'linear':
            # y = a + b*x
            def func(x, a, b):
                return a + b * x
            popt, pcov = curve_fit(func, scales, values)
            extrapolated = popt[0]  # a at x=0
            std_error = np.sqrt(pcov[0, 0]) if pcov is not None else None
            
        elif self.fit_type == 'quadratic':
            # y = a + b*x + c*x²
            def func(x, a, b, c):
                return a + b * x + c * x**2
            popt, pcov = curve_fit(func, scales, values)
            extrapolated = popt[0]
            std_error = np.sqrt(pcov[0, 0]) if pcov is not None else None
            
        elif self.fit_type == 'exponential':
            # y = a * exp(b*x) + c
            def func(x, a, b, c):
                return a * np.exp(b * x) + c
            try:
                popt, pcov = curve_fit(func, scales, values, 
                                       p0=[1, -0.1, values[-1]],
                                       maxfev=5000)
                extrapolated = popt[0] + popt[2]  # a + c at x=0
                std_error = None  # Complex error propagation
            except RuntimeError:
                warnings.warn("Exponential fit failed, falling back to linear")
                return self._fit_and_extrapolate_linear(scales, values)
                
        elif self.fit_type == 'richardson':
            # Richardson extrapolation
            extrapolated = self._richardson_extrapolate(scales, values)
            popt = np.array([extrapolated])
            std_error = None
        
        else:
            raise ValueError(f"Unknown fit type: {self.fit_type}")
        
        return extrapolated, popt, std_error
    
    def _richardson_extrapolate(
        self, 
        scales: np.ndarray, 
        values: np.ndarray
    ) -> float:
        """Richardson extrapolation.
        
        For three points, uses the formula:
        E(0) = (λ₂²E₁ - λ₂²E₂ - λ₁²E₁ + λ₁²E₃) / ((λ₂² - 1)(λ₁² - λ₂²) + ...)
        
        Simplified version using polynomial fitting.
        """
        # Use polynomial fit and evaluate at 0
        degree = min(len(scales) - 1, 2)
        coeffs = np.polyfit(scales, values, degree)
        return np.polyval(coeffs, 0)
    
    def extrapolate(
        self,
        circuit: QuantumCircuit,
        hamiltonian: SparsePauliOp,
        estimator: Any,
        parameters: Optional[np.ndarray] = None
    ) -> ZNEResult:
        """Run ZNE extrapolation.
        
        Args:
            circuit: Parameterized circuit
            hamiltonian: Observable to measure
            estimator: Qiskit estimator primitive
            parameters: Parameter values (if circuit is parameterized)
            
        Returns:
            ZNEResult with extrapolated value
        """
        raw_values = []
        
        for scale in self.noise_scales:
            # Scale the circuit
            scaled_circuit = self.scale_circuit(circuit, scale)
            
            # Run estimation
            if parameters is not None:
                # For parameterized circuits, we need to handle scaling carefully
                # The parameter count might change with folding
                if scaled_circuit.num_parameters == len(parameters):
                    pub = (scaled_circuit, hamiltonian, parameters)
                else:
                    # For circuit folding, parameters repeat
                    n_repeats = int(2 * scale - 1)
                    extended_params = np.tile(parameters, n_repeats)
                    pub = (scaled_circuit, hamiltonian, extended_params[:scaled_circuit.num_parameters])
            else:
                pub = (scaled_circuit, hamiltonian)
            
            job = estimator.run([pub])
            result = job.result()
            
            # Handle various return types: scalar, 0-d array, or 1-d array
            energy = result[0].data.evs
            energy = float(np.asarray(energy).flat[0])
            raw_values.append(energy)
        
        # Fit and extrapolate
        scales_arr = np.array(self.noise_scales)
        values_arr = np.array(raw_values)
        
        extrapolated, fit_params, std_error = self._fit_and_extrapolate(
            scales_arr, values_arr
        )
        
        return ZNEResult(
            extrapolated_value=extrapolated,
            raw_values=raw_values,
            noise_scales=self.noise_scales,
            fit_parameters=fit_params,
            fit_function=self.fit_type,
            std_error=std_error
        )


@dataclass 
class SymmetryVerificationResult:
    """Results from symmetry verification.
    
    Attributes:
        verified_value: Value after post-selection
        raw_value: Value before verification
        acceptance_rate: Fraction of shots passing verification
        symmetry_eigenvalue: Expected eigenvalue of symmetry operator
    """
    
    verified_value: float
    raw_value: float
    acceptance_rate: float
    symmetry_eigenvalue: int
    
    def __str__(self) -> str:
        return (
            f"Symmetry Verification:\n"
            f"  Verified Value: {self.verified_value:.8f}\n"
            f"  Raw Value: {self.raw_value:.8f}\n"
            f"  Acceptance Rate: {self.acceptance_rate:.2%}"
        )


class SymmetryVerifier:
    """Symmetry verification for error mitigation.
    
    Uses ancilla qubits to check whether the quantum state
    satisfies expected symmetries. Results that violate
    symmetries are discarded (post-selection).
    
    Common symmetries for Hubbard model:
    - Particle number conservation
    - Spin z-component conservation
    - Translation invariance (for periodic systems)
    """
    
    def __init__(
        self,
        n_qubits: int,
        symmetry_type: Literal['particle_number', 'parity', 'translation', 'custom'] = 'parity'
    ):
        """Initialize symmetry verifier.
        
        Args:
            n_qubits: Number of system qubits
            symmetry_type: Type of symmetry to verify
        """
        self.n_qubits = n_qubits
        self.symmetry_type = symmetry_type
    
    def add_verification_circuit(
        self,
        circuit: QuantumCircuit,
        expected_eigenvalue: int = 0
    ) -> QuantumCircuit:
        """Add symmetry verification to circuit.
        
        Args:
            circuit: Original circuit
            expected_eigenvalue: Expected measurement outcome of ancilla
            
        Returns:
            Circuit with ancilla qubits for verification
        """
        if self.symmetry_type == 'parity':
            return self._add_parity_check(circuit, expected_eigenvalue)
        elif self.symmetry_type == 'particle_number':
            return self._add_particle_number_check(circuit, expected_eigenvalue)
        elif self.symmetry_type == 'translation':
            return self._add_translation_check(circuit)
        else:
            raise ValueError(f"Unknown symmetry type: {self.symmetry_type}")
    
    def _add_parity_check(
        self,
        circuit: QuantumCircuit,
        expected: int
    ) -> QuantumCircuit:
        """Add global parity check (Z⊗Z⊗...⊗Z eigenvalue)."""
        n_sys = self.n_qubits
        
        # Create new circuit with ancilla
        qr_sys = QuantumRegister(n_sys, 'sys')
        qr_anc = QuantumRegister(1, 'anc')
        cr = ClassicalRegister(1, 'check')
        
        new_circuit = QuantumCircuit(qr_sys, qr_anc, cr)
        
        # Copy original circuit
        for instruction in circuit.data:
            new_circuit.append(
                instruction.operation,
                [qr_sys[q.index] for q in instruction.qubits],
                []
            )
        
        # Add parity measurement: CNOT from each system qubit to ancilla
        for i in range(n_sys):
            new_circuit.cx(qr_sys[i], qr_anc[0])
        
        # Measure ancilla
        new_circuit.measure(qr_anc[0], cr[0])
        
        return new_circuit
    
    def _add_particle_number_check(
        self,
        circuit: QuantumCircuit,
        expected_particles: int
    ) -> QuantumCircuit:
        """Add particle number conservation check.
        
        For fermionic systems, counts total occupation (sum of Z operators).
        """
        n_sys = self.n_qubits
        n_anc = int(np.ceil(np.log2(n_sys + 1)))  # Enough ancillas for counting
        
        qr_sys = QuantumRegister(n_sys, 'sys')
        qr_anc = QuantumRegister(n_anc, 'anc')
        cr = ClassicalRegister(n_anc, 'count')
        
        new_circuit = QuantumCircuit(qr_sys, qr_anc, cr)
        
        # Copy original circuit
        for instruction in circuit.data:
            if hasattr(instruction.qubits[0], 'index'):
                new_circuit.append(
                    instruction.operation,
                    [qr_sys[q.index] for q in instruction.qubits],
                    []
                )
        
        # Simplified particle counting (parity-based)
        # Full implementation would use quantum counting
        for i in range(min(n_sys, n_anc)):
            new_circuit.cx(qr_sys[i], qr_anc[i % n_anc])
        
        new_circuit.measure(qr_anc, cr)
        
        return new_circuit
    
    def _add_translation_check(self, circuit: QuantumCircuit) -> QuantumCircuit:
        """Add translation symmetry check for ring topology."""
        n_sys = self.n_qubits
        
        qr_sys = QuantumRegister(n_sys, 'sys')
        qr_anc = QuantumRegister(1, 'anc')
        cr = ClassicalRegister(1, 'trans')
        
        new_circuit = QuantumCircuit(qr_sys, qr_anc, cr)
        
        # Copy original circuit
        for instruction in circuit.data:
            new_circuit.append(
                instruction.operation,
                [qr_sys[q.index] for q in instruction.qubits],
                []
            )
        
        # Translation check: compare adjacent qubits
        # T|ψ⟩ = |ψ⟩ implies certain correlation patterns
        for i in range(n_sys):
            j = (i + 1) % n_sys
            new_circuit.cx(qr_sys[i], qr_anc[0])
            new_circuit.cx(qr_sys[j], qr_anc[0])
        
        new_circuit.measure(qr_anc[0], cr[0])
        
        return new_circuit
    
    def post_select(
        self,
        counts: Dict[str, int],
        expected_ancilla: str = '0'
    ) -> Tuple[Dict[str, int], float]:
        """Post-select measurement results on ancilla outcome.
        
        Args:
            counts: Measurement counts dictionary
            expected_ancilla: Expected ancilla measurement
            
        Returns:
            Tuple of (filtered_counts, acceptance_rate)
        """
        filtered = {}
        total_accepted = 0
        total_counts = sum(counts.values())
        
        for bitstring, count in counts.items():
            # Ancilla bits are at the end of the bitstring
            ancilla_bits = bitstring.split()[0] if ' ' in bitstring else bitstring[-1]
            
            if ancilla_bits == expected_ancilla:
                # Remove ancilla from result
                system_bits = bitstring[:-len(expected_ancilla)]
                filtered[system_bits] = filtered.get(system_bits, 0) + count
                total_accepted += count
        
        acceptance_rate = total_accepted / total_counts if total_counts > 0 else 0
        
        return filtered, acceptance_rate


class DynamicalDecoupler:
    """Dynamical decoupling for decoherence suppression.
    
    Inserts pulse sequences during idle times to refocus
    qubit states and suppress low-frequency noise.
    
    Common sequences:
    - CPMG: π pulses at regular intervals
    - XY4: X-Y-X-Y sequence for symmetric error cancellation
    - Uhrig: Optimized timing for bang-bang control
    """
    
    def __init__(
        self,
        sequence_type: Literal['cpmg', 'xy4', 'uhrig'] = 'xy4',
        n_pulses: int = 4
    ):
        """Initialize dynamical decoupler.
        
        Args:
            sequence_type: Type of DD sequence
            n_pulses: Number of refocusing pulses
        """
        self.sequence_type = sequence_type
        self.n_pulses = n_pulses
    
    def get_dd_sequence(self) -> List[str]:
        """Get the dynamical decoupling pulse sequence.
        
        Returns:
            List of gate names in sequence
        """
        if self.sequence_type == 'cpmg':
            return ['x'] * self.n_pulses
        
        elif self.sequence_type == 'xy4':
            # XY4: X-Y-X-Y pattern
            base = ['x', 'y', 'x', 'y']
            n_repeats = (self.n_pulses + 3) // 4
            return (base * n_repeats)[:self.n_pulses]
        
        elif self.sequence_type == 'uhrig':
            # Uhrig DD: X pulses at optimized times
            # Returns same gates but timing differs
            return ['x'] * self.n_pulses
        
        else:
            raise ValueError(f"Unknown sequence type: {self.sequence_type}")
    
    def add_dd_to_circuit(
        self,
        circuit: QuantumCircuit,
        idle_qubits: Optional[List[int]] = None
    ) -> QuantumCircuit:
        """Add dynamical decoupling to idle periods.
        
        This is a simplified implementation. For production use,
        consider Qiskit's PadDynamicalDecoupling pass.
        
        Args:
            circuit: Original circuit
            idle_qubits: Qubits to apply DD (default: all)
            
        Returns:
            Circuit with DD sequences inserted
        """
        if idle_qubits is None:
            idle_qubits = list(range(circuit.num_qubits))
        
        dd_sequence = self.get_dd_sequence()
        new_circuit = circuit.copy()
        
        # Simple approach: add DD after each barrier
        # More sophisticated: analyze circuit scheduling
        
        # Find barrier locations
        barrier_indices = []
        for i, instruction in enumerate(circuit.data):
            if instruction.operation.name == 'barrier':
                barrier_indices.append(i)
        
        # Insert DD sequences after barriers
        offset = 0
        for idx in barrier_indices:
            insert_pos = idx + offset + 1
            
            for qubit in idle_qubits:
                for gate in dd_sequence:
                    if gate == 'x':
                        new_circuit.x(qubit)
                    elif gate == 'y':
                        new_circuit.y(qubit)
                    offset += 1
        
        return new_circuit


@dataclass
class MitigationResult:
    """Combined result from error mitigation pipeline.
    
    Attributes:
        mitigated_value: Final mitigated value
        raw_value: Unmitigated value
        zne_result: ZNE result (if applied)
        symmetry_result: Symmetry verification result (if applied)
        improvement_factor: Ratio of error reduction
    """
    
    mitigated_value: float
    raw_value: float
    zne_result: Optional[ZNEResult] = None
    symmetry_result: Optional[SymmetryVerificationResult] = None
    improvement_factor: float = 1.0
    
    def __str__(self) -> str:
        return (
            f"Mitigation Result:\n"
            f"  Mitigated Value: {self.mitigated_value:.8f}\n"
            f"  Raw Value: {self.raw_value:.8f}\n"
            f"  Improvement: {self.improvement_factor:.2f}x"
        )


class ErrorMitigationPipeline:
    """Combined error mitigation pipeline.
    
    Applies multiple mitigation strategies in sequence:
    1. Dynamical decoupling (circuit modification)
    2. Zero-noise extrapolation
    3. Symmetry verification (post-selection)
    """
    
    def __init__(
        self,
        use_zne: bool = True,
        use_symmetry: bool = False,
        use_dd: bool = True,
        zne_scales: List[float] = None,
        zne_fit: str = 'quadratic',
        symmetry_type: str = 'parity',
        dd_sequence: str = 'xy4'
    ):
        """Initialize mitigation pipeline.
        
        Args:
            use_zne: Apply zero-noise extrapolation
            use_symmetry: Apply symmetry verification
            use_dd: Apply dynamical decoupling
            zne_scales: Noise scales for ZNE
            zne_fit: Fit type for ZNE
            symmetry_type: Type of symmetry check
            dd_sequence: DD pulse sequence type
        """
        self.use_zne = use_zne
        self.use_symmetry = use_symmetry
        self.use_dd = use_dd
        
        if use_zne:
            self.zne = ZeroNoiseExtrapolator(
                noise_scales=zne_scales or [1, 2, 3],
                fit_type=zne_fit
            )
        
        if use_dd:
            self.dd = DynamicalDecoupler(sequence_type=dd_sequence)
    
    def run(
        self,
        circuit: QuantumCircuit,
        hamiltonian: SparsePauliOp,
        estimator: Any,
        parameters: Optional[np.ndarray] = None,
        reference_value: Optional[float] = None
    ) -> MitigationResult:
        """Run the full mitigation pipeline.
        
        Args:
            circuit: Quantum circuit
            hamiltonian: Observable to measure
            estimator: Qiskit estimator
            parameters: Circuit parameters
            reference_value: Known exact value for comparison
            
        Returns:
            MitigationResult with all mitigation data
        """
        working_circuit = circuit.copy()
        
        # Step 1: Add dynamical decoupling
        if self.use_dd:
            working_circuit = self.dd.add_dd_to_circuit(working_circuit)
        
        # Get raw value
        if parameters is not None:
            pub = (working_circuit, hamiltonian, parameters)
        else:
            pub = (working_circuit, hamiltonian)
        
        job = estimator.run([pub])
        result = job.result()
        raw_value = float(np.asarray(result[0].data.evs).flat[0])
        
        # Step 2: Zero-noise extrapolation
        zne_result = None
        mitigated_value = raw_value
        
        if self.use_zne:
            zne_result = self.zne.extrapolate(
                working_circuit, hamiltonian, estimator, parameters
            )
            mitigated_value = zne_result.extrapolated_value
        
        # Calculate improvement
        improvement = 1.0
        if reference_value is not None:
            raw_error = abs(raw_value - reference_value)
            mit_error = abs(mitigated_value - reference_value)
            if mit_error > 0:
                improvement = raw_error / mit_error
        
        return MitigationResult(
            mitigated_value=mitigated_value,
            raw_value=raw_value,
            zne_result=zne_result,
            symmetry_result=None,  # Would need sampler for post-selection
            improvement_factor=improvement
        )