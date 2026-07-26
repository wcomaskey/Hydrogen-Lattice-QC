"""
Ansatz Module for Hardware-Efficient Variational Circuits

This module provides variational quantum circuits optimized for AQT's
8-qubit ring topology. The circuits are designed to minimize SWAP overhead
by leveraging the native ring connectivity.

Circuit Types:
    - RingAnsatz: General-purpose hardware-efficient ansatz
    - HVAAnsatz: Hamiltonian Variational Ansatz for Hubbard model
    - UCCSD-like: Unitary coupled cluster inspired circuits

References:
    - Kandala et al., Nature 549, 242-246 (2017)
    - Barkoutsos et al., Phys. Rev. A 98, 022322 (2018)
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import List, Tuple, Optional, Literal, Union
import numpy as np
from qiskit import QuantumCircuit, QuantumRegister
from qiskit.circuit import Parameter, ParameterVector
from qiskit.circuit.library import (
    EfficientSU2,
    RealAmplitudes,
    TwoLocal,
    NLocal,
)
from qiskit.transpiler import CouplingMap


@dataclass
class AQTHardwareConfig:
    """Configuration for the Advanced Quantum Testbed (AQT) 8-qubit ring topology.

    AQT is LBL's Advanced Quantum Testbed (https://aqt.lbl.gov/), a superconducting
    transmon platform -- not Alpine Quantum Technologies, a separate trapped-ion company.

    Hardware specifications (source: Proposal/ErrorMitigation.md):
        - 8 transmon qubits in ring topology
        - T1, T2 ~ 100 μs
        - Resonance frequency: 5.2-5.8 GHz
        - CZ gate fidelity: 99.0-99.5% (default below uses the optimistic end)
        - SX gate fidelity: 99.95% (isolated)
        - CZ gate time: ~200 ns
        - SX (X90) gate time: ~20 ns
    """

    n_qubits: int = 8
    t1: float = 100e-6  # seconds
    t2: float = 100e-6  # seconds
    cz_fidelity: float = 0.995
    sx_fidelity: float = 0.9995
    cz_time: float = 200e-9  # seconds
    sx_time: float = 20e-9  # seconds
    
    @property
    def coupling_map(self) -> CouplingMap:
        """Return the ring topology coupling map."""
        return CouplingMap.from_ring(self.n_qubits)
    
    @property
    def ring_edges(self) -> List[Tuple[int, int]]:
        """Return edges in the ring topology."""
        edges = [(i, (i + 1) % self.n_qubits) for i in range(self.n_qubits)]
        return edges
    
    def max_circuit_depth(self, target_fidelity: float = 0.9) -> int:
        """Estimate maximum circuit depth for target fidelity.
        
        Based on error accumulation from CZ gates.
        """
        cz_error = 1 - self.cz_fidelity
        # F_total ≈ (1 - ε)^n_gates
        # n_gates = log(F_target) / log(1 - ε)
        n_gates = np.log(target_fidelity) / np.log(1 - cz_error)
        return int(n_gates)


def create_ring_coupling_map(n_qubits: int = 8) -> CouplingMap:
    """Create a ring topology coupling map.
    
    Args:
        n_qubits: Number of qubits in the ring
        
    Returns:
        CouplingMap with ring connectivity
    """
    return CouplingMap.from_ring(n_qubits)


@dataclass
class RingAnsatz:
    """Hardware-efficient ansatz for ring topology.
    
    This ansatz uses alternating layers of:
    1. Single-qubit rotations (Ry, Rz on each qubit)
    2. Two-qubit entangling gates (CZ) along ring edges
    
    The circular entanglement pattern matches AQT's hardware connectivity,
    requiring no SWAP gates.
    
    Attributes:
        n_qubits: Number of qubits (default 8 for AQT)
        n_layers: Number of variational layers
        rotation_gates: Single-qubit gates to use
        entanglement: Entanglement pattern ('circular', 'linear', 'full')
        skip_final_rotation: Whether to skip rotation layer after last entanglement
    """
    
    n_qubits: int = 8
    n_layers: int = 3
    rotation_gates: List[str] = field(default_factory=lambda: ['ry', 'rz'])
    entanglement: Literal['circular', 'linear', 'full'] = 'circular'
    skip_final_rotation: bool = False
    insert_barriers: bool = True
    
    def __post_init__(self):
        self._circuit: Optional[QuantumCircuit] = None
        self._parameters: Optional[ParameterVector] = None
    
    @property
    def n_parameters(self) -> int:
        """Total number of variational parameters."""
        n_rot = len(self.rotation_gates) * self.n_qubits
        n_rot_layers = self.n_layers + (0 if self.skip_final_rotation else 1)
        return n_rot * n_rot_layers
    
    def build(self) -> QuantumCircuit:
        """Build the ansatz circuit.
        
        Returns:
            QuantumCircuit with parameterized gates
        """
        if self._circuit is not None:
            return self._circuit
        
        qc = QuantumCircuit(self.n_qubits, name='RingAnsatz')
        self._parameters = ParameterVector('θ', self.n_parameters)
        param_idx = 0
        
        # Initial rotation layer
        param_idx = self._add_rotation_layer(qc, param_idx)
        
        for layer in range(self.n_layers):
            if self.insert_barriers:
                qc.barrier()
            
            # Entangling layer
            self._add_entangling_layer(qc, layer)
            
            if self.insert_barriers:
                qc.barrier()
            
            # Rotation layer (skip last if specified)
            if layer < self.n_layers - 1 or not self.skip_final_rotation:
                param_idx = self._add_rotation_layer(qc, param_idx)
        
        self._circuit = qc
        return qc
    
    def _add_rotation_layer(self, qc: QuantumCircuit, param_idx: int) -> int:
        """Add a layer of single-qubit rotations."""
        for qubit in range(self.n_qubits):
            for gate in self.rotation_gates:
                param = self._parameters[param_idx]
                if gate.lower() == 'ry':
                    qc.ry(param, qubit)
                elif gate.lower() == 'rz':
                    qc.rz(param, qubit)
                elif gate.lower() == 'rx':
                    qc.rx(param, qubit)
                param_idx += 1
        return param_idx
    
    def _add_entangling_layer(self, qc: QuantumCircuit, layer: int):
        """Add entangling gates based on topology."""
        if self.entanglement == 'circular':
            # Ring connectivity - matches AQT hardware
            for i in range(self.n_qubits):
                j = (i + 1) % self.n_qubits
                qc.cz(i, j)
        elif self.entanglement == 'linear':
            # Linear chain (no wrap-around)
            for i in range(self.n_qubits - 1):
                qc.cz(i, i + 1)
        elif self.entanglement == 'full':
            # All-to-all (requires SWAPs on ring hardware)
            for i in range(self.n_qubits):
                for j in range(i + 1, self.n_qubits):
                    qc.cz(i, j)
    
    @property
    def parameters(self) -> ParameterVector:
        """Get the parameter vector."""
        if self._parameters is None:
            self.build()
        return self._parameters
    
    @property
    def circuit(self) -> QuantumCircuit:
        """Get the built circuit."""
        return self.build()
    
    def bind_parameters(self, values: np.ndarray) -> QuantumCircuit:
        """Bind parameter values to circuit.
        
        Args:
            values: Array of parameter values
            
        Returns:
            Circuit with bound parameters
        """
        qc = self.build()
        param_dict = dict(zip(self._parameters, values))
        return qc.assign_parameters(param_dict)
    
    def get_initial_parameters(
        self,
        strategy: Literal['zeros', 'random', 'small_random'] = 'small_random',
        seed: Optional[int] = None
    ) -> np.ndarray:
        """Get initial parameter values.
        
        Args:
            strategy: Initialization strategy
            seed: Random seed for reproducibility
            
        Returns:
            Array of initial parameter values
        """
        if seed is not None:
            np.random.seed(seed)
        
        if strategy == 'zeros':
            return np.zeros(self.n_parameters)
        elif strategy == 'random':
            return np.random.uniform(0, 2 * np.pi, self.n_parameters)
        elif strategy == 'small_random':
            return np.random.uniform(-0.1, 0.1, self.n_parameters)
        else:
            raise ValueError(f"Unknown strategy: {strategy}")


@dataclass 
class HVAAnsatz:
    """Hamiltonian Variational Ansatz for Hubbard model.
    
    The HVA is structured to match the Hamiltonian's terms:
    - ZZ layers for interaction terms
    - XX+YY layers for hopping terms
    - Single-qubit mixing layers
    
    This structure often provides better convergence than generic
    hardware-efficient ansätze for physics problems.
    
    Attributes:
        n_qubits: Number of qubits
        n_layers: Number of HVA layers
        include_zz: Include ZZ interaction layers
        include_hopping: Include XX+YY hopping layers
        include_mixing: Include single-qubit mixing layers
    """
    
    n_qubits: int = 8
    n_layers: int = 3
    include_zz: bool = True
    include_hopping: bool = True
    include_mixing: bool = True
    insert_barriers: bool = True
    
    def __post_init__(self):
        self._circuit: Optional[QuantumCircuit] = None
        self._parameters: Optional[ParameterVector] = None
    
    @property
    def n_parameters(self) -> int:
        """Total number of variational parameters."""
        n_params_per_layer = 0
        if self.include_zz:
            n_params_per_layer += 1  # One parameter for all ZZ gates
        if self.include_hopping:
            n_params_per_layer += 1  # One parameter for all XX+YY gates
        if self.include_mixing:
            n_params_per_layer += 1  # One parameter for all RX gates
        return n_params_per_layer * self.n_layers
    
    def build(self) -> QuantumCircuit:
        """Build the HVA circuit.
        
        Returns:
            QuantumCircuit with parameterized gates
        """
        if self._circuit is not None:
            return self._circuit
        
        qc = QuantumCircuit(self.n_qubits, name='HVA_Hubbard')
        self._parameters = ParameterVector('θ', self.n_parameters)
        param_idx = 0
        
        for layer in range(self.n_layers):
            # ZZ interaction layer
            if self.include_zz:
                theta_zz = self._parameters[param_idx]
                param_idx += 1
                for i in range(self.n_qubits):
                    j = (i + 1) % self.n_qubits
                    qc.rzz(theta_zz, i, j)
                if self.insert_barriers:
                    qc.barrier()
            
            # XX + YY hopping layer
            if self.include_hopping:
                theta_hop = self._parameters[param_idx]
                param_idx += 1
                for i in range(self.n_qubits):
                    j = (i + 1) % self.n_qubits
                    qc.rxx(theta_hop, i, j)
                    qc.ryy(theta_hop, i, j)
                if self.insert_barriers:
                    qc.barrier()
            
            # Single-qubit mixing layer
            if self.include_mixing:
                theta_mix = self._parameters[param_idx]
                param_idx += 1
                for i in range(self.n_qubits):
                    qc.rx(theta_mix, i)
                if self.insert_barriers:
                    qc.barrier()
        
        self._circuit = qc
        return qc
    
    @property
    def parameters(self) -> ParameterVector:
        """Get the parameter vector."""
        if self._parameters is None:
            self.build()
        return self._parameters
    
    @property
    def circuit(self) -> QuantumCircuit:
        """Get the built circuit."""
        return self.build()
    
    def bind_parameters(self, values: np.ndarray) -> QuantumCircuit:
        """Bind parameter values to circuit."""
        qc = self.build()
        param_dict = dict(zip(self._parameters, values))
        return qc.assign_parameters(param_dict)
    
    def get_initial_parameters(
        self,
        strategy: Literal['zeros', 'random', 'small_random'] = 'small_random',
        seed: Optional[int] = None
    ) -> np.ndarray:
        """Get initial parameter values."""
        if seed is not None:
            np.random.seed(seed)
        
        if strategy == 'zeros':
            return np.zeros(self.n_parameters)
        elif strategy == 'random':
            return np.random.uniform(0, 2 * np.pi, self.n_parameters)
        elif strategy == 'small_random':
            return np.random.uniform(-0.1, 0.1, self.n_parameters)
        else:
            raise ValueError(f"Unknown strategy: {strategy}")


def create_hardware_efficient_ansatz(
    n_qubits: int = 8,
    n_layers: int = 3,
    rotation_gates: Optional[List[str]] = None,
    entanglement: str = 'circular',
    use_qiskit_library: bool = False
) -> Union[RingAnsatz, EfficientSU2]:
    """Create a hardware-efficient ansatz for ring topology.
    
    Args:
        n_qubits: Number of qubits
        n_layers: Number of variational layers
        rotation_gates: List of rotation gates (default ['ry', 'rz'])
        entanglement: Entanglement pattern ('circular' for ring)
        use_qiskit_library: Use Qiskit's EfficientSU2 instead of custom
        
    Returns:
        Ansatz circuit or builder
        
    Example:
        >>> ansatz = create_hardware_efficient_ansatz(8, 3, entanglement='circular')
        >>> circuit = ansatz.build()
    """
    if rotation_gates is None:
        rotation_gates = ['ry', 'rz']
    
    if use_qiskit_library:
        return EfficientSU2(
            num_qubits=n_qubits,
            su2_gates=rotation_gates,
            entanglement=entanglement,
            reps=n_layers,
            skip_final_rotation_layer=False
        )
    else:
        return RingAnsatz(
            n_qubits=n_qubits,
            n_layers=n_layers,
            rotation_gates=rotation_gates,
            entanglement=entanglement
        )


def create_hva_ansatz(
    n_qubits: int = 8,
    n_layers: int = 3,
    include_zz: bool = True,
    include_hopping: bool = True,
    include_mixing: bool = True
) -> HVAAnsatz:
    """Create a Hamiltonian Variational Ansatz for Hubbard model.
    
    Args:
        n_qubits: Number of qubits
        n_layers: Number of HVA layers
        include_zz: Include ZZ interaction layers
        include_hopping: Include XX+YY hopping layers
        include_mixing: Include single-qubit mixing
        
    Returns:
        HVAAnsatz instance
        
    Example:
        >>> hva = create_hva_ansatz(8, 4)
        >>> circuit = hva.build()
    """
    return HVAAnsatz(
        n_qubits=n_qubits,
        n_layers=n_layers,
        include_zz=include_zz,
        include_hopping=include_hopping,
        include_mixing=include_mixing
    )


def create_initial_state_circuit(
    n_qubits: int = 8,
    n_particles: Optional[int] = None,
    state_type: Literal['vacuum', 'neel', 'half_filling', 'custom'] = 'half_filling'
) -> QuantumCircuit:
    """Create an initial state preparation circuit.
    
    Args:
        n_qubits: Number of qubits
        n_particles: Number of particles (for custom states)
        state_type: Type of initial state
        
    Returns:
        QuantumCircuit preparing the initial state
    """
    qc = QuantumCircuit(n_qubits, name='InitialState')
    
    if state_type == 'vacuum':
        # All qubits in |0⟩ - no gates needed
        pass
    
    elif state_type == 'neel':
        # Antiferromagnetic Néel state: |0101...⟩
        for i in range(0, n_qubits, 2):
            qc.x(i)
    
    elif state_type == 'half_filling':
        # Half-filling: first n/2 qubits excited
        for i in range(n_qubits // 2):
            qc.x(i)
    
    elif state_type == 'custom' and n_particles is not None:
        # Custom number of particles
        for i in range(min(n_particles, n_qubits)):
            qc.x(i)
    
    return qc


def analyze_circuit_resources(
    circuit: QuantumCircuit,
    hardware_config: Optional[AQTHardwareConfig] = None
) -> dict:
    """Analyze circuit resources and estimate hardware performance.
    
    Args:
        circuit: Circuit to analyze
        hardware_config: Hardware configuration (default AQT specs)
        
    Returns:
        Dictionary with resource analysis
    """
    if hardware_config is None:
        hardware_config = AQTHardwareConfig()
    
    # Count gates
    ops = circuit.count_ops()
    
    # Identify two-qubit gates
    two_qubit_gates = ['cx', 'cz', 'swap', 'rzz', 'rxx', 'ryy', 'ecr']
    n_2q_gates = sum(ops.get(g, 0) for g in two_qubit_gates)
    
    # Estimate circuit time
    n_1q_gates = sum(v for k, v in ops.items() if k not in two_qubit_gates and k != 'barrier')
    total_time = n_1q_gates * hardware_config.sx_time + n_2q_gates * hardware_config.cz_time
    
    # Estimate fidelity
    fidelity_1q = hardware_config.sx_fidelity ** n_1q_gates
    fidelity_2q = hardware_config.cz_fidelity ** n_2q_gates
    estimated_fidelity = fidelity_1q * fidelity_2q
    
    # Check if within coherence time
    within_coherence = total_time < min(hardware_config.t1, hardware_config.t2)
    
    return {
        'n_qubits': circuit.num_qubits,
        'depth': circuit.depth(),
        'n_parameters': circuit.num_parameters,
        'gate_counts': dict(ops),
        'n_single_qubit_gates': n_1q_gates,
        'n_two_qubit_gates': n_2q_gates,
        'estimated_time_ns': total_time * 1e9,
        'estimated_fidelity': estimated_fidelity,
        'within_coherence': within_coherence,
        'coherence_fraction': total_time / min(hardware_config.t1, hardware_config.t2),
    }
