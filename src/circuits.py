"""Real-time evolution circuits for lattice-Dirac / gauge-field Hamiltonians.

Trotterised evolution e^{-iHt} for a qubit Hamiltonian, targeted at near-term
hardware. Real-time dynamics is the regime where classical Monte Carlo has an
unavoidable sign problem, and unlike a variational loop it spends the device's
depth budget rather than its shot budget.

Typical use::

    from src.hamiltonian import (create_honeycomb_geometry, HubbardHamiltonian,
                                 HubbardParameters, dirac_point_twist)
    from src.circuits import trotter_circuit, analyze_trotter_resources

    geom = create_honeycomb_geometry(2, 3, periodic=True)      # 12 sites
    H = HubbardHamiltonian(geometry=geom,
                           params=HubbardParameters(t=1.0, U=0.0),
                           spinless=True,                       # 12 qubits
                           gauge_field=dirac_point_twist(2, 3)) # sample K
    op = H.to_qubit_operator('jordan_wigner')
    qc = trotter_circuit(op, time=1.0, n_steps=4)
"""

from __future__ import annotations
from typing import Dict, List, Optional, Sequence, Any
import numpy as np

from qiskit import QuantumCircuit, transpile
from qiskit.circuit.library import PauliEvolutionGate
from qiskit.quantum_info import SparsePauliOp, Statevector
from qiskit.synthesis import LieTrotter, SuzukiTrotter
from qiskit.transpiler import CouplingMap

#: Basis assumed for superconducting hardware (AQT and IBM both use it).
DEFAULT_BASIS = ('sx', 'rz', 'cz')


def trotter_step(
    hamiltonian: SparsePauliOp,
    dt: float,
    order: int = 1
) -> QuantumCircuit:
    """Circuit approximating e^{-i H dt} for a single step.

    Args:
        hamiltonian: Qubit Hamiltonian
        dt: Time step
        order: 1 for Lie-Trotter, or an even number for Suzuki-Trotter

    Returns:
        Circuit for one Trotter step

    Raises:
        ValueError: If order is neither 1 nor a positive even integer
    """
    if order == 1:
        synth: Any = LieTrotter(reps=1)
    elif order > 0 and order % 2 == 0:
        synth = SuzukiTrotter(order=order, reps=1)
    else:
        raise ValueError(f"order must be 1 or a positive even integer, got {order}")

    qc = QuantumCircuit(hamiltonian.num_qubits)
    qc.append(PauliEvolutionGate(hamiltonian, time=dt, synthesis=synth),
              range(hamiltonian.num_qubits))
    return qc.decompose(reps=6)


def trotter_circuit(
    hamiltonian: SparsePauliOp,
    time: float,
    n_steps: int,
    order: int = 1,
    initial_state: Optional[QuantumCircuit] = None
) -> QuantumCircuit:
    """Circuit approximating e^{-i H t} as n_steps Trotter steps.

    Args:
        hamiltonian: Qubit Hamiltonian
        time: Total evolution time
        n_steps: Number of Trotter steps (error falls as (t/n)^order)
        order: Trotter order, 1 or even
        initial_state: Optional state-preparation circuit prepended

    Returns:
        Evolution circuit

    Raises:
        ValueError: If n_steps < 1, or the initial state has the wrong width
    """
    if n_steps < 1:
        raise ValueError(f"n_steps must be >= 1, got {n_steps}")
    n = hamiltonian.num_qubits
    if initial_state is not None and initial_state.num_qubits != n:
        raise ValueError(
            f"initial_state has {initial_state.num_qubits} qubits, "
            f"Hamiltonian has {n}"
        )

    qc = QuantumCircuit(n)
    if initial_state is not None:
        qc.compose(initial_state, inplace=True)
    step = trotter_step(hamiltonian, time / n_steps, order)
    for _ in range(n_steps):
        qc.compose(step, inplace=True)
    return qc


def occupation_state(n_qubits: int, occupied: Sequence[int]) -> QuantumCircuit:
    """Prepare a computational-basis state with the given orbitals occupied.

    Under Jordan-Wigner this is a Fock state -- the natural starting point for a
    quench: prepare a simple product state, evolve, watch it spread.

    Args:
        n_qubits: Circuit width
        occupied: Orbital indices to fill

    Returns:
        State-preparation circuit

    Raises:
        ValueError: If an index is out of range
    """
    qc = QuantumCircuit(n_qubits, name='init')
    for q in occupied:
        if not 0 <= q < n_qubits:
            raise ValueError(f"orbital {q} outside 0..{n_qubits - 1}")
        qc.x(q)
    return qc


def analyze_trotter_resources(
    hamiltonian: SparsePauliOp,
    n_steps: int = 1,
    order: int = 1,
    coupling_map: Optional[CouplingMap] = None,
    backend: Optional[Any] = None,
    basis_gates: Sequence[str] = DEFAULT_BASIS,
    optimization_level: int = 2,
    seed: int = 11
) -> Dict[str, Any]:
    """Transpile an evolution circuit and report what it costs on hardware.

    Pass ``backend`` for a real device (its coupling map, basis and calibration
    are used), or ``coupling_map`` for an idealised topology. With neither, the
    circuit is left with all-to-all connectivity.

    Args:
        hamiltonian: Qubit Hamiltonian
        n_steps: Trotter steps to include
        order: Trotter order
        coupling_map: Idealised topology
        backend: Hardware backend, overrides coupling_map
        basis_gates: Target basis, ignored when backend is given
        optimization_level: Transpiler effort
        seed: Transpiler seed, for reproducibility

    Returns:
        Dict with two_qubit_gates, depth, per-step figures, and n_terms
    """
    qc = trotter_circuit(hamiltonian, time=0.1 * n_steps, n_steps=n_steps, order=order)
    if backend is not None:
        t = transpile(qc, backend=backend,
                      optimization_level=optimization_level, seed_transpiler=seed)
    else:
        t = transpile(qc, coupling_map=coupling_map, basis_gates=list(basis_gates),
                      optimization_level=optimization_level, seed_transpiler=seed)

    two_q = sum(1 for inst in t.data if inst.operation.num_qubits == 2)
    return {
        'n_qubits': hamiltonian.num_qubits,
        'n_terms': len(hamiltonian),
        'n_steps': n_steps,
        'order': order,
        'two_qubit_gates': two_q,
        'two_qubit_gates_per_step': two_q / n_steps,
        'depth': t.depth(),
        'depth_per_step': t.depth() / n_steps,
    }


def trotter_steps_within_budget(
    hamiltonian: SparsePauliOp,
    two_qubit_fidelity: float,
    threshold: float = 0.5,
    **kwargs: Any
) -> Dict[str, Any]:
    """How many Trotter steps fit before gate fidelity falls below a threshold.

    Assumes independent two-qubit errors, so the circuit fidelity is
    ``fidelity ** n_gates``. Single-qubit error and decoherence are neglected --
    on the devices measured here two-qubit gate error dominates by a wide margin.

    Args:
        hamiltonian: Qubit Hamiltonian
        two_qubit_fidelity: Per-gate two-qubit fidelity
        threshold: Circuit fidelity floor
        **kwargs: Forwarded to :func:`analyze_trotter_resources`

    Returns:
        Dict with the per-step cost, the gate budget and the achievable steps

    Raises:
        ValueError: If the fidelity is not in (0, 1)
    """
    if not 0.0 < two_qubit_fidelity < 1.0:
        raise ValueError(f"fidelity must lie in (0, 1), got {two_qubit_fidelity}")
    res = analyze_trotter_resources(hamiltonian, n_steps=1, **kwargs)
    per_step = res['two_qubit_gates_per_step']
    budget = np.log(threshold) / np.log(two_qubit_fidelity)
    return {
        **res,
        'two_qubit_fidelity': two_qubit_fidelity,
        'gate_budget': budget,
        'max_steps': int(budget // per_step) if per_step else 0,
    }


def trotter_error(
    hamiltonian: SparsePauliOp,
    time: float,
    n_steps: int,
    order: int = 1,
    initial_state: Optional[QuantumCircuit] = None
) -> float:
    """Infidelity between the Trotterised and exact evolutions.

    Exact reference uses dense matrix exponentiation, so keep this to small
    systems -- it is a validation tool, not a production path.

    Args:
        hamiltonian: Qubit Hamiltonian
        time: Total evolution time
        n_steps: Trotter steps
        order: Trotter order
        initial_state: Optional starting state, defaults to |0...0>

    Returns:
        1 - |<exact|trotter>|^2
    """
    from scipy.linalg import expm

    n = hamiltonian.num_qubits
    psi0 = (Statevector.from_int(0, 2 ** n) if initial_state is None
            else Statevector(initial_state))
    exact = Statevector(expm(-1j * time * hamiltonian.to_matrix()) @ psi0.data)
    approx = psi0.evolve(trotter_circuit(hamiltonian, time, n_steps, order))
    return float(1.0 - abs(np.vdot(exact.data, approx.data)) ** 2)
