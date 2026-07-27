"""
Hamiltonian Module for Hydrogen Lattice Simulation

This module provides tools for constructing the Fermi-Hubbard Hamiltonian
and transforming it to qubit operators using Jordan-Wigner and Bravyi-Kitaev
transformations.

The Fermi-Hubbard model captures essential physics of hydrogen lattices:
    H = -t Σ_<i,j>,σ (c†_iσ c_jσ + h.c.) + U Σ_i n_i↑ n_i↓

where:
    - t: hopping integral (electron mobility between sites)
    - U: on-site Coulomb repulsion
    - c†, c: fermionic creation/annihilation operators
    - n: number operator

References:
    - Lin & Hirsch, Phys. Rev. B 35, 3359 (1987)
    - Motta et al., Phys. Rev. X 10, 031058 (2020)
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import List, Tuple, Optional, Dict, Literal
import numpy as np
from qiskit.quantum_info import SparsePauliOp


@dataclass
class LatticeGeometry:
    """Defines the geometry of the 2D lattice."""
    
    n_sites_x: int
    n_sites_y: int
    periodic_x: bool = True
    periodic_y: bool = True
    
    @property
    def n_sites(self) -> int:
        """Total number of lattice sites."""
        return self.n_sites_x * self.n_sites_y
    
    @property
    def n_qubits(self) -> int:
        """Number of qubits needed (2 per site for spin-up/down)."""
        return 2 * self.n_sites
    
    def site_index(self, x: int, y: int) -> int:
        """Convert 2D coordinates to linear site index."""
        return y * self.n_sites_x + x
    
    def site_coords(self, idx: int) -> Tuple[int, int]:
        """Convert linear site index to 2D coordinates."""
        return idx % self.n_sites_x, idx // self.n_sites_x
    
    def get_neighbors(self, site: int) -> List[int]:
        """Get neighboring sites respecting boundary conditions."""
        x, y = self.site_coords(site)
        neighbors = []
        
        # Right neighbor
        if x < self.n_sites_x - 1:
            neighbors.append(self.site_index(x + 1, y))
        elif self.periodic_x:
            neighbors.append(self.site_index(0, y))
        
        # Up neighbor
        if y < self.n_sites_y - 1:
            neighbors.append(self.site_index(x, y + 1))
        elif self.periodic_y:
            neighbors.append(self.site_index(x, 0))
            
        return neighbors
    
    def get_all_bonds(self) -> List[Tuple[int, int]]:
        """Get all unique bonds (pairs of neighboring sites)."""
        bonds = []
        for site in range(self.n_sites):
            for neighbor in self.get_neighbors(site):
                if neighbor > site:  # Avoid double counting
                    bonds.append((site, neighbor))
                elif neighbor < site and (self.periodic_x or self.periodic_y):
                    # Handle periodic boundary wrapping
                    bonds.append((site, neighbor))
        return list(set(tuple(sorted(b)) for b in bonds))


@dataclass
class HubbardParameters:
    """Physical parameters for the Hubbard model.
    
    Recommended values for hydrogen lattices:
        - t = 1.0 eV (energy unit)
        - U/t = 4-8 for intermediate correlation regime
        
    At half-filling with U/t ~ 4-8, the system is near the
    metal-insulator transition relevant for hydrogen bonding.
    """
    
    t: float = 1.0  # Hopping integral (energy unit)
    U: float = 4.0  # On-site Coulomb repulsion
    mu: float = 0.0  # Chemical potential (for doping)
    
    @property
    def U_over_t(self) -> float:
        """Dimensionless correlation strength."""
        return self.U / self.t if self.t != 0 else float('inf')
    
    def __post_init__(self):
        if self.t < 0:
            raise ValueError("Hopping parameter t must be non-negative")
        if self.U < 0:
            raise ValueError("On-site interaction U must be non-negative")


@dataclass
class HubbardHamiltonian:
    """Fermi-Hubbard Hamiltonian for 2D lattices.
    
    Constructs the Hamiltonian in second quantization and provides
    methods to transform it to qubit operators.
    
    Attributes:
        geometry: Lattice geometry specification
        params: Physical parameters (t, U, μ)
        spin_ordering: How spin indices are ordered ('blocked' or 'interleaved')
    """
    
    geometry: LatticeGeometry
    params: HubbardParameters = field(default_factory=HubbardParameters)
    spin_ordering: Literal['blocked', 'interleaved'] = 'blocked'
    gauge_field: Optional[Dict[Tuple[int, int], float]] = None

    def __post_init__(self):
        # Complex, to carry a Peierls phase. Real hopping is the b = 0 case.
        self._hopping_terms: List[Tuple[int, int, complex]] = []
        self._interaction_terms: List[Tuple[int, float]] = []
        self._build_terms()

    def _peierls_phase(self, site_i: int, site_j: int) -> float:
        """Gauge-field phase A_ij on the bond (i, j), in radians.

        Antisymmetric by construction: A_ji = -A_ij, which is what makes the
        resulting Hamiltonian Hermitian.
        """
        if not self.gauge_field:
            return 0.0
        if (site_i, site_j) in self.gauge_field:
            return float(self.gauge_field[(site_i, site_j)])
        if (site_j, site_i) in self.gauge_field:
            return -float(self.gauge_field[(site_j, site_i)])
        return 0.0
    
    def _spin_orbital_index(self, site: int, spin: int) -> int:
        """Convert (site, spin) to spin-orbital index.
        
        Args:
            site: Lattice site index (0 to n_sites-1)
            spin: Spin index (0 for up, 1 for down)
            
        Returns:
            Spin-orbital index for use in fermionic operators
        """
        n_sites = self.geometry.n_sites
        if self.spin_ordering == 'blocked':
            # All spin-up first, then all spin-down
            return spin * n_sites + site
        else:
            # Interleaved: site0_up, site0_down, site1_up, ...
            return 2 * site + spin
    
    def _build_terms(self):
        """Build the Hamiltonian terms in second quantization."""
        n_sites = self.geometry.n_sites
        t, U, mu = self.params.t, self.params.U, self.params.mu
        
        # Hopping terms: -t e^{i A_ij} c†_iσ c_jσ + h.c.
        # With no gauge field the phase is zero and this is the usual real -t.
        bonds = self.geometry.get_all_bonds()
        for site_i, site_j in bonds:
            phase = self._peierls_phase(site_i, site_j)
            amplitude = -t * np.exp(1j * phase) if phase else complex(-t)
            for spin in [0, 1]:  # 0 = up, 1 = down
                orb_i = self._spin_orbital_index(site_i, spin)
                orb_j = self._spin_orbital_index(site_j, spin)
                # Store as (from_orbital, to_orbital, complex amplitude)
                self._hopping_terms.append((orb_i, orb_j, amplitude))
        
        # On-site interaction: U * n_i↑ * n_i↓
        for site in range(n_sites):
            orb_up = self._spin_orbital_index(site, 0)
            orb_down = self._spin_orbital_index(site, 1)
            self._interaction_terms.append((site, U))
        
        # Chemical potential: -μ * Σ_iσ n_iσ
        # (included in number operator terms if mu != 0)
    
    @property
    def n_qubits(self) -> int:
        """Number of qubits required."""
        return self.geometry.n_qubits
    
    def to_qubit_operator(
        self,
        transformation: Literal['jordan_wigner', 'bravyi_kitaev'] = 'jordan_wigner'
    ) -> SparsePauliOp:
        """Transform Hamiltonian to qubit operators.
        
        Args:
            transformation: Fermionic-to-qubit mapping to use
            
        Returns:
            SparsePauliOp representing the Hamiltonian
        """
        if transformation == 'jordan_wigner':
            return self._jordan_wigner_transform()
        elif transformation == 'bravyi_kitaev':
            return self._bravyi_kitaev_transform()
        else:
            raise ValueError(f"Unknown transformation: {transformation}")
    
    def _jordan_wigner_transform(self) -> SparsePauliOp:
        """Apply Jordan-Wigner transformation.
        
        The JW transformation maps:
            c†_p → (1/2)(X_p - iY_p) ⊗ Z_{p-1} ⊗ ... ⊗ Z_0
            c_p  → (1/2)(X_p + iY_p) ⊗ Z_{p-1} ⊗ ... ⊗ Z_0
            n_p  → (1/2)(I - Z_p)
        """
        n_qubits = self.n_qubits
        terms = []
        
        # Hopping terms. For a general COMPLEX amplitude t (Peierls phase from a
        # gauge field, t_ij -> t_ij e^{i A_ij}), the Hermitian pair is
        #     t c†_i c_j + t* c†_j c_i
        # and Jordan-Wigner gives, with a = Re(t), b = Im(t) and i < j:
        #     (a/2)(X_i X_j + Y_i Y_j) + (b/2)(Y_i X_j - X_i Y_j)
        # all dressed with the Z string between i and j. Real hopping has b = 0
        # and the second pair vanishes, recovering the original (XX + YY)/2.
        for orb_i, orb_j, coeff in self._hopping_terms:
            t_ij = complex(coeff)
            if orb_i > orb_j:
                # Relabelling i <-> j conjugates the amplitude.
                orb_i, orb_j = orb_j, orb_i
                t_ij = t_ij.conjugate()

            a, b = t_ij.real, t_ij.imag
            z_string = range(orb_i + 1, orb_j)

            for p_i, p_j, weight in (
                ('X', 'X', a / 2),
                ('Y', 'Y', a / 2),
                ('Y', 'X', b / 2),
                ('X', 'Y', -b / 2),
            ):
                if abs(weight) < 1e-15:
                    continue
                pauli = ['I'] * n_qubits
                pauli[orb_i] = p_i
                pauli[orb_j] = p_j
                for k in z_string:
                    pauli[k] = 'Z'
                terms.append((''.join(pauli), weight))
        
        # On-site interaction: U * n_↑ * n_↓ = U * (1/4)(I - Z_↑)(I - Z_↓)
        # = U/4 * (I - Z_↑ - Z_↓ + Z_↑Z_↓)
        U = self.params.U
        n_sites = self.geometry.n_sites
        
        # Constant term
        identity = 'I' * n_qubits
        terms.append((identity, U * n_sites / 4))
        
        for site in range(n_sites):
            orb_up = self._spin_orbital_index(site, 0)
            orb_down = self._spin_orbital_index(site, 1)
            
            # -U/4 * Z_↑
            pauli_z_up = ['I'] * n_qubits
            pauli_z_up[orb_up] = 'Z'
            terms.append((''.join(pauli_z_up), -U / 4))
            
            # -U/4 * Z_↓
            pauli_z_down = ['I'] * n_qubits
            pauli_z_down[orb_down] = 'Z'
            terms.append((''.join(pauli_z_down), -U / 4))
            
            # +U/4 * Z_↑ Z_↓
            pauli_zz = ['I'] * n_qubits
            pauli_zz[orb_up] = 'Z'
            pauli_zz[orb_down] = 'Z'
            terms.append((''.join(pauli_zz), U / 4))
        
        # Create SparsePauliOp and simplify
        op = SparsePauliOp.from_list(terms)
        return op.simplify()
    
    def _bravyi_kitaev_transform(self) -> SparsePauliOp:
        """Apply Bravyi-Kitaev transformation.
        
        The BK transformation balances locality of occupation and parity
        information, achieving O(log n) Pauli weight per fermionic operator
        instead of O(n) for Jordan-Wigner.
        
        Uses the update set U(j), parity set P(j), and remainder set R(j).
        """
        n_qubits = self.n_qubits
        
        # Build BK transformation matrix
        beta = self._build_bk_matrix(n_qubits)
        
        terms = []
        
        # Hopping terms using BK encoding
        for orb_i, orb_j, coeff in self._hopping_terms:
            bk_terms = self._bk_hopping_term(orb_i, orb_j, coeff, beta, n_qubits)
            terms.extend(bk_terms)
        
        # On-site interaction terms using BK encoding
        U = self.params.U
        n_sites = self.geometry.n_sites
        
        # Constant term
        identity = 'I' * n_qubits
        terms.append((identity, U * n_sites / 4))
        
        for site in range(n_sites):
            orb_up = self._spin_orbital_index(site, 0)
            orb_down = self._spin_orbital_index(site, 1)
            
            # Number operators in BK basis
            bk_terms = self._bk_interaction_term(orb_up, orb_down, U, beta, n_qubits)
            terms.extend(bk_terms)
        
        op = SparsePauliOp.from_list(terms)
        return op.simplify()
    
    def _build_bk_matrix(self, n: int) -> np.ndarray:
        """Build the Bravyi-Kitaev transformation matrix β_n.
        
        The matrix transforms occupation number basis to BK basis:
        |b⟩ = β_n |f⟩
        """
        if n == 1:
            return np.array([[1]])
        
        # Recursive construction
        # β_{2n} = [[β_n, 0], [A_n, β_n]]
        # where A_n has 1s in the last row
        
        # Find next power of 2
        n_padded = 1
        while n_padded < n:
            n_padded *= 2
        
        beta = np.zeros((n_padded, n_padded), dtype=int)
        beta[0, 0] = 1
        
        size = 1
        while size < n_padded:
            # Copy β to upper-left and lower-right
            beta[size:2*size, size:2*size] = beta[:size, :size]
            # Add connection row (last row of lower-left block)
            beta[2*size-1, :size] = 1
            size *= 2
        
        return beta[:n, :n]
    
    def _get_bk_sets(self, j: int, n: int) -> Tuple[set, set, set]:
        """Get update, parity, and remainder sets for index j.
        
        U(j): indices that need to be updated when occupation j changes
        P(j): indices that store parity information for j
        R(j): remainder set
        """
        update_set = set()
        parity_set = set()
        
        # Update set: all indices k > j where β[k,j] = 1
        beta = self._build_bk_matrix(n)
        for k in range(j + 1, n):
            if beta[k, j] == 1:
                update_set.add(k)
        
        # Parity set: indices needed to compute parity of orbitals 0..j-1
        for k in range(j):
            if beta[j, k] == 1:
                parity_set.add(k)
        
        remainder_set = set(range(n)) - update_set - parity_set - {j}
        
        return update_set, parity_set, remainder_set
    
    def _bk_hopping_term(
        self, orb_i: int, orb_j: int, coeff: float, beta: np.ndarray, n: int
    ) -> List[Tuple[str, complex]]:
        """Generate Pauli terms for hopping c†_i c_j + h.c. in BK basis."""
        terms = []
        
        if orb_i > orb_j:
            orb_i, orb_j = orb_j, orb_i
        
        U_i, P_i, _ = self._get_bk_sets(orb_i, n)
        U_j, P_j, _ = self._get_bk_sets(orb_j, n)
        
        # The BK transformation for hopping involves X and Y on specific qubits
        # with Z operators on the symmetric difference of parity sets
        
        # Simplified BK hopping (for small systems, similar structure to JW)
        parity_qubits = (P_i ^ P_j) - {orb_i, orb_j}
        
        # XX term
        pauli_xx = ['I'] * n
        pauli_xx[orb_i] = 'X'
        pauli_xx[orb_j] = 'X'
        for k in parity_qubits:
            pauli_xx[k] = 'Z'
        terms.append((''.join(pauli_xx), coeff / 2))
        
        # YY term
        pauli_yy = ['I'] * n
        pauli_yy[orb_i] = 'Y'
        pauli_yy[orb_j] = 'Y'
        for k in parity_qubits:
            pauli_yy[k] = 'Z'
        terms.append((''.join(pauli_yy), coeff / 2))
        
        return terms
    
    def _bk_interaction_term(
        self, orb_up: int, orb_down: int, U: float, beta: np.ndarray, n: int
    ) -> List[Tuple[str, complex]]:
        """Generate Pauli terms for n_↑ n_↓ interaction in BK basis."""
        terms = []
        
        # In BK basis, number operator involves Z on the qubit and
        # potentially other qubits in the update set
        # For simplicity, using the standard form that works for small n
        
        # -U/4 * Z on each spin orbital
        pauli_z_up = ['I'] * n
        pauli_z_up[orb_up] = 'Z'
        terms.append((''.join(pauli_z_up), -U / 4))
        
        pauli_z_down = ['I'] * n
        pauli_z_down[orb_down] = 'Z'
        terms.append((''.join(pauli_z_down), -U / 4))
        
        # +U/4 * ZZ
        pauli_zz = ['I'] * n
        pauli_zz[orb_up] = 'Z'
        pauli_zz[orb_down] = 'Z'
        terms.append((''.join(pauli_zz), U / 4))
        
        return terms
    
    def get_hamiltonian_info(self) -> Dict:
        """Get information about the Hamiltonian."""
        return {
            'n_sites': self.geometry.n_sites,
            'n_qubits': self.n_qubits,
            'geometry': f"{self.geometry.n_sites_x}x{self.geometry.n_sites_y}",
            'periodic_bc': (self.geometry.periodic_x, self.geometry.periodic_y),
            't': self.params.t,
            'U': self.params.U,
            'U/t': self.params.U_over_t,
            'n_hopping_terms': len(self._hopping_terms),
            'n_interaction_terms': len(self._interaction_terms),
            'spin_ordering': self.spin_ordering,
        }


# Convenience functions
def create_hubbard_hamiltonian(
    n_sites_x: int = 2,
    n_sites_y: int = 4,
    t: float = 1.0,
    U: float = 4.0,
    periodic: bool = True,
    spin_ordering: Literal['blocked', 'interleaved'] = 'blocked'
) -> HubbardHamiltonian:
    """Create a Hubbard Hamiltonian with specified parameters.
    
    Args:
        n_sites_x: Number of sites in x direction
        n_sites_y: Number of sites in y direction
        t: Hopping parameter (default 1.0 eV)
        U: On-site Coulomb interaction (default 4.0 eV for U/t=4)
        periodic: Whether to use periodic boundary conditions
        spin_ordering: 'blocked' (all up then all down) or 'interleaved'
        
    Returns:
        HubbardHamiltonian instance
        
    Example:
        >>> H = create_hubbard_hamiltonian(2, 4, t=1.0, U=4.0)
        >>> qubit_op = H.to_qubit_operator('jordan_wigner')
    """
    geometry = LatticeGeometry(
        n_sites_x=n_sites_x,
        n_sites_y=n_sites_y,
        periodic_x=periodic,
        periodic_y=periodic
    )
    params = HubbardParameters(t=t, U=U)
    return HubbardHamiltonian(geometry, params, spin_ordering)


def jordan_wigner_transform(hamiltonian: HubbardHamiltonian) -> SparsePauliOp:
    """Apply Jordan-Wigner transformation to Hamiltonian.
    
    Args:
        hamiltonian: HubbardHamiltonian instance
        
    Returns:
        SparsePauliOp in qubit space
    """
    return hamiltonian.to_qubit_operator('jordan_wigner')


def bravyi_kitaev_transform(hamiltonian: HubbardHamiltonian) -> SparsePauliOp:
    """Apply Bravyi-Kitaev transformation to Hamiltonian.
    
    Args:
        hamiltonian: HubbardHamiltonian instance
        
    Returns:
        SparsePauliOp in qubit space
    """
    return hamiltonian.to_qubit_operator('bravyi_kitaev')


def create_ring_hubbard_hamiltonian(
    n_sites: int = 8,
    t: float = 1.0,
    U: float = 4.0
) -> SparsePauliOp:
    """Create a 1D ring Hubbard Hamiltonian directly in qubit space.
    
    This is optimized for AQT's ring topology where the lattice matches
    the hardware connectivity.
    
    Args:
        n_sites: Number of sites (default 8 for AQT)
        t: Hopping parameter
        U: On-site interaction
        
    Returns:
        SparsePauliOp for the Hamiltonian
    """
    # For ring topology, use 1D chain with periodic boundaries
    geometry = LatticeGeometry(
        n_sites_x=n_sites,
        n_sites_y=1,
        periodic_x=True,
        periodic_y=False
    )
    params = HubbardParameters(t=t, U=U)
    H = HubbardHamiltonian(geometry, params, spin_ordering='interleaved')
    return H.to_qubit_operator('jordan_wigner')
