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
    """Defines the geometry of a lattice.

    By default this is a rectangular n_sites_x by n_sites_y grid with
    nearest-neighbour bonds. Passing an explicit ``bonds`` list overrides that
    entirely, which is how non-square topologies (honeycomb, chain, ladder) are
    represented -- see :func:`create_chain_geometry` and
    :func:`create_honeycomb_geometry`.

    Attributes:
        bonds: Explicit bond list. When given, it defines the topology and the
            grid parameters are ignored for connectivity purposes.
        sublattice: Per-site 0/1 label for bipartite lattices. Used by the
            staggered mass term. Defaults to the (x + y) parity of the grid.
    """

    n_sites_x: int
    n_sites_y: int
    periodic_x: bool = True
    periodic_y: bool = True
    bonds: Optional[List[Tuple[int, int]]] = None
    sublattice: Optional[List[int]] = None

    @classmethod
    def from_bonds(
        cls,
        n_sites: int,
        bonds: List[Tuple[int, int]],
        sublattice: Optional[List[int]] = None
    ) -> 'LatticeGeometry':
        """Build a geometry from an explicit bond list.

        Args:
            n_sites: Number of lattice sites
            bonds: Pairs of connected site indices
            sublattice: Optional per-site 0/1 label

        Returns:
            LatticeGeometry with the given topology
        """
        normalised = sorted({tuple(sorted(b)) for b in bonds})
        for i, j in normalised:
            if not (0 <= i < n_sites and 0 <= j < n_sites):
                raise ValueError(
                    f"bond ({i}, {j}) refers to a site outside 0..{n_sites - 1}"
                )
            if i == j:
                raise ValueError(f"self-bond ({i}, {j}) is not allowed")
        if sublattice is not None and len(sublattice) != n_sites:
            raise ValueError(
                f"sublattice has {len(sublattice)} labels for {n_sites} sites"
            )
        return cls(
            n_sites_x=n_sites,
            n_sites_y=1,
            periodic_x=False,
            periodic_y=False,
            bonds=list(normalised),
            sublattice=list(sublattice) if sublattice is not None else None,
        )

    def sublattice_of(self, site: int) -> int:
        """Sublattice label (0 or 1) for a site.

        Falls back to the grid's (x + y) parity, which is the correct bipartite
        labelling for a rectangular lattice.
        """
        if self.sublattice is not None:
            return self.sublattice[site]
        x, y = self.site_coords(site)
        return (x + y) % 2

    def is_bipartite(self) -> bool:
        """True if every bond connects opposite sublattices."""
        return all(
            self.sublattice_of(i) != self.sublattice_of(j)
            for i, j in self.get_all_bonds()
        )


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
        if self.bonds is not None:
            return sorted(
                j if i == site else i
                for i, j in self.bonds
                if site in (i, j)
            )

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
        if self.bonds is not None:
            return list(self.bonds)

        bonds = []
        for site in range(self.n_sites):
            for neighbor in self.get_neighbors(site):
                if neighbor > site:  # Avoid double counting
                    bonds.append((site, neighbor))
                elif neighbor < site and (self.periodic_x or self.periodic_y):
                    # Handle periodic boundary wrapping
                    bonds.append((site, neighbor))
        # Sorted for determinism: bond order fixes the order of Hamiltonian
        # terms, and this matches the ordering used by from_bonds().
        return sorted({tuple(sorted(b)) for b in bonds})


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
    staggered_mass: float = 0.0  # Alternating on-site energy: +m on sublattice
    #                              A, -m on B. Opens a gap at the Dirac point on
    #                              a honeycomb lattice; the lattice-fermion mass
    #                              term in a staggered (Kogut-Susskind) setting.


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
    spinless: bool = False
    #: One qubit per site instead of two. The Hubbard U needs two spin species on
    #: a site, so it is dropped (and must be zero). This is the Dirac/gauge sector:
    #: on a honeycomb lattice the SUBLATTICE pseudospin is the Dirac spinor, so no
    #: Dirac physics is lost -- it is the staggered-fermion setting of lattice
    #: gauge theory, and it doubles the lattice reachable at a given qubit count.

    def __post_init__(self):
        if self.spinless and self.params.U:
            raise ValueError(
                f"spinless fermions cannot carry an on-site Hubbard U "
                f"(got U={self.params.U}): double occupancy does not exist. "
                f"Use U=0, or spinless=False."
            )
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
        if self.spinless:
            return site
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
            for spin in self._spins:  # 0 = up, 1 = down (spinless: 0 only)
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
        if self.spinless:
            return self.geometry.n_sites
        return self.geometry.n_qubits

    @property
    def _spins(self) -> Tuple[int, ...]:
        """Spin channels to build over."""
        return (0,) if self.spinless else (0, 1)
    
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
        # Spinless fermions have no double occupancy, so this term does not exist.
        U = 0.0 if self.spinless else self.params.U
        n_sites = self.geometry.n_sites

        # Constant term
        identity = 'I' * n_qubits
        if U:
            terms.append((identity, U * n_sites / 4))

        for site in range(n_sites) if U else ():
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
        
        # Staggered mass: m * sum_i (-1)^{sublattice(i)} n_i, summed over spin.
        # With n = (I - Z)/2 this is a constant plus a -m*(-1)^s/2 weight on each Z.
        m = self.params.staggered_mass
        if m:
            for site in range(n_sites):
                sign = 1.0 if self.geometry.sublattice_of(site) == 0 else -1.0
                for spin in self._spins:
                    orb = self._spin_orbital_index(site, spin)
                    terms.append((identity, m * sign / 2))
                    pauli_z = ['I'] * n_qubits
                    pauli_z[orb] = 'Z'
                    terms.append((''.join(pauli_z), -m * sign / 2))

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


def create_chain_geometry(
    n_sites: int,
    periodic: bool = False
) -> LatticeGeometry:
    """1D chain, optionally closed into a ring.

    Args:
        n_sites: Number of sites
        periodic: Close the chain into a ring

    Returns:
        LatticeGeometry for the chain
    """
    if n_sites < 2:
        raise ValueError("a chain needs at least 2 sites")
    bonds = [(i, i + 1) for i in range(n_sites - 1)]
    if periodic and n_sites > 2:
        bonds.append((n_sites - 1, 0))
    # A chain is bipartite only if a periodic ring has an even number of sites.
    sublattice = [i % 2 for i in range(n_sites)]
    return LatticeGeometry.from_bonds(n_sites, bonds, sublattice)


def create_honeycomb_geometry(
    n_cells_x: int,
    n_cells_y: int,
    periodic: bool = True
) -> LatticeGeometry:
    """2D honeycomb lattice -- the geometry that hosts Dirac cones.

    Two sites per unit cell (sublattices A and B). Site index for cell (i, j) is
    ``2 * (j * n_cells_x + i) + s`` with s = 0 for A and 1 for B. Each A site
    bonds to three B sites: the one in its own cell, and those in the cells at
    (i-1, j) and (i, j-1). With periodic boundaries every site therefore has
    coordination number 3 and the lattice has 3 * n_cells bonds.

    Note: emergent Dirac cones are a property of the thermodynamic limit. A
    small cluster reproduces the lattice topology, not a resolved band
    structure -- do not claim Dirac physics from a handful of cells without
    checking the k-point sampling.

    Args:
        n_cells_x: Unit cells along x
        n_cells_y: Unit cells along y
        periodic: Periodic boundary conditions in both directions

    Returns:
        LatticeGeometry for the honeycomb lattice
    """
    if n_cells_x < 1 or n_cells_y < 1:
        raise ValueError("need at least one unit cell in each direction")

    n_cells = n_cells_x * n_cells_y
    n_sites = 2 * n_cells

    def idx(i: int, j: int, s: int) -> int:
        return 2 * ((j % n_cells_y) * n_cells_x + (i % n_cells_x)) + s

    bonds = []
    for j in range(n_cells_y):
        for i in range(n_cells_x):
            a = idx(i, j, 0)
            bonds.append((a, idx(i, j, 1)))          # intra-cell A-B
            if periodic or i > 0:
                bonds.append((a, idx(i - 1, j, 1)))  # neighbour cell along -x
            if periodic or j > 0:
                bonds.append((a, idx(i, j - 1, 1)))  # neighbour cell along -y

    sublattice = [s for _ in range(n_cells) for s in (0, 1)]
    return LatticeGeometry.from_bonds(n_sites, bonds, sublattice)


def honeycomb_twist_field(
    n_cells_x: int,
    n_cells_y: int,
    theta_x: float,
    theta_y: float,
    gauge: Literal['boundary', 'uniform'] = 'boundary'
) -> Dict[Tuple[int, int], float]:
    """Gauge field implementing twisted boundary conditions on a honeycomb lattice.

    Twisted boundary conditions psi(r + L a) = e^{i theta} psi(r) are gauge-equivalent
    to a uniform vector potential, and are implemented here by putting the whole
    phase on the bonds that wrap around the periodic boundary.

    They matter because a small cluster only samples momenta
    k = (m/n_x) b1 + (n/n_y) b2, and the Dirac point K = (1/3)b1 - (1/3)b2 is in that
    set only when 3 divides both n_x and n_y -- the smallest such honeycomb cluster is
    3x3, i.e. 18 qubits spinless. A twist shifts the momentum grid, so an 8- or
    12-qubit cluster can be made to sample K exactly. See :func:`dirac_point_twist`.

    Two gauges are available, related by a gauge transformation and therefore
    giving identical spectra and identical physical observables:

    ``'boundary'``
        The whole phase sits on the bonds that wrap the periodic boundary. Simple,
        but the vector potential is spatially non-uniform, so ordinary lattice
        translations no longer commute with H -- they become *magnetic*
        translations, needing a compensating gauge transformation. Symmetry
        averaging over the plain translation group is invalid in this gauge.

    ``'uniform'``
        The phase is spread evenly over every bond that steps in a given
        direction (theta_x / n_cells_x per x-step). The loop integral, and hence
        the flux, is unchanged, but A is now spatially uniform -- so ordinary
        translations ARE symmetries and the 1-RDM can legitimately be projected
        onto the translation-symmetric subspace.

    Args:
        n_cells_x: Unit cells along x
        n_cells_y: Unit cells along y
        theta_x: Twist angle across the x boundary, radians
        theta_y: Twist angle across the y boundary, radians
        gauge: 'boundary' (default, back-compatible) or 'uniform'

    Returns:
        Mapping from bond (as an ordered site pair) to Peierls phase

    Raises:
        ValueError: If gauge is not one of the two supported choices
    """
    if gauge not in ('boundary', 'uniform'):
        raise ValueError(f"gauge must be 'boundary' or 'uniform', got {gauge!r}")

    def idx(i: int, j: int, s: int) -> int:
        return 2 * ((j % n_cells_y) * n_cells_x + (i % n_cells_x)) + s

    field: Dict[Tuple[int, int], float] = {}
    if gauge == 'boundary':
        for j in range(n_cells_y):
            for i in range(n_cells_x):
                a = idx(i, j, 0)
                if i == 0:                   # bond wraps across the x boundary
                    field[(a, idx(i - 1, j, 1))] = -theta_x
                if j == 0:                   # bond wraps across the y boundary
                    field[(a, idx(i, j - 1, 1))] = -theta_y
    else:
        # Same loop integral, spread evenly: every -x step carries the same
        # phase, so A is uniform and translations remain symmetries.
        px, py = theta_x / n_cells_x, theta_y / n_cells_y
        for j in range(n_cells_y):
            for i in range(n_cells_x):
                a = idx(i, j, 0)
                field[(a, idx(i - 1, j, 1))] = -px
                field[(a, idx(i, j - 1, 1))] = -py
    return field


def dirac_point_twist(
    n_cells_x: int,
    n_cells_y: int,
    gauge: Literal['boundary', 'uniform'] = 'boundary'
) -> Dict[Tuple[int, int], float]:
    """Twist that makes a honeycomb cluster sample the Dirac point K exactly.

    Solves (m + theta/2pi)/n = 1/3 for the smallest twist, giving
    theta_x = 2*pi*n_x/3 and theta_y = -2*pi*n_y/3. For clusters that already
    contain K (3 | n_x and 3 | n_y) this returns a multiple of 2*pi, i.e. no twist.

    Args:
        n_cells_x: Unit cells along x
        n_cells_y: Unit cells along y
        gauge: 'boundary' (default) or 'uniform'. Use 'uniform' when translation
            symmetry needs to be preserved, e.g. for symmetry-projected mitigation.

    Returns:
        Gauge field placing an allowed momentum on K
    """
    return honeycomb_twist_field(
        n_cells_x, n_cells_y,
        2 * np.pi * n_cells_x / 3.0,
        -2 * np.pi * n_cells_y / 3.0,
        gauge=gauge,
    )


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
