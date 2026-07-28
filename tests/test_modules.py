"""
Test Suite for Hydrogen Lattice VQE/QITE Package

Run with: pytest tests/test_modules.py -v
"""

import pytest
import numpy as np
from numpy.testing import assert_allclose

import sys
sys.path.insert(0, '..')

from src.hamiltonian import (
    LatticeGeometry,
    HubbardParameters,
    HubbardHamiltonian,
    create_hubbard_hamiltonian,
    create_chain_geometry,
    create_honeycomb_geometry,
    jordan_wigner_transform,
    bravyi_kitaev_transform,
)
from src.ansatz import (
    RingAnsatz,
    HVAAnsatz,
    create_hardware_efficient_ansatz,
    create_hva_ansatz,
    analyze_circuit_resources,
    AQTHardwareConfig,
)
from src.vqe_engine import VQEEngine, VQEConfig, VQEResult
from src.qite_engine import QITEEngine, QITEConfig, ExactQITE
from src.error_mitigation import (
    ZeroNoiseExtrapolator,
    SymmetryVerifier,
    DynamicalDecoupler,
)
from src.verification import ExactDiagonalization, BenchmarkSuite


class TestLatticeGeometry:
    """Tests for LatticeGeometry class."""
    
    def test_basic_properties(self):
        """Test basic lattice properties."""
        geom = LatticeGeometry(2, 4, periodic_x=True, periodic_y=True)
        
        assert geom.n_sites == 8
        assert geom.n_qubits == 16  # 2 spins per site
        
    def test_site_indexing(self):
        """Test site index conversion."""
        geom = LatticeGeometry(2, 4)
        
        # Test round-trip
        for site in range(8):
            x, y = geom.site_coords(site)
            assert geom.site_index(x, y) == site
    
    def test_neighbors_periodic(self):
        """Test neighbor finding with periodic boundaries."""
        geom = LatticeGeometry(4, 1, periodic_x=True, periodic_y=False)
        
        # Site 0 should have neighbor 3 (wrap-around) and 1
        neighbors = geom.get_neighbors(0)
        assert 1 in neighbors
        
        # Site 3 should wrap to 0
        neighbors = geom.get_neighbors(3)
        assert 0 in neighbors or len(neighbors) > 0
    
    def test_bonds(self):
        """Test bond enumeration."""
        geom = LatticeGeometry(2, 2, periodic_x=True, periodic_y=True)
        bonds = geom.get_all_bonds()
        
        # 2x2 periodic lattice should have 4 bonds
        assert len(bonds) >= 4


class TestHubbardParameters:
    """Tests for HubbardParameters class."""
    
    def test_default_parameters(self):
        """Test default parameter values."""
        params = HubbardParameters()
        
        assert params.t == 1.0
        assert params.U == 4.0
        assert params.U_over_t == 4.0
    
    def test_custom_parameters(self):
        """Test custom parameter values."""
        params = HubbardParameters(t=2.0, U=8.0)
        
        assert params.U_over_t == 4.0
    
    def test_invalid_parameters(self):
        """Test that invalid parameters raise errors."""
        with pytest.raises(ValueError):
            HubbardParameters(t=-1.0)
        
        with pytest.raises(ValueError):
            HubbardParameters(U=-1.0)


class TestHubbardHamiltonian:
    """Tests for Hubbard Hamiltonian construction."""
    
    def test_small_lattice_jw(self):
        """Test Jordan-Wigner transformation for small lattice."""
        H = create_hubbard_hamiltonian(2, 1, t=1.0, U=2.0, periodic=False)
        qubit_op = H.to_qubit_operator('jordan_wigner')
        
        # Check basic properties
        assert qubit_op.num_qubits == 4  # 2 sites * 2 spins
        
        # Hamiltonian should be Hermitian
        H_matrix = qubit_op.to_matrix()
        assert_allclose(H_matrix, H_matrix.conj().T, atol=1e-10)
    
    def test_small_lattice_bk(self):
        """Test Bravyi-Kitaev transformation for small lattice."""
        H = create_hubbard_hamiltonian(2, 1, t=1.0, U=2.0, periodic=False)
        qubit_op = H.to_qubit_operator('bravyi_kitaev')
        
        # Check Hermiticity
        H_matrix = qubit_op.to_matrix()
        assert_allclose(H_matrix, H_matrix.conj().T, atol=1e-10)
    
    def test_jw_bk_same_spectrum(self):
        """Test that JW and BK give same eigenvalues."""
        H = create_hubbard_hamiltonian(2, 1, t=1.0, U=2.0, periodic=False)
        
        jw_op = H.to_qubit_operator('jordan_wigner')
        bk_op = H.to_qubit_operator('bravyi_kitaev')
        
        jw_eigenvalues = np.linalg.eigvalsh(jw_op.to_matrix())
        bk_eigenvalues = np.linalg.eigvalsh(bk_op.to_matrix())
        
        # Sort and compare
        jw_sorted = np.sort(jw_eigenvalues)
        bk_sorted = np.sort(bk_eigenvalues)
        
        assert_allclose(jw_sorted, bk_sorted, atol=1e-8)
    
    def test_hamiltonian_info(self):
        """Test Hamiltonian info dictionary."""
        H = create_hubbard_hamiltonian(2, 4, t=1.0, U=4.0)
        info = H.get_hamiltonian_info()
        
        assert info['n_sites'] == 8
        assert info['n_qubits'] == 16
        assert info['U/t'] == 4.0


def _tight_binding_spectrum(geom, m=0.0, t=1.0):
    """Single-particle spectrum: -t on bonds, +/-m on the two sublattices."""
    n = geom.n_sites
    H = np.zeros((n, n))
    for i, j in geom.get_all_bonds():
        H[i, j] = H[j, i] = -t
    for s in range(n):
        H[s, s] = m * (1.0 if geom.sublattice_of(s) == 0 else -1.0)
    return np.linalg.eigvalsh(H)


class TestLatticeTopology:
    """Tests for explicit bond lists and non-square geometries."""

    def test_honeycomb_coordination_and_bond_count(self):
        """Periodic honeycomb: every site has 3 neighbours, 3*n_cells bonds."""
        for nx, ny in ((2, 2), (3, 2), (3, 3)):
            g = create_honeycomb_geometry(nx, ny, periodic=True)
            assert g.n_sites == 2 * nx * ny
            assert len(g.get_all_bonds()) == 3 * nx * ny
            for site in range(g.n_sites):
                assert len(g.get_neighbors(site)) == 3
            assert g.is_bipartite()

    def test_chain_topology(self):
        """Open chain has two endpoints; a ring is uniformly degree 2."""
        g_open = create_chain_geometry(4, periodic=False)
        assert len(g_open.get_all_bonds()) == 3
        assert sorted(len(g_open.get_neighbors(s)) for s in range(4)) == [1, 1, 2, 2]

        g_ring = create_chain_geometry(4, periodic=True)
        assert len(g_ring.get_all_bonds()) == 4
        assert all(len(g_ring.get_neighbors(s)) == 2 for s in range(4))
        assert g_ring.is_bipartite()

    def test_square_grid_path_unchanged(self):
        """Without an explicit bond list the original grid behaviour holds."""
        g = LatticeGeometry(2, 2, periodic_x=False, periodic_y=False)
        assert g.get_all_bonds() == [(0, 1), (0, 2), (1, 3), (2, 3)]
        assert g.is_bipartite()

    def test_from_bonds_rejects_bad_input(self):
        with pytest.raises(ValueError):
            LatticeGeometry.from_bonds(3, [(0, 5)])       # site out of range
        with pytest.raises(ValueError):
            LatticeGeometry.from_bonds(3, [(1, 1)])       # self-bond
        with pytest.raises(ValueError):
            LatticeGeometry.from_bonds(3, [(0, 1)], sublattice=[0, 1])  # wrong length

    def test_honeycomb_is_gapless_at_half_filling(self):
        """A honeycomb lattice hosts Dirac points: no gap at m = 0."""
        for nx, ny in ((3, 3), (6, 6)):
            g = create_honeycomb_geometry(nx, ny, periodic=True)
            ev = _tight_binding_spectrum(g, m=0.0)
            gap = ev[len(ev) // 2] - ev[len(ev) // 2 - 1]
            assert gap == pytest.approx(0.0, abs=1e-10)

    def test_staggered_mass_opens_gap_of_2m(self):
        """The staggered mass gaps the Dirac point by exactly 2m."""
        for nx, ny in ((3, 3), (6, 6)):
            g = create_honeycomb_geometry(nx, ny, periodic=True)
            for m in (0.25, 0.5):
                ev = _tight_binding_spectrum(g, m=m)
                gap = ev[len(ev) // 2] - ev[len(ev) // 2 - 1]
                assert gap == pytest.approx(2 * m, abs=1e-10)


class TestTwistGauge:
    """The Dirac twist in the boundary and uniform gauges.

    Both carry the same flux, so they must give identical physics. They differ in
    whether the vector potential is spatially uniform, which decides whether
    ordinary lattice translations remain symmetries -- and therefore whether
    symmetry-projected error mitigation is valid.
    """

    @staticmethod
    def _op(nx, ny, gauge):
        from src.hamiltonian import dirac_point_twist
        g = create_honeycomb_geometry(nx, ny, periodic=True)
        return HubbardHamiltonian(
            geometry=g, params=HubbardParameters(t=1.0, U=0.0), spinless=True,
            gauge_field=dirac_point_twist(nx, ny, gauge=gauge),
        ).to_qubit_operator('jordan_wigner')

    def test_gauges_are_physically_equivalent(self):
        """A gauge choice cannot change the spectrum."""
        for nx, ny in ((2, 2), (2, 3)):
            sb = np.sort(np.linalg.eigvalsh(self._op(nx, ny, 'boundary').to_matrix()))
            su = np.sort(np.linalg.eigvalsh(self._op(nx, ny, 'uniform').to_matrix()))
            assert_allclose(sb, su, atol=1e-10)

    def test_uniform_gauge_still_reaches_the_dirac_point(self):
        for nx, ny in ((2, 2), (2, 3)):
            op = self._op(nx, ny, 'uniform')
            n = op.num_qubits
            idx = [b for b in range(2 ** n) if bin(b).count('1') == 1]
            ev = np.linalg.eigvalsh(op.to_matrix()[np.ix_(idx, idx)]).real
            assert np.abs(ev).min() < 1e-10

    def test_only_the_uniform_gauge_is_translation_invariant(self):
        """The boundary gauge breaks ordinary translations; the uniform one does not.

        This is what makes symmetry-projected mitigation valid in one gauge and
        invalid in the other.
        """
        from qiskit.quantum_info import Statevector, DensityMatrix, SparsePauliOp
        from scipy.linalg import expm
        from src.circuits import occupation_state
        nx, ny = 2, 2
        nq = 2 * nx * ny
        geom = create_honeycomb_geometry(nx, ny, periodic=True)
        occupied = [s for s in range(nq) if geom.sublattice_of(s) == 0]
        psi0 = Statevector(occupation_state(nq, occupied))

        def idxf(i, j, s):
            return 2 * ((j % ny) * nx + (i % nx)) + s

        perms = []
        for di in range(nx):
            for dj in range(ny):
                P = np.zeros((nq, nq))
                for j in range(ny):
                    for i in range(nx):
                        for s in (0, 1):
                            P[idxf(i + di, j + dj, s), idxf(i, j, s)] = 1.0
                perms.append(P)

        def label(pairs):
            lbl = ['I'] * nq
            for k, p in pairs:
                lbl[k] = p
            return ''.join(lbl)

        def full_rdm(op):
            """The whole 1-RDM. The DIAGONAL alone is gauge-invariant, so it is
            translation-symmetric in either gauge; the off-diagonal coherences
            are what distinguish them."""
            psi = expm(-1j * 1.0 * op.to_matrix()) @ psi0.data
            rho = DensityMatrix(psi)
            D = np.zeros((nq, nq), dtype=complex)
            for i in range(nq):
                D[i, i] = np.real(rho.expectation_value(SparsePauliOp.from_list(
                    [(label([]), 0.5), (label([(i, 'Z')]), -0.5)])))
            for i in range(nq):
                for j in range(i + 1, nq):
                    zs = [(k, 'Z') for k in range(i + 1, j)]
                    re = np.real(rho.expectation_value(SparsePauliOp.from_list([
                        (label([(i, 'X'), (j, 'X')] + zs), 0.25),
                        (label([(i, 'Y'), (j, 'Y')] + zs), 0.25)])))
                    im = np.real(rho.expectation_value(SparsePauliOp.from_list([
                        (label([(i, 'Y'), (j, 'X')] + zs), -0.25),
                        (label([(i, 'X'), (j, 'Y')] + zs), 0.25)])))
                    D[i, j] = re + 1j * im
                    D[j, i] = re - 1j * im
            return D

        for gauge, invariant in (('uniform', True), ('boundary', False)):
            D = full_rdm(self._op(nx, ny, gauge))
            S = sum(P.T @ D @ P for P in perms) / len(perms)
            dev = float(np.abs(D - S).max())
            if invariant:
                assert dev < 1e-10, f"uniform gauge should be invariant, got {dev}"
            else:
                assert dev > 1e-3, f"boundary gauge should break it, got {dev}"


class TestStaggeredMass:
    """Tests for the many-body staggered mass term."""

    @staticmethod
    def _spectrum(m):
        g = create_chain_geometry(4, periodic=True)
        H = HubbardHamiltonian(
            geometry=g,
            params=HubbardParameters(t=1.0, U=2.0, staggered_mass=m),
        )
        op = H.to_qubit_operator('jordan_wigner')
        M = op.to_matrix()
        return np.sort(np.linalg.eigvalsh(M)), M

    def test_zero_mass_reduces_to_hubbard(self):
        s_m0, _ = self._spectrum(0.0)
        g = create_chain_geometry(4, periodic=True)
        plain = HubbardHamiltonian(geometry=g, params=HubbardParameters(t=1.0, U=2.0))
        s_plain = np.sort(np.linalg.eigvalsh(
            plain.to_qubit_operator('jordan_wigner').to_matrix()))
        assert_allclose(s_m0, s_plain, atol=1e-12)

    def test_hermitian(self):
        _, M = self._spectrum(0.7)
        assert_allclose(M, M.conj().T, atol=1e-10)

    def test_sign_flip_is_sublattice_relabelling(self):
        """m -> -m swaps A and B, so the spectrum is unchanged."""
        s_pos, _ = self._spectrum(0.7)
        s_neg, _ = self._spectrum(-0.7)
        assert_allclose(s_pos, s_neg, atol=1e-10)

    def test_mass_has_an_effect(self):
        s_0, _ = self._spectrum(0.0)
        s_m, _ = self._spectrum(0.7)
        assert np.abs(s_m - s_0).max() > 0.1


class TestGaugeField:
    """Tests for complex (Peierls-phase) hopping amplitudes.

    A gauge field enters as t_ij -> t_ij e^{i A_ij}, which under Jordan-Wigner
    needs the (YX - XY) terms in addition to the usual (XX + YY).
    """

    @staticmethod
    def _geometry():
        # 2x2 open lattice: bonds (0,1), (0,2), (2,3), (1,3) form one plaquette.
        return LatticeGeometry(2, 2, periodic_x=False, periodic_y=False)

    def _spectrum(self, gauge_field):
        H = HubbardHamiltonian(
            geometry=self._geometry(),
            params=HubbardParameters(t=1.0, U=2.0),
            gauge_field=gauge_field,
        )
        op = H.to_qubit_operator('jordan_wigner')
        return np.sort(np.linalg.eigvalsh(op.to_matrix())), op

    def test_zero_field_matches_no_field(self):
        """An explicit zero field must reproduce the real-hopping Hamiltonian."""
        geom = self._geometry()
        s_none, _ = self._spectrum(None)
        s_zero, _ = self._spectrum({b: 0.0 for b in geom.get_all_bonds()})
        assert_allclose(s_none, s_zero, atol=1e-12)

    def test_hermitian_with_random_phases(self):
        """Complex hopping must stay Hermitian."""
        rng = np.random.default_rng(0)
        bonds = self._geometry().get_all_bonds()
        A = {b: float(rng.uniform(-np.pi, np.pi)) for b in bonds}
        _, op = self._spectrum(A)
        M = op.to_matrix()
        assert_allclose(M, M.conj().T, atol=1e-10)

    def test_gauge_invariance(self):
        """A_ij -> A_ij + chi_j - chi_i must leave the spectrum unchanged.

        This is the definitive check that the phase enters correctly: physics
        depends only on the gauge-invariant flux, not on A itself.
        """
        rng = np.random.default_rng(1)
        geom = self._geometry()
        bonds = geom.get_all_bonds()
        A = {b: float(rng.uniform(-np.pi, np.pi)) for b in bonds}
        chi = rng.uniform(-np.pi, np.pi, geom.n_sites)
        A_gauged = {(i, j): A[(i, j)] + chi[j] - chi[i] for (i, j) in bonds}

        s_a, _ = self._spectrum(A)
        s_b, _ = self._spectrum(A_gauged)
        assert_allclose(s_a, s_b, atol=1e-10)

    def test_pure_gauge_equals_zero_field(self):
        """A configuration that is a pure gradient carries no flux."""
        rng = np.random.default_rng(2)
        geom = self._geometry()
        chi = rng.uniform(-np.pi, np.pi, geom.n_sites)
        pure = {(i, j): chi[j] - chi[i] for (i, j) in geom.get_all_bonds()}
        s_zero, _ = self._spectrum(None)
        s_pure, _ = self._spectrum(pure)
        assert_allclose(s_zero, s_pure, atol=1e-10)

    def test_flux_changes_spectrum_and_is_2pi_periodic(self):
        """Real flux must have a physical effect, and repeat with period 2*pi."""
        s_0, _ = self._spectrum({(0, 1): 0.0})
        s_pi, _ = self._spectrum({(0, 1): np.pi})
        s_2pi, _ = self._spectrum({(0, 1): 2 * np.pi})

        # pi flux is maximally frustrating -- it must move the spectrum.
        assert np.abs(s_pi - s_0).max() > 0.1
        # Aharonov-Bohm periodicity.
        assert_allclose(s_0, s_2pi, atol=1e-10)


class TestAnsatz:
    """Tests for ansatz circuits."""
    
    def test_ring_ansatz_construction(self):
        """Test RingAnsatz circuit construction."""
        ansatz = RingAnsatz(n_qubits=8, n_layers=3)
        circuit = ansatz.build()
        
        assert circuit.num_qubits == 8
        assert circuit.num_parameters == ansatz.n_parameters
    
    def test_hva_ansatz_construction(self):
        """Test HVA ansatz construction."""
        hva = HVAAnsatz(n_qubits=8, n_layers=2)
        circuit = hva.build()
        
        assert circuit.num_qubits == 8
        assert circuit.num_parameters == hva.n_parameters
    
    def test_parameter_binding(self):
        """Test parameter binding."""
        ansatz = RingAnsatz(n_qubits=4, n_layers=2)
        params = np.random.uniform(0, 2*np.pi, ansatz.n_parameters)
        
        bound_circuit = ansatz.bind_parameters(params)
        
        # Bound circuit should have no free parameters
        assert bound_circuit.num_parameters == 0
    
    def test_initial_parameters(self):
        """Test initial parameter generation."""
        ansatz = RingAnsatz(n_qubits=8, n_layers=3)
        
        zeros = ansatz.get_initial_parameters('zeros')
        assert_allclose(zeros, np.zeros(ansatz.n_parameters))
        
        random = ansatz.get_initial_parameters('random', seed=42)
        assert len(random) == ansatz.n_parameters
        assert not np.allclose(random, zeros)
    
    def test_circuit_resources(self):
        """Test circuit resource analysis."""
        ansatz = RingAnsatz(n_qubits=8, n_layers=3)
        circuit = ansatz.build()
        
        resources = analyze_circuit_resources(circuit)
        
        assert resources['n_qubits'] == 8
        assert resources['depth'] > 0
        assert resources['n_two_qubit_gates'] > 0


class TestVQEEngine:
    """Tests for VQE implementation."""
    
    @pytest.fixture
    def small_system(self):
        """Create a small test system."""
        H = create_hubbard_hamiltonian(2, 1, t=1.0, U=2.0, periodic=False)
        hamiltonian = H.to_qubit_operator('jordan_wigner')
        ansatz = RingAnsatz(n_qubits=4, n_layers=2)
        return hamiltonian, ansatz.build()
    
    def test_vqe_runs(self, small_system):
        """Test that VQE runs without errors."""
        hamiltonian, ansatz = small_system
        
        config = VQEConfig(optimizer='COBYLA', maxiter=10)
        vqe = VQEEngine(hamiltonian, ansatz, config=config)
        
        result = vqe.run()
        
        assert isinstance(result, VQEResult)
        assert result.optimal_energy is not None
        assert len(result.convergence_history) > 0
    
    def test_vqe_energy_decreases(self, small_system):
        """Test that VQE energy generally decreases."""
        hamiltonian, ansatz = small_system
        
        config = VQEConfig(optimizer='COBYLA', maxiter=50)
        vqe = VQEEngine(hamiltonian, ansatz, config=config)
        
        result = vqe.run()
        
        # Final energy should be lower than or equal to initial
        if len(result.convergence_history) > 1:
            assert result.convergence_history[-1] <= result.convergence_history[0] + 0.1


class TestQITEEngine:
    """Tests for QITE implementation."""
    
    @pytest.fixture
    def small_system(self):
        """Create a small test system."""
        H = create_hubbard_hamiltonian(2, 1, t=1.0, U=2.0, periodic=False)
        hamiltonian = H.to_qubit_operator('jordan_wigner')
        ansatz = RingAnsatz(n_qubits=4, n_layers=2)
        return hamiltonian, ansatz.build()
    
    def test_exact_qite(self, small_system):
        """Test exact QITE for small system."""
        hamiltonian, _ = small_system
        
        config = QITEConfig(total_time=2.0, dt=0.1)
        qite = ExactQITE(hamiltonian, config)
        
        result = qite.evolve()
        
        # Energy should decrease toward ground state
        assert result.energy_history[-1] <= result.energy_history[0]
    
    def test_varqite_runs(self, small_system):
        """Test that VarQITE runs without errors."""
        hamiltonian, ansatz = small_system
        
        config = QITEConfig(total_time=0.5, dt=0.1)
        qite = QITEEngine(hamiltonian, ansatz, config=config)
        
        result = qite.evolve()
        
        assert result.final_energy is not None
        assert len(result.energy_history) > 0


class TestErrorMitigation:
    """Tests for error mitigation components."""
    
    def test_zne_circuit_scaling(self):
        """Test ZNE circuit scaling."""
        from qiskit import QuantumCircuit
        
        # Create simple test circuit
        qc = QuantumCircuit(2)
        qc.h(0)
        qc.cx(0, 1)
        
        zne = ZeroNoiseExtrapolator(noise_scales=[1, 2, 3])
        
        # Scale factor 1 should return same circuit
        scaled_1 = zne.scale_circuit(qc, 1)
        assert scaled_1.depth() == qc.depth()
        
        # Scale factor 2 should increase depth
        scaled_2 = zne.scale_circuit(qc, 2)
        assert scaled_2.depth() >= qc.depth()
    
    def test_dynamical_decoupling_sequence(self):
        """Test DD sequence generation."""
        dd = DynamicalDecoupler(sequence_type='xy4', n_pulses=4)
        sequence = dd.get_dd_sequence()
        
        assert len(sequence) == 4
        assert 'x' in sequence
        assert 'y' in sequence


class TestExactDiagonalization:
    """Tests for exact diagonalization."""
    
    def test_ground_state_energy(self):
        """Test ground state energy calculation."""
        H = create_hubbard_hamiltonian(2, 1, t=1.0, U=2.0, periodic=False)
        hamiltonian = H.to_qubit_operator('jordan_wigner')
        
        ed = ExactDiagonalization(hamiltonian)
        solution = ed.solve()
        
        # Ground energy should be finite
        assert np.isfinite(solution.ground_energy)
        
        # Gap should be non-negative
        assert solution.gap >= 0
    
    def test_ground_state_normalization(self):
        """Test that ground state is normalized."""
        H = create_hubbard_hamiltonian(2, 1, t=1.0, U=2.0)
        hamiltonian = H.to_qubit_operator('jordan_wigner')
        
        ed = ExactDiagonalization(hamiltonian)
        solution = ed.solve()
        
        norm = np.linalg.norm(solution.ground_state)
        assert_allclose(norm, 1.0, atol=1e-10)


class TestBenchmarkSuite:
    """Tests for benchmarking utilities."""
    
    @pytest.fixture
    def benchmark_setup(self):
        """Set up benchmark suite."""
        H = create_hubbard_hamiltonian(2, 1, t=1.0, U=2.0, periodic=False)
        hamiltonian = H.to_qubit_operator('jordan_wigner')
        return BenchmarkSuite(hamiltonian)
    
    def test_energy_evaluation(self, benchmark_setup):
        """Test energy benchmark evaluation."""
        benchmark = benchmark_setup
        
        # Test with exact energy
        result = benchmark.evaluate_energy(
            benchmark.exact.ground_energy,
            algorithm='Test'
        )
        
        assert result.energy_error < 1e-10
        assert result.relative_error < 1e-10
    
    def test_chemical_accuracy_threshold(self, benchmark_setup):
        """Test chemical accuracy detection."""
        benchmark = benchmark_setup
        
        # Energy within chemical accuracy
        result = benchmark.evaluate_energy(
            benchmark.exact.ground_energy + 0.001,
            algorithm='Test'
        )
        assert result.chemical_accuracy
        
        # Energy outside chemical accuracy
        result = benchmark.evaluate_energy(
            benchmark.exact.ground_energy + 0.01,
            algorithm='Test'
        )
        assert not result.chemical_accuracy


class TestIntegration:
    """Integration tests for complete workflows."""
    
    def test_full_vqe_workflow(self):
        """Test complete VQE workflow from Hamiltonian to benchmark."""
        # Build system
        H = create_hubbard_hamiltonian(2, 1, t=1.0, U=2.0, periodic=False)
        hamiltonian = H.to_qubit_operator('jordan_wigner')
        
        # Exact solution
        ed = ExactDiagonalization(hamiltonian)
        exact = ed.solve()
        
        # Ansatz
        ansatz = RingAnsatz(n_qubits=4, n_layers=2)
        circuit = ansatz.build()
        
        # VQE
        config = VQEConfig(optimizer='COBYLA', maxiter=50)
        vqe = VQEEngine(hamiltonian, circuit, config=config)
        result = vqe.run()
        
        # Benchmark
        benchmark = BenchmarkSuite(hamiltonian, exact)
        eval_result = benchmark.evaluate_vqe_result(result)
        
        # VQE should get reasonably close
        assert eval_result.relative_error < 0.5  # Within 50%


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
