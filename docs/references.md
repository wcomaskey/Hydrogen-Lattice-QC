# References

## Core Algorithm Papers

### VQE (Variational Quantum Eigensolver)

1. **Peruzzo et al. (2014)**
   "A variational eigenvalue solver on a photonic quantum processor"
   *Nature Communications* 5, 4213
   - Original VQE algorithm proposal
   - First experimental demonstration on photonic chip

2. **Kandala et al. (2017)**
   "Hardware-efficient variational quantum eigensolver for small molecules and quantum magnets"
   *Nature* 549, 242-246
   - Hardware-efficient ansatz design
   - Demonstration on superconducting qubits
   - Key reference for circuit design strategies

3. **McClean et al. (2016)**
   "The theory of variational hybrid quantum-classical algorithms"
   *New Journal of Physics* 18, 023023
   - Theoretical foundations of VQE
   - Analysis of convergence properties

### QITE (Quantum Imaginary Time Evolution)

4. **Motta et al. (2020)**
   "Determining eigenstates and thermal states on a quantum computer using quantum imaginary time evolution"
   *Nature Physics* 16, 205-210
   - VarQITE algorithm development
   - McLachlan variational principle
   - Experimental demonstration

5. **McArdle et al. (2019)**
   "Variational ansatz-based quantum simulation of imaginary time evolution"
   *npj Quantum Information* 5, 75
   - Variational QITE formulation
   - Comparison with real-time evolution

## Error Mitigation

6. **Temme et al. (2017)**
   "Error Mitigation for Short-Depth Quantum Circuits"
   *Physical Review Letters* 119, 180509
   - Zero-noise extrapolation (ZNE)
   - Richardson extrapolation techniques

7. **Li & Benjamin (2017)**
   "Efficient Variational Quantum Simulator Incorporating Active Error Minimization"
   *Physical Review X* 7, 021050
   - Error mitigation in VQE
   - Active error correction strategies

8. **Bonet-Monroig et al. (2018)**
   "Low-cost error mitigation by symmetry verification"
   *Physical Review A* 98, 062339
   - Symmetry verification technique
   - Post-selection strategies

9. **Pokharel et al. (2018)**
   "Demonstration of Fidelity Improvement Using Dynamical Decoupling with Superconducting Qubits"
   *Physical Review Letters* 121, 220502
   - Dynamical decoupling sequences
   - CPMG and XY4 protocols

## Hubbard Model and Hydrogen Lattices

10. **Lin & Hirsch (1987)**
    "Quantum lattice-gas model for hydrogen-bonded materials"
    *Physical Review B* 35, 3359-3370
    - Lattice model for hydrogen-bonded systems
    - Cited as ref. 8 of the AQT proposal (`Proposal/QC_Proposal-2024.bib`)

11. **Motta et al. (2020)**
    "Ground-State Properties of the Hydrogen Chain: Dimerization, Insulator-to-Metal Transition, and Magnetic Phases"
    *Physical Review X* 10, 031058
    - Hydrogen chain physics
    - Parameter regimes for simulations

12. **Stanisic et al. (2022)**
    "Observing ground-state properties of the Fermi-Hubbard model using a scalable algorithm on a quantum computer"
    *Nature Communications* 13, 5743
    - VQE for Fermi-Hubbard on 2×4 lattice
    - U/t = 4, 8 benchmark values

## Fermionic Transformations

13. **Jordan & Wigner (1928)**
    "Über das Paulische Äquivalenzverbot"
    *Zeitschrift für Physik* 47, 631
    - Original Jordan-Wigner transformation

14. **Bravyi & Kitaev (2002)**
    "Fermionic quantum computation"
    *Annals of Physics* 298, 210-226
    - Bravyi-Kitaev transformation
    - Comparison with Jordan-Wigner

15. **Seeley et al. (2012)**
    "The Bravyi-Kitaev transformation for quantum computation of electronic structure"
    *Journal of Chemical Physics* 137, 224109
    - Practical BK implementation
    - Resource comparison

## Hardware and Architecture

16. **Advanced Quantum Testbed (AQT)**
    "About AQT", Lawrence Berkeley National Laboratory
    https://aqt.lbl.gov/
    - Ring topology specifications
    - Gate fidelities and coherence times
    - Note: LBL's Advanced Quantum Testbed (superconducting transmons), *not*
      Alpine Quantum Technologies (a separate trapped-ion company)

17. **Kjaergaard et al. (2020)**
    "Superconducting Qubits: Current State of Play"
    *Annual Review of Condensed Matter Physics* 11, 369-395
    - Superconducting qubit overview
    - Hardware considerations

18. **Barends et al. (2014)**
    "Superconducting quantum circuits at the surface code threshold for fault tolerance"
    *Nature* 508, 500-503
    - Gate fidelities on transmon hardware

19. **McKay et al. (2016)**
    "Efficient Z gates for quantum computing"
    *Physical Review Applied* 6, 064007
    - Virtual Z gates; basis gate set assumed in this repository

## Ansatz Design

20. **Barkoutsos et al. (2018)**
    "Quantum algorithms for electronic structure calculations: Particle-hole Hamiltonian and optimized wave-function expansions"
    *Physical Review A* 98, 022322
    - Hamiltonian Variational Ansatz (HVA)
    - Particle-hole transformations

21. **Wecker et al. (2015)**
    "Progress towards practical quantum algorithms"
    *Physical Review A* 92, 042303
    - Hardware-efficient ansatz design
    - Depth vs expressivity tradeoffs

## Software and Tools

22. **Qiskit Development Team**
    "Qiskit: An Open-source Framework for Quantum Computing"
    https://qiskit.org/
    - Qiskit documentation
    - V2 primitives API

## Additional Resources

### Review Articles

- **Cao et al. (2019)** "Quantum Chemistry in the Age of Quantum Computing" *Chemical Reviews* 119, 10856
- **McArdle et al. (2020)** "Quantum computational chemistry" *Reviews of Modern Physics* 92, 015003

### Experimental Demonstrations

- **Arute et al. (2020)** "Observation of separated dynamics of charge and spin in the Fermi-Hubbard model" *arXiv:2010.07965*
- **Cade et al. (2020)** "Strategies for solving the Fermi-Hubbard model on near-term quantum computers" *Physical Review B* 102, 235122

---

## Citation Format

When citing this work, please use:

```
W. P. Comaskey, "Quantum-Enhanced Circuit Optimization for Dirac Equation Solutions
in Periodic Systems: A Collaborative Approach with AQT", AQT User Research Proposal,
University of Nevada Las Vegas, November 2024.
```

Note that the proposal above describes Dirac-equation solutions; this repository
currently implements the non-relativistic Fermi-Hubbard model only. Cite accordingly.
