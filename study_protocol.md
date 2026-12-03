# Study protocol: which check exposes which fault in a VQE program

Elira Shaska, Oakland University

This document fixes the methodology of the study before its production data are computed. The frozen manifest (`configurations/manifest.json`) binds the production configuration (by its SHA-256, which contains the seed roots), the roles of the cells in the confirmatory analysis with their catalogues, the confirmatory family and the tests left out of it, the significance level, the number of bootstrap resamples and the analysis seed; the analysis checks all of these before it computes a confirmatory result. The version of the code is not part of the manifest, which is itself a file of that version: the commit that contains the manifest is recorded at the freeze and published as the git tag `study-freeze`, and a confirmatory analysis is given that commit (`--frozen-commit`) and must run on it with nothing modified, or record a stated departure (Section 12). Decisions taken from the pilot are listed in Section 10. Any departure after the freeze is recorded with its reason and reported with the results.

## 1. Aim and research questions

The study determines which check exposes which kind of fault in a variational quantum eigensolver (VQE) program, at what measurement cost, with the effect of every fault on the program characterized beforehand by exact calculation, with proofs where they exist (Section 3.4).

- **RQ1, fault properties and observability.** How do the semantic properties of faults determine the applicability and effectiveness of different checks in VQE programs?
- **RQ2, complete runs.** For which faults does observing the optimization (setup, trajectory, final value) detect more than fixed-parameter checks or the final value alone, relative to the measurement cost of each?
- **RQ3, randomness.** Does sharing the optimizer's random stream between two runs change detection at the same false-alarm bound?
- **RQ4, trade-offs.** What do the checks cost in measurements and in oracle requirements for the detection they give, and which faults remain undetected without a trusted version?

RQ2 is not an equal-cost comparison: a fixed-parameter comparison uses a small fraction of the measurements of two complete runs, and detection is always reported together with its cost.

Two kinds of statement are kept apart throughout: what is proved or computed exactly (Sections 3.4 and 3.5), and what is measured. A cell of the fault-by-check matrix that a proposition fixes is marked as such and is not counted in any detection rate. Fixed-parameter checks do not execute the optimizer, so they do not apply to optimizer faults; a distribution distance on fixed bases does not apply to faults that leave the measured distributions unchanged. Such cells are reported as "not applicable", never as "0% detected".

## 2. Correctness, failure and scope

A VQE program takes a Hamiltonian H, an ansatz, an initial point, an optimizer and an iteration budget, and returns an energy estimate and a parameter point. Three notions are kept apart:

1. the program is correctly implemented (what testing is about);
2. the ansatz can reach a low enough energy (a property of the circuit family);
3. a given run reached it within its budget (a property of one execution; a correct program can fail to converge).

- **Correctness region:** energies within the tolerance eps of the exact ground energy E0, with eps = 0.10 (E_start - E0) and E_start the exact energy of the reference state. The tolerance is fixed by this definition and is not adjusted to the optimizer.
- **Result-changing fault:** a fault for which no state the program can prepare has true energy inside the correctness region, or whose reported objective is not the intended one. For faults of the measurement path, the result is judged by the true energy of the returned state, not by the energy the program reports.
- **Equivalence.** Different properties are named for what they are: same prepared state; same energy at every parameter point (objective-equivalent); same reachable states; same attainable minimum; same run behaviour. Every optimizer fault is objective-equivalent and still a fault.

- **Check that needs E0:** a returned energy below E0 by more than sampling error is a failure; such checks need E0 or a proven lower bound and are reported apart from checks that need no reference value.

Outside the study: faults of the platform or compiler (the subject is a VQE program, not the software stack), specification faults (a wrong Hamiltonian handled correctly; relations on the Hamiltonian test whether a supplied Hamiltonian is handled consistently, not whether it represents the intended problem), faults made of several mutations, faults in the initial parameters, oracles on gradient magnitudes (they concern trainability), error mitigation (results are raw), and mechanically generated mutants of optimizer code. Wording: the checks without a trusted version work without a trusted comparison implementation at test time; they still use trusted information of another kind, such as E0, a reference energy or a specified symmetry value.

The checks are studied in three contexts: experimental ground truth (exact energies and proofs, used for labels only), testing without a trusted version (relations between executions of the same program, known values), and regression testing against a trusted version (source compared with a faulty program).

## 3. Subjects

### 3.1 Programs under test

| Id | System | Qubits, layers | Ansatz and reference state | Symmetry used by the checks | Role |
|---|---|---|---|---|---|
| S1 | Transverse-field Ising chain, open, J = h = 1 | 4 (2 layers), 6 (3), 8 (4) | Hadamard layer, then layers of RZZ on every bond and RX on every qubit, one parameter per gate | Parity P = X on every qubit, value +1, preserved by the ansatz | design subject |
| S2 | H2 at 0.7414 Angstrom, STO-3G, Jordan-Wigner, 15 published coefficients (Tranter et al., Entropy 21 (2019) 1218) | 4 (3 layers) | Hartree-Fock reference (X on qubits 0 and 1), then RY and RZ on every qubit, and per layer CZ on (0,1), (1,2), (2,3) followed by RY and RZ on every qubit; at zero parameters the circuit prepares the Hartree-Fock state at every depth | Particle number (value 2) as a relational trace signal; spin parities Z0Z2 and Z1Z3; not preserved by the ansatz | design subject |
| S3 | XXZ chain, open, H = sum over bonds of XX + YY + 0.5 ZZ, no field | 6 (2 layers) | Reference: a singlet on each of the pairs (0,1), (2,3), (4,5). Per layer, first the bonds between pairs, (1,2) and (3,4), then the bonds inside pairs; on each bond RXX and RYY with one shared angle, and RZZ | Spin flip F = X on every qubit (value -1); leakage from the zero-magnetization sector, measured by the expectation of M squared (value 0) | held-out subject |

Code: `src/subjects.py`, `src/h2.py`, `src/xxz.py`. The coefficients of S2 are used exactly as printed in Eq. (5) of the cited paper. An independent computation (PySCF integrals, OpenFermion Jordan-Wigner transformation, spin orbitals interleaved with qubits 0 and 1 the two spins of the bonding orbital) gives the same 15 Pauli terms; every coefficient rounds to the printed value, the largest difference being 4.8e-6, and the lowest eigenvalue differs from that of the printed operator by 9.3e-6, against a tolerance of 0.002058.

Tolerances: S1 0.0759, 0.1296, 0.1838 at 4, 6, 8 qubits; S2 0.002058; S3 0.0892. On S2 the Hartree-Fock reference makes the tolerance comparable to chemical accuracy; a reference prepared by the library's `efficient_su2` circuit at zero parameters would have counted the uncorrelated Hartree-Fock state as correct. On S3 the Neel state cannot be used as the reference: every gate of the ansatz commutes with F, the Neel state has expectation 0 of F, so every state prepared from it would lie at least 1.008 above E0 while the tolerance is 0.0892; the singlet-pair reference has F = -1 and zero magnetization.

**Held-out subject.** S3 is held out from the development of the stochastic testing method. Its specification, its exact characterization (depth rule, labels of the fault instances at the pilot points, exposure conditions) and its proven properties were established before the freeze; these use exact calculation and no stochastic detection result. Before the freeze S3 was executed in three ways, kept apart: in a software rehearsal on separate, retired seed roots with short budgets, which tested the software end to end with faults and whose outputs, including tables of the S3 comparisons, were reviewed for correctness of the software; in the scientific pilot, fault-free only, to time the runs; and never on the production calibration and evaluation roots. No stochastic detection result of S3 was used to select a signal, threshold, budget, optimizer setting or other methodological choice.

### 3.2 Depth

The depth of each subject is the smallest number of layers at which a reference optimizer (L-BFGS-B with exact statevector energies and exact gradients by the adjoint method; `src/labels.py`, `src/exact.py`) reaches E0 within 1e-6 from at least 18 of 20 starts drawn as in the primary initialization. The rule is empirical: reaching the target exhibits a solution; failing to reach it does not prove that none exists. The depths in the table above were obtained by this rule, each from 20 of 20 starts.

### 3.3 Instances specific to a subject

On S1, M1 flips the sign of the coupling term -Z0Z1 and of the field term -X on qubit 0; M2 drops -Z0Z1. On S2, M1 acts on the single-qubit term Z0 and the coupling term Z0Z1, M2 drops Z0Z1, and I1 omits one of the two Hartree-Fock X gates. On S3, M1 acts on the edge XX term and the middle ZZ term, M2 drops Z0Z1, and I1 omits one X of the singlet preparation. Terms are identified by their Pauli string. Every property established for S1 is derived again for S2 and S3.

### 3.4 Exact characterization (Block 0)

Every fault instance is characterized by exact calculation before any test (`src/labels.py`, `src/block0.py`). Proof and observation are kept apart: a label of the first kind is given only from an argument, a label of the second kind only from an exhibited point, and everything else is "unresolved".

For circuit, reference-state and control instances:

| Label | Values | Basis |
|---|---|---|
| function | changed or not | exact energy at 20 random points compared with the source |
| symmetry value | +1, -1, 0, varies | observed at 20 random points and compared with the proven value where one exists |
| minimum | restricted, reachable, unresolved | restricted: a proven lower bound above E0; reachable: a point within 1e-6 of E0 exhibited and stored |
| region | outside, inside, unresolved | outside: a proven lower bound above E0 + eps; inside: a point within eps exhibited and stored |

For faults of the measurement path, the value the faulty program reports for a state is the expectation of a fixed effective operator. Labels: whether the objective changes; the proven bound on the reported value (restricted, preserved, lower, unresolved); the true energy at the exhibited point with the lowest reported value, and whether that point lies in the correctness region. A statement about an exhibited point and a proof about every reachable state are never pooled.

An optimization that fails to reach a target proves nothing. Headline statements about result-changing faults use only instances labelled outside (proven) and inside (exhibited); unresolved instances are reported in their own row.

### 3.5 Propositions

Statements established by proof or exact calculation and used by the study. They fix labels, expected values and cells of the fault-by-check matrix; a cell fixed by a proposition is marked "by construction" or "by theorem" and is not counted in any detection rate. A violation in the implementation means a bug or an error in the argument and stops the study until resolved. The proofs are part of the paper; the tests in `tests/` check the propositions on the subjects named.

| Id | Statement | Scope |
|---|---|---|
| P1 | Every prepared state has energy at least E0 | all |
| P2 | Each of R1 to R6 and R9 maps the exact energy as stated | all |
| P3 | A shifted angle is a reparametrization (same attainable minimum), provided the shifted gate is the only gate using its parameter, or all gates sharing it are shifted alike | S1; S2; not S3, where RXX and RYY share an angle |
| P4 | Two different energy functions differ at a random point with probability 1, so equality at random points is strong evidence, not proof | all |
| P5 | An optimizer fault leaves the objective at every fixed point and the 76 setup evaluations unchanged: no fixed-parameter check can see it | O1 to O8 |
| P6 | A relation that leaves the measurement path untouched (R1, R2, R3) cannot expose an estimator fault present in both runs | M4 to M7 |
| P7 | Identical evaluations and the same optimizer seed give identical traces | all |
| P8 | Parity: +1 for instances that only change angles, remove or move commuting gates, or tie parameters; -1 for an X before the reference layer; 0 for a Hadamard replacement or a missing reference Hadamard; not fixed for an axis replacement | S1 |
| P9 | Sector bound: a state with symmetry value s has energy at least (1+s)/2 E_plus + (1-s)/2 E_minus, for a symmetry with eigenvalues +1, -1 that commutes with H | any such symmetry |
| P10 | Cut chain: a bond without coupling in every layer bounds the energy below by the sum of the ground energies of the pieces; at 4, 6, 8 qubits this lies above the tolerance, so A8 is outside the region with parity +1 | S1 |
| P11 | Under M3 the lowest reported energy equals the lowest energy of the correct program while the prepared state has the highest energy | S1, even length |
| P12 | M1 keeps the spectrum; on a coupling term the faulty objective is the correct one with the angles of that bond negated, so the reported optimum is preserved; on a field term the reported energy is bounded by the odd-sector minimum | S1 |
| P13 | M5 is source-input equivalent on S1 (the chain and P are their own mirror image) and not on other inputs | S1 |
| P14 | Exposure of the measurement faults by R4, R5, R6 with the fault in both runs: no single relation exposes every fault; every tested instance is exposed by at least one | S1, in the infinite-shot limit |
| P15 | With the same fault in both runs, R7, R8, R9 are violated by none of O1 to O7, and by O8 whenever its random stream makes an observable difference | S1, with exposure conditions |
| P16 | The conformance check is violated by each of O1 to O7 in a specific part and satisfied by O8; O2 only where the trust region would have limited the step, O3, O5, O6 where the step is not zero, O7 where the last accepted point differs from the average | S1, with exposure conditions |
| P17 | O4 and O7 do not act before the loop ends, so over the common prefix the trajectory has the law of a correct run in both designs | all |
| P18 | Parity from ideal shots with the rule "flag on any wrong-sector outcome": a state wholly in the correct sector is never flagged, one wholly outside always; partial leakage with probability 1 - (1-p)^N | S1, without noise |
| P19 | Parity under N1 of the fault-free circuit: s (1 - l1)^g1 (1 - l2)^g2 (1 - 2r)^n, with the gate counts of the circuit, reference and basis-change gates included; also for mutants whose parity observable keeps full support | S1 |
| P20 | A conformal threshold flags a valid pair with probability at most alpha, marginally, under exchangeability | all |
| P21 | A state of definite parity gives equal probability to a bit string and its complement in the Z basis | S1 |
| P22 | At fixed parameters and on fixed bases, M1, M2, M3, M5, M6, M7 leave the outcome distributions unchanged | all |
| P23 | A product state across a bipartition has fidelity at most s with a given state (s its largest squared Schmidt coefficient), hence energy at least E0 + (1 - s)(E1 - E0); on S2 every bond gives a bound above the tolerance | S2 |
| P24 | A1, I1, A4 and A5 prepare at every point the state the source prepares at a shifted point: they change the energy function and the start of a run, not the reachable states | S2 |
| P25 | M1 or M2 on the term Z0Z1 lowers the reported minimum and keeps the ground state as the unique minimizer: the program reports less than E0 for the right state | S2 |
| P26 | M5 reports the mirror image of H: same spectrum, attained wherever the source attains E0, with the mirrored state above the region | S2 |
| P27 | The energy is even in the parameter vector (energy symmetry); only faults that break the underlying symmetries violate it (A4, A5 on S1; A3, A4, A5, some A2 and single-qubit M4 on S2) | S1, S2, S3 |
| P28 | Transformations that keep the function of every circuit expose no fault of locations A, I, C under the primary reading; under the other reading, reordering exposes faults placed by gate position (Section 5.3) | all |
| P29 | Exact exposure of circuit and reference faults by the energy symmetry, the zero-point energy and the symmetry value; none of these sees A6, A7, A8 (or C1, C2) | S1, S2 |
| P30 | Every gate of the ansatz commutes with F; I1 changes F or the magnetization depending on which qubit of a pair it affects, and is outside the region | S3 |
| P31 | A sufficient condition on a circuit for conserving the magnetization; which instances satisfy it | S3 |
| P32 | Cut between two singlet pairs: energy bound above the tolerance; a bond inside a pair gives no bound, so the label of A8 depends on the bond | S3 |
| P33 | A1 coincides with I1 and A3 has no target | S3 |
| P34 | M3 and M5 do not change the Hamiltonian or the symmetries on the source input; they are exposed only by relations whose follow-up input breaks that property | S3 |
| P35 | Reported minima and true energies of the measurement faults in the reachable sector | S3 |
| P36 | Coincidences of objectives that follow from conserved magnetization, in the infinite-shot noiseless limit; the programs still differ in finite-shot estimates | S3 |
| P38 | Spin flip of the fault-free circuit under depolarizing noise and readout error: -(1 - l1)^12 (1 - l2)^(15L + 3) (1 - 2r)^6 for L layers | S3 |

## 4. Fault model

### 4.1 Locations and operators

Locations: ansatz (A), initial state (I), Hamiltonian and measurement path (M), optimizer loop (O). Controls (C) change the ansatz without being faults of interest.

Every operator stands for a programming mistake and is in the set for a property the study needs and the other operators do not have. Origin: **established** operators are the same operation as an operator of published quantum mutation tools or a documented class of real faults; **adapted** operators are a published operation changed in magnitude or scope; **project-designed** operators are defined for this study or for the author's earlier study, and the published work they relate to is named at the level it supports (the same mechanism, or only the same category of fault). The full justification, with the sources, is part of the paper.

| Id | Operator | Mistake it stands for | Property it contributes | Origin |
|---|---|---|---|---|
| A1 | Pauli-X before the circuit on one qubit | a stray gate, or a qubit prepared in the wrong basis state | moves the state to another symmetry sector: the reference for what a symmetry check sees at once | established (gate insertion; extra-gate bugs) |
| A2 | One rotation about another axis | a wrong gate in a layer | changes the function without a symmetry argument fixing its effect; labelled from exhibited points | established (gate replacement) |
| A3 | One rotation replaced by a Hadamard | a parametrized gate replaced by a fixed one | removes a parameter; on S1 mixes the two parity sectors equally | established (gate replacement) |
| A4 | One parameter shifted by pi/4 | a constant offset in an angle (default, unit, phase convention) | changes the energy function and the start of a run but, where the shifted gate is the only user of its parameter, nothing the optimizer can reach (a reparametrization) | established (parameter mutation) |
| A5 | Two parameters shifted by pi/2 | as A4, at two places, larger offset | the same property at a larger distance from the source | adapted (A4 doubled and enlarged) |
| A6 | One third of the two-qubit gates removed, at random | entangling gates lost in construction | on S1 keeps the symmetry value and changes both the function and the number of noisy gates | established (gate deletion; missing-gate bugs) |
| A7 | Two gates bound to the same parameter | an index reused when parameters are assigned to gates | restricts the family of states without removing a gate: gate counts and noise exposure are the source's | project-designed (mechanism level: parameter re-attachment) |
| A8 | One bond skipped in every layer | a wrong loop bound or bond list when a layer is built | a proven result-changing effect while every symmetry value the circuit fixes is kept | project-designed (category level: ansatz construction) |
| I1 | One gate of the reference-state preparation missing on one qubit | the reference state built incompletely | a fault of the input state whose effect depends on the subject in a derivable way | project-designed (mechanism level: missing preparation layer) |
| C1 | A6 with each removed gate kept at angle zero (on S2 a controlled phase of angle zero in place of CZ) | matched control, not a fault | the function of A6 with the gate count of the source: a difference between A6 and C1 under noise is caused by the gate count | project-designed control |
| C2 | The A6 gates moved to other qubit pairs | matched control, not a fault | the function changes and the number of gates of each kind does not | project-designed control (mechanism level: gate re-targeting) |
| M1 | Sign of one coefficient flipped (a coupling term; a field term) | a sign error when the Hamiltonian is assembled | on S1 the reported optimum is right and the state is wrong | established (Hamiltonian sign mutation) |
| M2 | One term dropped | a term lost when the operator is built or grouped | a second corruption of the same term as M1, with another signature; can change the grouping into bases | project-designed (category level) |
| M3 | Coefficients replaced by absolute values | a sign lost in handling the coefficients | its effect is decided by the signs present in the input: maximal on S1, none on S3 | project-designed (category level) |
| M4 | Basis-change gates missing for one Pauli letter | the measurement circuit built without the rotation into the measured basis | the only estimator fault that changes the circuits that are run | project-designed (category level) |
| M5 | Qubit order reversed when reading outcomes | an endianness error between circuit and bit strings | no fault on a mirror-symmetric input (S1, S3), result-changing on S2: equivalence belongs to the pair of operator and input | project-designed (category level: measurement ordering errors) |
| M6 | Sum per basis divided by the number of terms | a mean taken where a sum was meant | corrupts the reported number while the state can stay right | project-designed (category level) |
| M7 | One basis counted twice | a group of terms added twice | a second combination fault, with an error of another form than M6 | project-designed (category level) |
| O1 | Perturbation of the gradient estimate tripled (calibration unchanged) | a wrong constant in the finite-difference step | a fault of the gradient estimate that leaves the update rule intact | project-designed in the earlier study; category level: hyper-parameter changes derived from real deep-learning faults |
| O2 | Trust region disabled | a safeguard switched off | acts only at some iterations: a run can be unchanged | project-designed in the earlier study; mechanism level: change of gradient clipping |
| O3 | Update sign flipped | a sign error in the update | the fault of the update rule itself | project-designed (category level: miscalculation) |
| O4 | Budget halved | the iteration count taken wrongly | changes nothing before the loop ends | project-designed in the earlier study; mechanism level: change of the number of epochs |
| O5, O6 | Learning rate halved, doubled | a wrong scale of the step | changes only the size of each step; their effects are not mirror images, since blocking rejects large steps | project-designed in the earlier study; O5 mechanism level (learning rate decreased); O6 category level (the published operator only decreases) |
| O7 | Last accepted point returned instead of the average of the last five | the return statement uses the wrong variable | the whole trajectory is correct and only the returned point differs | project-designed (category level: handling of intermediate results) |
| O8 | Loop randomness not taken from the requested seed | a second random generator left unseeded | a fault only against reproducibility; the distribution of results is unchanged | adapted (unset global seed; unsynced seeds as a cause of flaky tests) |

Code: `src/faults.py`, `src/measurement_faults.py`, `src/optimizer_faults.py`. Estimator faults (M4 to M7) affect every operator the program estimates, the symmetry operator included. O8 is a fault only against the requirement that a run is reproducible from its seed; it does not change the distribution of results and is reported apart. The optimizer faults are defined relative to the configuration the program is specified to use (Section 6.2); a fault that coincides with another valid configuration of the optimizer remains a fault relative to that specification.

### 4.2 Instances and catalogues

One instance per operator per starting point, drawn from a seed that depends on subject, operator and point (`src/instances.py`). A1, I1: qubit = point modulo the number of qubits. A2, A3, A4: one rotation from the early, middle or late third of the circuit (point modulo 3). A5, A7: two different rotations at random. A6: one third of the two-qubit gates at random; C1 and C2 use the positions of A6 at the same point. A8: bond = point modulo the number of bonds. Measurement and optimizer faults have one instance, the same at every point.

| Subject | Complete-run catalogue | Instances |
|---|---|---|
| S1 at 4 qubits, S2 | A1 to A8, C1, C2, I1; M1 (two instances), M3, M4 (letter X, all qubits), M6, M7 (first basis); O1 to O8 | 25 |
| S1 at 6 and 8 qubits | A1, A2, I1, A4, A6 with C1, A8; M1 (two instances), M3; O1, O3, O4, O7, O8 | 15 |
| S3 | A2, I1, A4, A6 with C1, A8; M1 (edge XX, middle ZZ), M4; O1, O3, O4, O7, O8 | 14 |

On S3, A1 on a qubit coincides with the I1 instance of that qubit and A3 has no target, so neither is used. M2 and M5 are run at fixed parameters only. The catalogue of every confirmatory cell is checked instance by instance against the configuration when the manifest is written and when it is loaded (`src/freeze.py`).

## 5. Relations and checks

### 5.1 Relations

| Id | Relation | Expected for a correct program | Use |
|---|---|---|---|
| R0 | Rerun with new measurement seeds | same distribution | calibration; valid pair |
| R1 | Barrier inserted | energy unchanged | code check |
| R2 | X.X inserted on each qubit | energy unchanged without gate noise | valid pair without noise |
| R3 | One parameter shifted, starting point compensated | same run in shifted coordinates | code check |
| R4 | Qubits relabelled in circuit and observables | energy and symmetry value unchanged | valid pair; exposure of measurement faults |
| R5 | H replaced by aH + b | E' = aE + b | exposure of measurement faults (fixed parameters) |
| R6a | Terms listed in another order | energy unchanged | exposure of measurement faults |
| R6b | One term split in two | energy unchanged | exposure of measurement faults |
| R6c | Hadamard on every qubit, operators conjugated | energy and symmetry value unchanged | exposure of measurement faults, without noise |
| R7 | A run equals the beginning of a run with a larger budget | identical prefix | run relation |
| R8 | Two executions with the same seeds | identical | run relation |
| R9 | H replaced by H + b | same points and decisions, energies larger by b | run relation |
| NEG | Parameter vector negated | E(-theta) = E(theta) | energy symmetry, on all three subjects |

Only checks whose oracle is a relation between executions of the same program are called metamorphic. A relation is used under noise only where a correct program still satisfies it there: R0, R1, R4 (the noise model is the same on every qubit), R5, R9, R6b, NEG, and R6a where the measurement bases are unchanged. R2, R6c and reordering of commuting gates are not used under noise, because the inserted or reordered gates carry errors of their own and a correct program is not guaranteed to satisfy them; this is reported as a limit of their applicability. In this simulation there is no compilation step and the noise is the same on every qubit, so for a correct program R1, R3 and R4 are statistically reruns, as is R2 without noise; they are not reported as relations tested and found valid. R7, R8 and R9 need identical seeds and apply in simulation only.

### 5.2 The checks

| Check | Oracle source | Scope | Signal |
|---|---|---|---|
| Fixed-parameter comparison with the source | trusted version | 5 random parameter points | energy |
| Distribution distance with the source (baseline) | trusted version | the same 5 points | outcome frequencies on the source's bases (Hellinger distance) |
| Hamiltonian relations (R4, R5, R6), energy symmetry | relation | fixed parameters | energy |
| Zero-point energy against its specified value | known value | fixed parameters (shot-based, without noise) | energy |
| Symmetry value against its specified value | known value | the final point of a complete run | symmetry value |
| Trace-based conformance check (one recorded run against the update and return rules of the optimizer) | known value (specification) | one complete run | points and decisions |
| Run relations R7, R8, R9 and the count of performed iterations | relation | two complete runs | points, decisions, energy |
| Two-run comparison with the source | trusted version | two complete runs | energy and symmetry value |
| Convergence oracle (baseline) | known value (E0) | one complete run | final energy |
| Multi-run statistical comparison (baseline) | trusted version | 2n complete runs | final energies |

### 5.3 Rules of the checks without a trusted version

No tolerance of these checks is taken from a fault-free program; each comes from the program under test.

- **Relations at fixed parameters (Blocks 4a, 4b).** For a relation E' = aE + b, the residual at a parameter point is R = E'^ - a E^ - b, with Var(R) = Var(E'^) + a^2 Var(E^), the two evaluations being sampled independently. Each reported value is the mean of 16 batch values Y_1, ..., Y_16 reported by the program under test (2048 shots per basis divided into 16 batches of 128; the batches add no shots); its variance is estimated as s^2/16 with s^2 = (1/15) sum (Y_i - mean)^2. Statistic per point t_k = R_k / sqrt(estimated Var(R_k)), with its own Welch degrees of freedom, and a two-sided p-value p_k. Verdict over the K = 5 random parameter points: flagged when the smallest p_k is below 0.05/5 = 0.01 (Bonferroni, which needs no independence between the points). Zero variance: if both sides have zero estimated variance, flagged exactly when |R| > 1e-9; if one side has zero variance, the other side's variance with its 15 degrees of freedom is used. The test is approximate, without a finite-sample guarantee. Its flag rate on the fault-free program is reported as validation and sets nothing (`src/tolerance.py`).
- **Known values.** The zero-point energy, at fixed parameters in shot-based mode without noise, is tested against the energy of the circuit as specified at zero parameters, by the t-test on its 16 batch values. The symmetry value is tested at the final point of a complete run against its specified value: without noise exactly, a single deviating shot being a violation where a proposition gives the value in every shot; under noise as in Section 9. Which circuit faults the energy symmetry, the zero-point energy and the symmetry value can expose at all is established exactly (P29).
- **Run relations (Block 4c).** R7 (prefix of a longer run) and R8 (replay) by exact equality of points, values and decisions; R9 (added constant b = 1) with tolerance 1e-9 on the values and exact equality of points and decisions. The count of performed iterations is checked against the count requested.
- **Trace-based conformance check.** One recorded run is checked against the update and return rules of the specified optimizer configuration: calibrated learning rate and perturbation, blocking, trust region, accept and reject decisions, the returned point and the number of iterations. Each optimizer fault O1 to O7 violates it in a specific part under stated conditions; O8 satisfies it.
- **Reordering of commuting gates.** Two readings of where a circuit fault sits are distinguished. Primary reading: the fault is in the construction of the circuit and the tester transforms the circuit that was built; a transformation that keeps the function of every circuit (barrier, identity insertion, relabelling, reordering of commuting gates under a sufficient commutation condition) then keeps the function of the faulty circuit, so the relation holds for every program and exposes no fault of locations A, I or C. Other reading: a faulty component receives the circuit and acts at a recorded gate position; reordering then exposes faults placed by gate position (A2 to A7, C1, C2) and not those placed by qubit or bond (A1, A8, I1). The second reading is analysed in exact simulation only, with three outcomes per instance (exposed, not exposed, not applicable when the recorded change cannot be made in the transformed circuit; `tests/test_circuit_checks.py`); neither reading is evaluated stochastically.

### 5.4 Further comparators

- **Variance comparator** (after Yamaguchi and Ishikawa): AC_A = |<A^2> - <A>^2| on the final evaluation of a run, with A the subject's symmetry operator as reported by the program under test (so estimator faults act on it); for an operator with eigenvalues +1 and -1, <A^2> = 1 is not measured; for the particle number on S2 the square is recorded from the Z basis. Their three-sigma rule, sigma_AC = sqrt(sigma^2(<A^2>) + 4 <A>^2 sigma^2(<A>)), is reported as their rule, beside our calibrated thresholds; our false-alarm bound is not attributed to it. The comparator sees departure from an eigenstate of A, not the sector: a state wholly in the wrong sector gives 0, while the known-value check gives the largest deviation. Their health check is not reproduced: for an operator that commutes with H the commutator vanishes, and a faithful copy would need a second estimation path; only their acceptance statistic is compared.
- **Spectrum check** (after MetaMorphQ): the lowest eigenvalue of the operator the faulty program builds, compared with E0 by exact diagonalization, for M1 to M3. It needs no execution, its cost grows with the dimension of the operator, and it sees a fault that changes the lowest eigenvalue of the operator and none that acts after the operator is built (`src/baselines.py`).
- **Dominant-output oracle** (judging a circuit by its most probable bit string): not usable on S1, because a state of definite parity gives equal probability to a bit string and its complement; stated, not run.

### 5.5 Signals of the two-run comparison

For a source run and a follow-up run from the same starting point:

- **Setup:** the 26 evaluations at the starting point (difference of means) and the 76 evaluations of the setup phase (mean absolute difference); a fixed-parameter comparison obtained inside a run.
- **Trajectory:** the candidate evaluation of every iteration, rejected candidates included; statistic D1, the mean over iterations of the absolute difference, with D2, the absolute difference of means, reported beside it. The same form for the symmetry value.
- **Final:** absolute difference of the returned energies.
- **Combined (time):** final or energy trajectory, each with its threshold at half the error rate.
- **Combined (observable):** energy trajectory or symmetry trajectory, each at half the error rate. The symmetry signal is parity on S1, particle number on S2, spin flip on S3.

An ablation at one false-alarm bound (final, energy trajectory, symmetry trajectory, both Combined rules) is reported descriptively, per operator, design and mode.

### 5.6 Designs for two runs

Both runs start from the same initial point. **Independent:** different optimizer random directions, different measurement outcomes. **Optimizer-shared:** the same optimizer random directions, different measurement outcomes (common random numbers applied to one of the two random streams). A third, **controlled** design shares both streams and serves only the controlled comparison (Block 3c) and the run relations (Block 4c); it is neither an oracle nor a detection design.

### 5.7 Baselines from the literature

- **Distribution distance at fixed parameters:** the largest Hellinger distance over the 5 points and the source's measurement bases, calibrated like the energy comparison. Not applicable to M1, M2, M3, M5, M6, M7, which leave the outcome distributions on fixed bases unchanged.
- **Convergence oracle:** a run fails if its reported energy differs from E0 by more than the tolerance; reported as a rate over evaluation points with the rate on the fault-free program beside it, and as pass or fail at one designated starting point.
- **Multi-run statistical comparisons:** for instances that are the same at every point (M1, M3, O1 to O7), paired Wilcoxon signed-rank test and paired t-test with effect size at least 0.5 on groups of n = 5, 10, 20, 30 pairs drawn from the evaluation runs, 1000 groups each, with the same procedure on valid pairs for the false-alarm rate.

## 6. Experimental configuration

The production configuration is `configurations/production.json` (campaign `study`); the cells of the confirmatory analysis are named in `configurations/production_roles.json`.

### 6.1 Execution modes and noise

- **Modes:** exact (statevector), shot-based without noise, and shot-based with gate noise and readout error.
- **Measurement path:** terms grouped into qubit-wise commuting bases; outcomes drawn from the exact outcome probabilities of the measured circuit; energy and symmetry value from the same shots (`src/sampling.py`); validated against Qiskit Aer.
- **Shots:** 2048 per measurement basis on every subject, in 16 batches of 128.
- **Noise model N1 (primary):** depolarizing error with parameter 0.001 on one-qubit gates except RZ, 0.01 on two-qubit gates, symmetric readout error 0.02, attached to every gate of the measured circuit (reference preparation and basis changes included), without a compilation step (`src/noise.py`). **N2:** N1 with error 0.001 on RZ as well. **Doubled N1:** every rate of N1 doubled. N2 and doubled N1 are used at fixed parameters. The rates are design choices of a transparent synthetic model, not estimates of a device; cross-checked against the Aer density-matrix simulator. The depolarizing parameter follows Aer's convention (each non-identity Pauli error with probability lambda/4^k). The channel is part of the specification of the experiment: a parity check sees an error only if it anticommutes with the parity operator; for P = X on every qubit, two of the three one-qubit Pauli errors and eight of the fifteen two-qubit Pauli errors are visible, and a readout flip in the basis where the parity is read always is. These fractions are reported with H4a, H8 and H9; another channel would give other results for them.

### 6.2 Optimizer

SPSA from `qiskit-algorithms`, unmodified, with perturbation 0.4 and target magnitude pi/5 passed to the library's calibration; calibration of the learning rate, blocking, trust region and the return of the average of the last five accepted points are the library's (`src/vqe.py`, settings `candidate-1` in `src/driver.py`). A run of budget B performs 77 + 3B energy evaluations: 50 for calibration, 1 initial, 25 noise repeats, 3 per iteration, 1 final. Costs are counted from the recorded trace. Budget: 1600 iterations on every subject and size. Initial points: uniform in [-0.1, 0.1] in every parameter around the reference point (primary); uniform in [-pi, pi] for the sensitivity condition, as the same draw at the larger width.

### 6.3 Sets of starting points and seeds

Every seed is derived from a root integer and a label (`src/seeds.py`). Three disjoint sets use three roots: pilot 20261204 (used before the freeze only), calibration 20261205 and evaluation 20261206 (not used before the freeze).

- The initial point depends on subject and point and is shared by the source and all its follow-ups; one source run per point serves all follow-ups and both designs, so the starting point is the statistical unit.
- Fault positions depend on subject, operator and point.
- Measurement outcomes: one seed per evaluation, different between source and follow-up in the two detection designs.
- No seed depends on the block or the campaign name; the same run in two blocks is the same data and is never counted twice.

### 6.4 Blocks

| Block | Content | Points |
|---|---|---|
| 0 | Exact characterization: labels of every instance at every evaluation point; labels of measurement faults; depth rule | evaluation set |
| 1a | Fixed-parameter regression: the source and every A, C, I and M instance at 5 random parameter points (and the zero point), shot-based and noisy (N1); calibration on two samplings of the source; the exact version of the comparison is the function label of Block 0 | calibration 200; evaluation 200 (S1 at 4 qubits, S2), 100 (S1 at 6 and 8, S3) |
| 1b | Complete runs: source, valid pairs and the catalogue, both designs, with checkpoints at 60, 120, 200, 400, 800 iterations; shot-based and noisy (N1), except S1 at 8 qubits, shot-based only | as Block 1a |
| 3 | Initialization sensitivity: S1 at 4 qubits, full-range initial points, shot-based, optimizer-shared, A4, A7, A6, C1, I1, M3, O3, O5 and valid pairs R0, R2, R4, own calibration | calibration 200; evaluation 50, matched to the primary points |
| 3c | Controlled comparison: S1 at 4 qubits and S2, shot-based, every instance of Block 1b, with R0 and R1 | evaluation 50 |
| 4a | Circuit and reference state without a trusted version, at fixed parameters: energy symmetry in exact, shot-based, N1, N2 and doubled N1 mode; zero-point energy in shot-based mode without noise. The symmetry value of these programs is checked at the final point of the complete runs of Block 1b | evaluation set |
| 4b | Measurement path without a trusted version: M1 to M7 under R4, R5, R6a, R6b, R6c (not under noise), R9 and the energy symmetry; the same modes | evaluation set |
| 4c | Run relations R7, R8, R9 and the conformance check: fault-free and O1 to O8, S1 at 4 qubits and S2, shot-based | evaluation 50 |
| exact | Complete runs in exact mode: S1 at 4 qubits and S2, optimizer-shared, the 19 instances of priority 1 | evaluation 50 |

Valid pairs per design: R0, R2, R4 without noise; R0, R4 under noise; R0 only on the calibration set.

**Checkpoints (budget dependence, H6).** At each checkpoint the point the program under test would have returned at that budget is reconstructed from the trace by its own return rule (the average of the last five accepted points; for O7 the last accepted point; for O4 the checkpoint is at the halved budget) and its energy is measured with a separate checkpoint seed; the true energy is recorded too. Checkpoints are taken in Block 1b only, on the evaluation and the calibration sets alike, so that each budget has its own thresholds.

**Controlled comparison (Block 3c).** Reported per operator: the share of pairs whose records differ at all, the evaluation index of the first difference, and the size of the difference in each signal over the setup segment and the whole run, beside the valid-pair thresholds of the two detection designs. Expected beforehand, in three grades: must be identical (R0, R1, and C1 against A6 compared with each other), otherwise the driver is wrong; expected to differ in most pairs but not all (function-changing instances and O1 to O7; a pair with identical records is counted as non-exposure); an error to resolve before anything else is read (a difference in the first grade, or a fault whose records are identical in every pair although its label says the function changes). O4 (compared over the common prefix) and O8 are listed apart. Equal measurement seeds give equal outcomes only when the outcome probabilities and the order of the bases are equal; otherwise the two draws are coupled, not replayed. The convergence oracle, the multi-run comparisons, the known symmetry value at the final point, the variance comparator and the conformance check are computed from the stored runs of Block 1b without further executions. Not run in this study: labels at depths other than the rule depth; complete runs under noise at 8 qubits; long runs beyond the budget; statistical relations over complete runs; a second optimizer setting; shot levels at fixed parameters; hardware.

## 7. Decision rules

- **One threshold per cell:** subject, size, mode, design, signal, statistic and budget. A pair is judged by the threshold of its own cell.
- **Threshold:** conformal cut at alpha = 0.05: with n calibration scores, the ceil((n+1)(1-alpha))-th smallest; with n = 200 the 191st; for each half of a Combined rule the 196th. A new valid pair exceeds the threshold with probability at most 10/201 under exchangeability of calibration and evaluation points. The bound concerns false alarms per valid pair only; it says nothing about detection power, and no bound over a whole suite of tests is claimed.
- **Rates:** a detection rate is the estimated probability that one test (one pair) flags the fault, over starting points. Every rate is reported with the valid-pair rate of the same rule beside it, per operator and pooled.
- **Threshold sensitivity and ROC:** for the calibrated checks (Blocks 1a and 1b), detection and valid-pair rates at 1%, 5% and 10%, and the area under the ROC curve of each signal, faults against valid pairs.
- **Uncertainty:** cluster bootstrap over starting points, 20,000 resamples; a resample takes everything recorded at a point together. Rates of a single verdict per point carry an exact (Clopper-Pearson) interval.
- **Calibration checks** (not guaranteed; a failure is a finding, investigated before anything else is read): K1, the valid-pair rate on the evaluation set is consistent with alpha for every signal and design, allowing for sampling variation in both sets; K2, for the fault-free program the relations in use under noise (R4, R5, R9, R6a, R6b, energy symmetry) hold in the noisy limit of infinitely many shots under N1, N2 and doubled N1, deviations being reported as limits of applicability, not as false alarms; K3, with all seeds shared and no noise, R2, R3 and R4 reproduce the source trace to 1e-9, and how often rounding changes an optimizer decision is reported.

## 8. Hypotheses and confirmatory analysis

### 8.1 Confirmatory family

Twelve tests, each one hypothesis on one subject in one mode. Margins are 10 percentage points.

| Test | Statement | Kind |
|---|---|---|
| H1 S1, H1 S2 | For function-changing instances of A1 to A8, the fixed-parameter energy comparison (at 0.05) detects at a rate not lower by more than 10 points than Combined (time) under the optimizer-shared design, while using at most one twentieth of its measurement cost | non-inferiority, with a cost condition read from the recorded costs |
| H2 S1, H2 S2 | On the final signal, the optimizer-shared design detects more than the independent design, faults pooled | superiority |
| H3 S1, H3 S2 | Under the optimizer-shared design, the energy trajectory detects more than the final signal, faults pooled | superiority |
| H4a S1 | Under noise, for instances with a proven parity different from +1 (A1, A3, I1), the symmetry trajectory detects more than the energy trajectory (optimizer-shared) | superiority |
| H5 S1, H5 S2 | For O1 to O7 pooled, Combined (time) detects more under the optimizer-shared design than under the independent design | superiority |
| H8 S1 under noise | A6 is flagged by the symmetry trajectory more often than its control C1 (independent design) | superiority |
| H8 S1 without noise | A6 and C1 are flagged by the symmetry trajectory at rates that differ by less than 10 points (independent design) | equivalence |
| H10 (H3) S3 | On the held-out subject, the direction of H3 holds | superiority |

"Faults pooled" means every fault instance of the subject's complete-run catalogue (Section 4.2: the 25 instances on S1 at 4 qubits and on S2, the 14 on S3), without O8 and without the controls C1 and C2, which are reported apart. H8 without noise checks consistency with a proven property: by the parity proposition for S1, neither A6 nor C1 changes the parity, so without noise both symmetry scores are zero at every point.

### 8.2 Statistic, eligibility and p-values

For each test, Y_ij is 1 if the check flags instance j at starting point i. The statistic of a point, d_i, is the mean over the eligible instances of point i of the difference of the two flags being compared. Eligibility of an instance at a point is read from the labels of Block 0 and nothing else (for example, H1 uses function-changing instances; H4a instances with a proven symmetry value different from the intended one). A point without an eligible instance does not enter, and the number of such points is reported. The estimate is the mean of d_i.

The p-value of a test is the share of bootstrap resamples (20,000, over points) at or beyond the null value: at or below 0 for superiority; at or below -0.10 for non-inferiority; for equivalence, the larger of the shares at or below -0.10 and at or above +0.10. The share is computed as (k + 1)/(20,000 + 1) for k resamples at or beyond the null value, so a p-value cannot be smaller than 1/20,001. These p-values are approximate.

**Degenerate case.** If all n values d_i are equal to c, the bootstrap says nothing about the population and is replaced by a bound that uses only that each d_i lies between -1 and 1: superiority p = (1/(1+c))^n for c > 0 (1 otherwise); non-inferiority p = (0.9/(1+c))^n for c > -0.10 (1 otherwise); equivalence p = (0.9/(1-|c|))^n for |c| < 0.10 (1 otherwise). The case is reported as degenerate, with c, n and the bound.

**Multiplicity.** Holm's step-down procedure over the 12 tests at family-wise level 0.05. Since the p-values are approximate, the family-wise control is approximate. A hypothesis with several tests is supported only if all its tests are rejected; for H1 the cost condition must also hold. A test that is not rejected does not show that the two rates are equal. Every test is reported with its estimate, its unadjusted 95% percentile interval (labelled as such) and its Holm-adjusted p-value; the verdict is read from the adjusted p-value only.

The analysis refuses to compute a confirmatory result unless the campaign is complete, every stored file is readable and matches the frozen configuration, every test of the family can be computed, the level is the frozen one, and the code is the frozen commit with nothing modified, unless a departure is recorded (Section 12).

### 8.3 Descriptive analyses

Reported with estimates and intervals and without a verdict: H7 (reparametrizations A4, A5 against other function-changing, reachable instances A2, A7, C2; final signal, independent design) on S1 and S2; the directions of H2 and H4a on S3; H1 under noise; H4a and H8 under the other design; H1 to H3 under noise; H4b (on S2, symmetry and energy trajectories within 10 points); H6 (final-signal detection at the largest against the smallest budget, by region label, from the checkpoints); H9 (known parity value under noise against the final signal on S1; the same comparison for the spin flip on S3); H11 (A8, proven outside the region with parity +1, against the valid-pair rate); H12 (M3, trajectory against final); the ablation; the controlled comparison; the run relations; the initialization sensitivity; the exact-mode runs; the multi-run comparisons; and detection by fault location, operator and position of the mutated gate. Results at 6 and 8 qubits are descriptive.

## 9. Known-value checks under noise

The reported symmetry value is tested against the value a proposition gives for the specified circuit under the stated noise model. On S1, s_expected = s (1 - l1)^g1 (1 - l2)^g2 (1 - 2r)^n, with g1, g2 the numbers of noisy one- and two-qubit gates of the circuit as specified, l1, l2 the depolarizing parameters and r the readout error; on S3 the analogous expression for the spin flip. Test: one-sample, two-sided t-test with 15 degrees of freedom on the 16 batch values at the final point, level 0.05; a zero sample variance is undecided, not flagged, and counted. Without noise, where a proposition gives the value in every shot, a single deviating shot is a violation. The check holds for the noise model as stated; with noise parameters estimated on a device its tolerance would again depend on calibration data. At 8 qubits there are no complete runs under noise, so this check is not evaluated there.

## 10. Decisions taken from the pilot

The pilot used the pilot root only. Every decision below was made by a rule written before the data it uses, or is a resource decision based on measured run times; none used a detection result of S3.

1. **Depths** were set by the rule of Section 3.2.
2. **SPSA configuration.** With the library's default settings, no budget up to 1600 brought 80% of fault-free runs into the correctness region on S1 at 4 qubits or on S2. A bounded investigation of four alternative settings of the perturbation and target magnitude was made, with the selection rule fixed before its runs; it selected the configuration of Section 6.2 (perturbation 0.4, target pi/5). No further optimizer or initialization adjustment was made.
3. **Budget.** Rule: the smallest of 60, 120, 200, 400, 800, 1600 iterations at which at least 80% of 30 fault-free shot-based pilot runs end with true energy inside the correctness region; if none qualifies, 1600 and an incompletely converged regime. Outcome: 1600 on every subject and size. S1 at 4 qubits qualified at 1600 (24 of 30); on 109 fault-free pilot runs at 1600, 86 (79%) ended inside the region. S2 and S1 at 6 and 8 qubits did not qualify (no fault-free pilot run inside the region); S3 takes the budget of S1 at 6 qubits. **On S2 and on S1 at 6 and 8 qubits the study therefore runs in an incompletely converged regime.** On S2 the runs stall near the Hartree-Fock reference (median gap 0.021 against a tolerance of 0.0021), and starts over the full range did not change this; on S1 at 6 and 8 qubits the gaps still decrease at 1600 iterations. The ansatz, depth and tolerances were not changed to obtain convergence. These are pilot observations; the production rates of convergence and of false alarms of the convergence baseline are measured on the evaluation data. The comparisons between runs remain applicable; no claim is made that detection rates would be those of a converged regime, or that detection effectiveness is unaffected by convergence.
4. **Shots on S2.** Rule: the budget rule is applied at 2048 shots per basis, then at 8192, then at 32768; if no count qualifies, 2048 is used unless a higher count raises the share of converged fault-free runs at 1600 iterations by at least 10 points. No count qualified or raised the share; 2048 is used.
5. **Size of the study.** Complete runs under noise at 8 qubits were left out: one such run takes about 16 minutes, 26 times its shot-based counterpart. Fixed-parameter checks under noise are kept at 8 qubits. No check is run beyond 8 qubits.
6. **Precision assessment.** The rule, fixed before the pilot data it uses: for every test with a margin (H1 on S1 and S2, H7 on S1, the equivalence half of H8) and for the three planned directions of H10 on S3 (those of H2, H3 and H4a), the expected difference and its standard error at the planned number of points are computed from the pilot. Non-inferiority is informative if the expected lower end of the one-sided interval lies above -0.10; equivalence if the expected interval fits inside -0.10 and +0.10; a direction on S3 if the difference seen on S1 and S2 could be shown at the eligible points of S3, using the standard errors of the corresponding tests on S1 and S2, since no detection result of S3 is used. If a direction on S3 could not be shown with 100 points, S3 was to be raised to up to 200 evaluation points; a test that could not be informative even so is declared descriptive before the freeze. The margin is not changed.
   *Data:* a precision pilot on the pilot root, at 30 evaluation points (0 to 29) and 79 separate calibration points (40 to 118), with the labels of Block 0 at those points: S1 at 4 qubits and S2, shot-based, both designs, the 24 instances of the catalogue without O8; S1 under noise, optimizer-shared, A1, A3 and I1; the matched fixed-parameter evaluations. 79 calibration points give exactly the nominal levels 0.05 (4/80) and 0.025 (2/80) of the conformal rule; with fewer points the halves of the Combined rule would have been stricter in the pilot than in production. Thresholds from 79 points are less precise than those from 200.
   *Computation:* the statistic per point of each test, exactly as in the confirmatory analysis; the planned eligible points of S1 and S2 are 200 times the share of pilot points with an eligible instance; the standard error at the planned points is the pilot standard deviation divided by the square root of their number (a normal approximation); the expected ends of the one-sided interval are given at the level 0.05 and at 0.05/15, the smallest level the Holm correction could leave a test of the planned family of 15. For the direction of H4a on S3 the eligible points were estimated as 50, from the share of eligible pilot points (20 of 40). A test whose pilot statistics are all equal is marked degenerate: its projected spread is zero, which is a property of the pilot sample, not a precision estimate.
   *Outcome:* H1 on S1 (pilot estimate +0.56) and on S2 (+0.69) informative; H7 on S1 not informative (pilot estimate -0.067, expected lower end -0.103 against the margin -0.10); H8 without noise degenerate (every pilot value 0) and informative, because the zero is structural (Section 8.1); the direction of H3 on S3 informative from S1 and from S2 at 100 points; the directions of H2 (pilot estimates +0.002 on S1, -0.002 on S2) and H4a (every pilot value 0) not informative at 100 points, nor at 200, since the expected difference is about zero. S3 therefore keeps 100 evaluation points, and H7 (S1 and S2) and the directions of H2 and H4a on S3 are descriptive; the family has 12 tests. The rule concerns only the tests with a margin and the directions of H10; other tests remain confirmatory whatever their pilot estimates. Detection results on S1 and S2 were thus seen at pilot points before the freeze; pilot runs are never pooled with calibration or evaluation data. The cost condition of H1 held in the pilot (share 0.001).
7. **Known-value check at 128 shots per batch.** Validated on the fault-free source runs and on A1, A3 and I1 of the precision pilot. No verdict was undecided, also under noise (expected parity 0.787). False alarms at the 5% level: 1 of 30 for the noisy source (exact 95% interval 0.0008 to 0.17), 0 of 30 for the noiseless source (0 to 0.12); for the zero-point energy of the fault-free program, 2 of 30 on S1 (0.008 to 0.22) and 0 of 30 on S2 (0 to 0.12). A1, A3 and I1 were flagged at every point. 30 points do not establish false-alarm control at 5%; the production rates are reported with their intervals.

## 11. Reporting

- Main table: fault (by location and label) against check, with detection rate, valid-pair rate and measurement cost per cell; cells fixed by a proposition are marked and not counted in headline rates.
- Counts reported separately: fault operators; distinct faulty programs; starting points; executions; verdicts.
- Every rate per operator as well as pooled, with the valid-pair rate of the same rule beside it; every number in the paper is recomputed from the stored records by the analysis code.
- Each confirmatory hypothesis is reported once, supported or not, with its tests, adjusted p-values and intervals; descriptive analyses in a separate table, named as descriptive.

## 12. Reproducibility

- **Repository:** the code (`src/`), its tests (`tests/`), the configurations (`configurations/`) and the frozen manifest. Required packages are pinned in `requirements.txt`; `requirements-windows.txt` lists the full environment of the machine on which the study was computed.
- **Running:** `python -m src.start configurations/production.json --results <directory> --workers 8` starts or continues the campaign; a stored run is never repeated. The results directory lies outside the repository. The code must be committed with nothing modified, and a campaign is continued only with the version it was started with.
- **Records:** every run and every evaluation at fixed parameters is one file, written once, holding its identity, program, seeds, every evaluation, the reported and the true values, the environment (code commit, package versions, machine) and its wall time. A check uses only what a tester would have; true values serve as ground truth for the analysis.
- **Analysis:** `python -m src.report --results <directory> --campaign study --out <directory>` recomputes every table from the stored files. The confirmatory analysis adds `--manifest configurations/manifest.json --confirmatory --frozen-commit <commit>`; it writes `analysis_metadata.json` beside the tables with the analysis commit, the frozen commit, the SHA-256 of the manifest and of the configuration, and any recorded departure.
- **Hashes:** every SHA-256 of the study (the configuration in the manifest, the manifest in `analysis_metadata.json`) is computed by `freeze.sha256` on the file with CRLF line endings read as LF, so that a checkout on Windows, where Git may write CRLF, gives the value of the committed file; any other change to the file changes the value.
- **Manifest:** `src/freeze.py` writes it once; it holds the SHA-256 of the configuration, the roles with their catalogues checked instance by instance, the confirmatory tests and those left out, the level 0.05, 20,000 resamples and the analysis seed.
- **Exact characterization:** Block 0 is computed on the same machine as the rest of the study, since long exact optimizations can differ in the last digits between machines.

## 13. Limitations inherent to the design

- The study uses simulation only, with a synthetic noise model; the known-value checks under noise depend on the noise model being known.
- Most subjects run in an incompletely converged regime at the budget used (Section 10). Detection rates there are those of that regime.
- Each faulty program contains one fault; interactions of faults are not studied.
- One optimizer (SPSA) in one configuration, and one ansatz per subject: the results are conditional on both.
- Statistical relations over independently sampled complete runs are not studied; metamorphic testing of complete runs is studied through exact relations between controlled runs and through relations at fixed parameters.
- The family-wise error control is approximate, because the bootstrap p-values are approximate.
