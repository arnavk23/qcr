# General local-rewriting optimiser: plan (agreed decisions)

## Decisions from the user (2026-10-02)
- **No Clifford assumption in the method.** Clifford tables are kept only as exact ground truth for evaluation.
- **Equivalence modes:** (a) exact *including* global phase (safe for controlled use); (b) state/measurement-aware
  (|0..0> input, computational-basis measurement at the end); (c) approximate, with a per-replacement error ε and a
  tracked total error bound. Up-to-phase is kept only for comparison with the paper.
- **Objective:** try calibrated fidelity (−log F per gate, per qubit/pair, from backend calibration) and a 2q-weighted
  count. Keep whichever actually improves hardware-relevant outcomes (estimated success probability and noisy
  simulation). If neither beats plain total count, fall back to total gate count.
- **Benchmarks:** real algorithms, the paper's random circuits, non-Clifford random circuits, standard suites
  (Nam/VOQC arithmetic, QASMBench) if downloadable.
- **Hardware:** native gate sets *with connectivity* (heavy-hex / line / all-to-all for ions).

## Unifying theory: equivalence = group action, database key = orbit canonical form
| mode | equivalence U ~ V iff | canonical key |
|---|---|---|
| paper | V = e^{iφ}U | phase-normalised matrix |
| exact | V = U | raw matrix |
| input-aware (window at circuit start) | V|0> = U|0> (up to phase if allowed) | first column |
| output-aware (window before final measurement) | V = D U, D diagonal | row-phase-normalised matrix |
| symmetry | conjugation by wire permutations that are automorphisms of the coupling graph | min over automorphism group |
| approximate | ‖U − V‖ ≤ ε | ε-net / exact resynthesis with fewer entanglers |

## Components
1. `qcr/hardware.py`: native gate sets (IBM Heron: rz(θ), sx, x, cz; ions: rx/ry/rz(θ), MS = rxx(θ) any angle),
   coupling maps, cost models (count, 2q-weighted, calibrated from FakeTorino).
2. `qcr/general.py`: big hashed databases (keys-only deepest level, automorphism-reduced, per topology {all-to-all
   triangle, line}), meet-in-the-middle, exact KAK/XX resynthesis (phase-exact), approximate synthesis, input- and
   output-aware windows, commutation-aware adaptive convex windows restricted to coupled pairs.
3. Baselines: Qiskit L3 (same coupling map), TKET FullPeepholeOptimise, BQSKit (small circuits), the paper's method
   (where its discrete alphabet applies).
4. Benchmarks + metrics: total, 2q count, depth, estimated success probability (calibrated), noisy-simulation
   fidelity/TVD for ≤ 10 qubits, verification (exact unitary ≤ 10 q, random states otherwise; state mode via
   output distribution).
5. Rewrite the extension paper around the general framework. Clifford results move to the "ground truth" section.

## Status
- [x] Reproduction, Clifford ground truth, CW-sem on paper benchmarks (running)
- [x] hardware.py  - [x] general.py v2  - [x] baselines (Qiskit L1/L3, TKET, BQSKit L2/L3)
- [x] benchmarks (run 2 `bench_v2.json`, paper benchmarks `general_paper_bench_*.json`)
- [x] objective selection (calibrated)  - [x] paper rewrite (2026-10-03, `extension_paper.tex`; v1 kept as
  superseded Clifford-only draft removed; numbers/tables/figs from `experiments/make_general_assets.py`)
- Note (2026-10-02): Heron noisy TVD now simulates only the active qubits with FakeTorino's calibrated errors
  remapped onto them (the full 133-qubit register exceeded Aer's width limit and crashed the first full run).
- Exactness fixes (2026-10-02), found on Nam pf1_10/pf2_10 (rotations ~1e-7 rad; outputs verified only to ~1e-6):
  `np.allclose` default rtol=1e-5 in `commutes_exact` let near-commuting gates be swapped (the actual cause);
  also made the phase test linear (operator distance, not fidelity), one tolerance `TOL = 1e-10`, phases snapped
  to the device-reachable set (pi/4 Heron, pi/2 ion) with exact gadget matching. Self-test threshold 1e-7 -> 1e-9.
- Run 1 (20:18; raw output removed, superseded by run 2) findings -> fixes, rerun as `bench_v2`:
  * FakeTorino has 11 dead couplers (cz error 1.0); the non-noise-aware layout put Qiskit L3 on them
    (success ~1e-22 on gf2^4_mult, vbe_adder_3, ising_n10, heisenberg_6/8, efficientsu2_6). `heron()` now drops them.
  * Strict global-phase repair cost 221 gates (40 Heron circuits) / 87 (29 ion); every ion regression vs L3 was
    the +1 MS gate of the gadget. Ion +-i phases are now absorbed into an existing MS gate (0-2 extra 1q gates);
    the optimiser never returns more than its input. Qiskit/TKET keep global phase as free metadata, so report
    both conventions (strict vs phase-as-metadata) in the write-up.
  * Verified: exact modes <= 1e-11; state-aware output TVD <= 6e-12; approx error 6.4e-4 within its bound.
  * Objective selection evidence (noisy TVD): calibrated ~= w2 > count on both devices (Heron mean TVD 0.105 /
    0.105 / 0.113; ion 0.0086 / 0.0087 / 0.0093) -> keep `calibrated` as default; confirm on v2.
- Paper benchmarks with the general engine (no Clifford knowledge; `general_paper_bench_*.json`, DB caps 9/10 ->
  2.9M / 1.8M entries). All 250 verified + legal. Mean totals (L3 / paper method / Clifford CW / optimum / general):
  T3 127.2 / 47.1 / - / 10.4 / 10.8 (optimum on 17/20); T4 104.0 / 36.8 / - / 12.2 / 12.5 (18/20);
  NJP_ion -- / 78.8* / 45.6 / - / 46.1; NJP_nisq -- / 76.0* / 49.3 / - / 51.4; T5 332.1 / 335.9 / 324.6 / - / 327.7.
  Paired general/paper ratio: 0.25, 0.42, 0.57, 0.70, 0.98. ~3-9 s per circuit. (*30-seed subset)
- Run 2 (`bench_v2.json`, 21:37; dead couplers removed, ion phase absorbed): all verified (exact <= 8.2e-11).
  vs Qiskit L3 (2q / all / Heron success): ours from L3 Heron x0.980 / x0.870 / x1.03, never worse (ion x1.00,
  never worse); ours from L1 cal Heron x1.004 / x0.838 / x1.21, ion x0.947 / x0.755; state-aware Heron x0.77 / x0.61,
  ion x0.62 / x0.50; TKET Heron x1.02 / x1.72. Noisy TVD Heron: L3 0.137, count 0.096, w2 0.089, cal 0.088
  (cal beats L3 on 39/49); ion: L3 0.0091, count 0.0092, w2 = cal 0.0084. -> calibrated is the default objective.
  Heron strict-phase gadgets ~200 1q gates (phase-as-metadata: all-gates x0.838 -> x0.825).
- Talk: `manuscripts/talk/talk.pdf` (beamer, Indico style), hardware slides use run 2.
- Circuits with classical feed-forward (QASMBench inverseqft_n4, ipea_n2, qec_sm_n5, shor_n5) are skipped.
- Caveat for the write-up: Qiskit L3 reports 0 two-qubit gates on pf1_10/pf2_10 because it drops the ~1e-7 rad
  rotations (approximate, not exact); compare those two circuits separately.
- Corrections found while writing the paper (2026-10-03):
  * "Never worse vs L3" holds for the calibrated objective, 2q count and ESP, not for total count: on ion the
    L3-stacked run raises the total on 28/58 circuits (rx/ry pulses 3824 -> 2422, virtual rz 2223 -> 3622).
  * The Heron ESP gain from L1 (x1.21 vs L3) is x1.11 from Qiskit L1's layout already beating L3's, times x1.09
    from our rewriting; the optimiser never changes the layout.
  * Heron L3-stacked savings are split between sx/x (7218 -> 6139) and rz (5297 -> 4436), not "mostly sx".
  * Nam pf2_10 on Heron spans > 16 physical qubits, so its 5 L1-based outputs were unverified in run 2;
    re-verified with `scripts/verify_large.py` (`results/general/verify_large_*.json`).
  * Suite is 2-12 qubits, <= 1008 gates. Noisy TVD uses exact density-matrix probabilities (no shot noise),
    gate errors only (no readout/idle/crosstalk); ion sim charges rz 3e-5 while the cost model treats it as free.

## Paused 2026-10-03 (night) -- journal version in progress
Done: Springer Nature conversion (`extension_paper.tex`, sn-jnl.cls, refs.bib); new figures
(`experiments/make_paper_figs.py`: fig_paper_flow, fig_hw_flow, fig_compute_graph, fig_growth, fig_example_paper,
fig_example_heron); new modules qcr/layout.py (open problem 4), qcr/cliffordt.py (open problem 2), qcr/noise.py;
tests for them (19 pass). Open problem 5 (real hardware) dropped at the user's request.
Fixed: Device.is_native rejected rotations by pi (angle compared without wrapping); no earlier result affected.

Interrupted runs (both resume from their .jsonl and skip finished jobs):
- open problem 2: 101/160 jobs in `results/ext_cliffordt.jsonl`
  -> `cd experiments && ../.venv/bin/python ext_cliffordt.py`   (rebuilds the radius-5 ball, ~8 min, then 59 jobs)
- open problem 4: 8/58 circuits in `results/general/bench_layout.jsonl`
  -> `cd experiments && ../.venv/bin/python gen_layout.py layout`   (~5 min per circuit on 4 workers)
Then: `python make_new_assets.py` (fills the ?? in new_numbers.tex),
`python make_paper_figs.py growth examples cliffordt layout`, rebuild the paper (pdflatex, bibtex, pdflatex x2),
update tests/docs/release notes/README, commit.
- BQSKit baseline (2026-10-06): bqskit 1.2.1 installs fine (`pip install bqskit`, abi3 wheel for bqskitrs, works on
  py3.14). `experiments/ext_bqskit.py` compiles the same qiskit_L1 input at levels 2 and 3 on the active-qubit
  subgraph (Heron, dead couplers removed) / all-to-all (ion); output mapped back to physical qubits, checked up to
  phase and BQSKit's final permutation (results/general/bqskit_v2.jsonl). BQSKit is approximate (~1e-8 per circuit).
  Smoke test: BQSKit L3 has fewer 2q gates than ours on some Heron circuits (qft_4 17 vs 23, grid_4q 39 vs 47) but
  more total gates.
- BQSKit full run (`bqskit_v2.jsonl`, 120/120 rows, ~3.5 h, no errors, all legal). Sums over 60 circuits
  (2q / all / geo-mean ESP): Heron ours-L1 3339/14500/0.740, ours-L3 2830/13418/0.652, BQSKit L2 2985/21879/0.736,
  BQSKit L3 2533/19224/0.765; ion ours-L1 1483/6216/0.9746, ours-L3 1376/7430/0.9761, BQSKit L2 1325/5485/0.9773,
  BQSKit L3 1302/5250/0.9777. BQSKit L3 beats us on 2q (Heron 41/60 vs ours-L1) and on ion everything; we keep
  Heron total gates (x0.70) and exactness. BQSKit errors up to 1.4e-4 (nam/pf2_10 ion: drops the ~1e-7 rotations
  like Qiskit L3; hhl_n7, cont_4q ~1e-4); pf2_10 Heron unverified (>16 active qubits). Paper claims need revising.

## Paused 2026-11-28 -- referee items 2-4 (GUOQ, run-time scaling, exact 4-qubit optima)
Done (uncommitted):
- Item 3, run-time scaling: `experiments/make_scaling_assets.py` -> `figs/fig_scaling.{pdf,png}` + `scaling_numbers.tex`
  (recorded runs only, pf circuits excluded). New "Scaling" paragraph + Fig. fig:scaling in Sec. large circuits.
  DB build ~linear in size (exp 1.02); optimiser time ~ L^1.47 (Heron), L^1.35 (ion) up to 23,272 gates;
  gates removed vs L1 input 34%->31% (Heron), 44%->41% (ion), 60-circuit -> large suite.
- Item 2, GUOQ: cited (refs.bib `guoq`, intro list, related-work paragraph). Paper builds (31 pp).
  GUOQ cloned to ~/tools/src/guoq (commit 8c4c3a5); local pom.xml patch: Lombok 1.18.30 -> 1.18.42 plus
  annotationProcessorPaths (needed on JDK 25). Jar built: ~/tools/src/guoq/target/GUOQ-1.0-jar-with-dependencies.jar.
  `experiments/gen_logical.py` has tools `guoq` (rules + BQSKit resynthesis, eps 1e-8, starts resynth.py server on
  :8080 itself) and `guoq_rules` (-resynth NONE, exact), `--guoq-sec`, -Xmx2g.
  Smoke test tof_3, 30 s (`results/general/logical_guoq_smoke.jsonl`): both 45 -> 40 gates, 18 -> 16 CX, verified
  (same as VOQC/QUESO; voqc_ours 35).
- Item 4, exact 4-qubit optima: `experiments/ext_four_exact.py` (meet in the middle, R1+R2+1 layers, hashed lookups
  confirmed on full codes, optimal word rebuilt and checked by tableau + unitary). Validated on all 40 three-qubit
  circuits against the Cayley tables (`results/ext_four_exact_validate.log`: all agree).
  `experiments/make_four_exact_assets.py` -> `four_exact_numbers.tex` (not yet \input in paper.tex).

TODO when resuming:
1. GUOQ full run (~1-2 h, 2 procs; NOT started):
   `cd experiments && python3 gen_logical.py --tools guoq guoq_rules --guoq-sec 300 --procs 2 --tag v1`
   then add GUOQ rows to the logical table (LogicalRows generator), mention it in Sec. logical, limitation (iii),
   contribution list. Optionally the ion hardware suite (GUOQ supports rx/ry/rz/rxx).
2. 4-qubit run: stopped after 2/100 ion circuits (resumable, `results/ext_four_exact.jsonl` skips finished ones):
   ion seed 0 >= 14 (certified), ion seed 1 = 13 (exact, unitary checked). ~950 s per ion circuit with 2 workers
   (~13 h for 100 ion, est. 5-6 h for 100 IBM-style; ~1.4 GB RAM per worker). Suggested: 20 circuits per alphabet
   (~4-5 h): change `run(kinds, n_circ=100)` to 20, then
   `cd experiments && python3 ext_four_exact.py run ion nisq --procs=2`
   then `python3 make_four_exact_assets.py`, \input{four_exact_numbers.tex}, and write the result into
   Sec. "Lower bounds for every method" + Table paperbench (optimum column for the 4q rows).
3. Commit (nothing committed yet; on main -> branch first).

## Done 2026-12-08 -- referee items 2-4
- GUOQ full run on the Nam logical suite (5 min/circuit, with and without resynthesis): 52/52 outputs verified
  (first pass lost 18 rows to a missing `mqt.qcec`; installed 3.12 in user site-packages and re-ran them).
  GUOQ -19.2% gates (VOQC -19.7%), VOQC+ours stays best (-25.3%, ahead of GUOQ on 21/26). Rows added to LogicalRows
  (make_robust_assets.py); abstract, contributions, Sec. logical, limitation (iii) updated.
- 4-qubit certificates: first 20 journal circuits per alphabet. Ion (6,6): 1 exact (13), 19 >= 14.
  IBM-style (7,7): 1 exact (14); the other 19 re-run at (7,8) via `ext_four_exact.py deepen nisq`
  (~500-800 s, 6.2 GB peak, one worker) -> all 19 >= 17. Ion one layer deeper would need ~15 GB+, not attempted.
  Results in `results/ext_four_exact{,_deep}.jsonl`; `four_exact_numbers.tex` now \input; paragraph in
  "Lower bounds for every method". Table paperbench optimum column still shows the counting bound over all 100 circuits.
