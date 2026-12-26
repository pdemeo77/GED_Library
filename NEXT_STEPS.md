# NEXT_STEPS — authoritative backlog

> Single source of truth for what to do next. Any session (human or AI agent,
> on any device) should start here. Update this file when work is completed or
> priorities change. Detailed context lives in the referenced files.

**Last updated:** 2026-12-26 (session 22)
**Repo state:** public, CI green (pytest 3.10/3.11/3.12 + ruff report-only);
local full suite 161/161 in ~70 s (2026-12-26); ruff: 49 errors (report-only)

---

## How to work on this project

- Read `AGENTS.md` (project context) and this file before touching code.
- **Stability over completeness** (user policy, re-stated 2026-12-26): the library
  supports papers in progress and will never chase every new solver. Add a solver
  only when its source is available under a compatible license; correctness, tests
  and independent verification take strict priority over coverage. Budget
  verification time (incl. external-LLM adversarial review) as first-class work.
- After each work session, append a log file to `SESSION_LOG/` (local) and
  update this file. Commit early, commit often; CI must stay green.
- Algorithm-fidelity findings and fix references: `docs/verification_report.md`.
- Solver ↔ paper ↔ repo mapping: `docs/solver.md`.
- Upstream code snapshots for verification: `../ged_upstream_refs/` (outside
  the repo, per-device). Paper PDFs: `docs/papers/` (local, gitignored).

---

## Priority queue

### 1. Fix wave A+B — correctness bugs + upstream alignment 🔥 ✅ DONE 2026-11-21

Source and evidence: `docs/verification_report.md` (confirmed by two
independent reviews). Each fix needs a regression test.

**A — certain bugs (commits 66e0f0d, 3afd83e, 83c6371):**
- [x] `kbest_matching.py` — root LB init `compute([], [])` (unconstrained,
      upstream `label_set`); the k-best search actually runs now
- [x] `gedgnn_full.py` — weights `round(Softmax(dim=1)(map)·1e9 + 1)`;
      answer `min(neural_ged, solver.min_ged)`; failures logged, not swallowed
- [x] `kbest_matching.py` — edge term counts edges OUTSIDE the mapped subgraph
- [x] `kbest_matching.py` — unlabeled branch uses `|n2−n1|`
- [x] `egsc.py` — fc0 block removed from the SE tensor-network head
- [x] `grasp.py` — degree without self-loops; degree out of final MLP;
      raw conv outputs into patterns/concat; dropout configurable

**B — design alignment (commit f41a406; checkpoints were throwaway):**
- [x] GedGNN + GedGNN-Full: plain 3-layer GIN encoder (`_PlainGINEncoder`);
      multi-scale encoder exclusive to GEDIOT
- [x] SimGNN: single-bottleneck head (Rozemberczki reference)
- [x] GPN: `target_mode="linear"`, filters (128,64,32), bottleneck (16,)
- [x] GEDIOT/GedGNN/GedGNN-Full: upstream defaults (128,64,32)/(16,8,4)
- [x] `layers.py`: NTN bias init `xavier_uniform_`
- [x] GEDGW: union label encoding across the pair when no dataset map

18 regression tests added (TestKBestMatchingFixes, TestEGSCFixes,
TestGraspFixes, TestUpstreamAlignmentFixes).

### 2. TaGED integration — richer ground truth ✅ DONE 2026-11-21 (c339072, 7615da1)

- [x] `scripts/download_taged.py` (AIDS/IMDB/Linux, gitignored, source cited)
- [x] Loader: `load_taged` / `taged_lookup` / `taged_mapping_matrix` (union
      of up-to-10 optimal matchings; semantics validated 200/200 on real AIDS)
- [x] `GEDTrainer`: upstream losses — GedGNN/GedGNN-Full `map+10·MSE`
      (AIDS/Linux, 1.0 IMDB), GEDIOT/Grasp `2·map+8·MSE`, TaGSim
      per-component exp targets; auto-enabled when TaGED exists,
      byte-identical behaviour otherwise
- [x] Tests: 2 loader + 5 trainer (incl. real-data end-to-end, skipped in CI)
- [x] GEDTrainer `max_pairs` param for fast smoke runs

*AIDS TaGED downloaded and validated (245,350 pairs, values identical).
IMDB/Linux: download on the office machine before the evaluation.*

### 3. Property-based tests with exact GED ✅ DONE 2026-11-22

- [x] `tests/test_properties.py`: identity → 0, symmetry, non-negativity for
      hungarian/hed/fori; **HED ≤ exact** (FORI as fast exact oracle, replacing
      the slow networkx `graph_edit_distance`); OT-solver sanity (non-negative,
      finite). Plus CI-skipped FORI-vs-TaGED real-data test in `test_core.py`
      (40 AIDS pairs, verified 80/80 yesterday).
- Findings recorded: HungarianSolver is NOT a guaranteed upper bound
      (degree-based edge-cost estimate in the matrix; hungarian < exact on
      1/30 random pairs) — pending design decision: make it a true BP
      implementation (recompute edit-path cost from the assignment) or
      document as heuristic estimate. FGWAlign-Light identity ≠ 0 on some
      graphs (Sinkhorn non-convergence) — inherent to the Light variant,
      not a bug. GEDGW is not a metric (no identity/symmetry) by design.

### 4. New solvers

- [x] **HED** (row 14) — DONE 2026-11-21 (`412352d`): faithful priba port,
      5 tests incl. first property test (HED ≤ networkx exact GED)
- [x] **FORISolver** (row 15) — DONE 2026-11-21: FORI formulation (Fig. 3,
      constraints 5a–5g) via `scipy.optimize.milp` (HiGHS) + self-loop
      extension; 8 tests, incl. equality with networkx exact GED on random
      labeled/unlabeled graphs. **VERIFIED vs exact ground truth: 80/80
      pairs match TaGED AIDS optimal GED** (0.1 s; the paper's own tables
      only report aggregate stats, not per-instance optima). Optional follow-
      up: CI-skipped real-data test for this check
- [x] **App-BMao** (row 19) — DONE 2026-11-22: independent paper-based
      implementation (GED-EXP is AGPL, this repo is MIT; reference C++
      LijunChang/Graph_Edit_Distance is MIT, cloned for verification).
      Algorithm 2 (PACMMOD 2025) + lbBMa (TKDE 2023 Eq. 5-7) + frequency-aware
      connected matching order. 7 tests: upper bound vs FORI (incl.
      cross-alphabet labels — caught the per-graph label-coding bug, same
      class as the GEDGW fix), monotonicity in t (Lemma 5.2), convergence for
      large t. **MAE 0.0000 on 200 real AIDS pairs (≤10 nodes) vs TaGED
      exact**, t=30 default (upstream hyperparameters.json)
- [x] **GraphEdXSolver** (row 18) — DONE 2026-11-23 (`cb93c33`): faithful MIT
      port of structlearning/GraphEdX (labeled + unlabeled variants, shallow
      config, GMN pieces vendored w/ Apache 2.0 attribution). GEDTrainer
      target_mode "raw". 7 tests incl. learnability + trainer integration.
- [x] **GELATO** (row 17) — DONE 2026-11-23: faithful MIT port of
      BorgwardtLab/Gelato (LinkGNN + greedy/k-ensemble autoregressive
      inference + sub-problem link training in GEDTrainer; torch_scatter
      replaced by native ops). **Fidelity verified: MAE 0.0000 vs upstream
      on their own AIDS test split (100/100 pairs).** 9 tests (CI-safe
      synthetic-TaGED trainer test); suite 143/143.
      DEFERRED: reusing upstream checkpoints on our AIDS CSV needs their
      label-id mapping (theirs 0..28 ≠ our alphabetical labels.json;
      structural-isomorphism alignment started, dominant labels clean
      2=C/3=N/0=O/1=S, rare labels still ambiguous). Our evaluation will
      train via GEDTrainer on our TaGED anyway — see session 21 log.
- [x] **DiffGED** (row 16) — DONE 2026-11-23: ~~paper-based independent
      implementation~~ **CORRETTA 2026-12-26 (blind-review DG-02)**: è una
      trascrizione semantica dell'upstream senza licenza, docstring ora
      veritiera (v. §5a e verification_report "Wave 1"). Binary D3PM diffusion over the n1xn2 matching
      matrix (GIN+AGNN denoiser, k=100 parallel reverse-diffusion samples,
      greedy extraction, min induced edit cost = certified upper bound).
      GEDTrainer branch: random t per pair, noised TaGED-matching bits, BCE
      with negative subsampling. 7 tests (incl. learnability + CI-safe
      synthetic-TaGED trainer); suite 150/150. Open: verify outputs vs the
      authors' local copy on the office machine (train 2-3 epochs).
- [ ] **DiffGED-verify** (follow-up): paper-based (same authors as FiffGED) — GitHub
      (piupiupiuu/DiffGED) has NO license; local copy only for output
      verification. Paper already in docs/papers/2503.18245v1-DiffGED.pdf.
      NEXT UP (user decision 2026-11-23; 2026-11-30 note: the FGW-GD EM4
      commit took priority first — see §4a — still queued). Same
      author: DiffMatch (VLDB), GEDRanker (NeurIPS'25) — future additions.
      **Port plan (recon done, session 21)**: core = `src/DiffGED/` only
      (1729 lines: trainer 816, gedgnn_kbest 363, models 100, layers 85,
      diffusion_schedulers 55, loss_fn 30, main/params/utils ~280).
      Built ON GedGNN + k-best matching — both already in ged_lib
      (`models.py` GedGNNSolver, `kbest_matching.py`, `gedgnn_full.py`):
      reuse GedGNN encoder + GEDTrainer (target exp + TaGED mapping
      losses) + nx_to_neural_data. NEW pieces: diffusion scheduler over
      the matching matrix (55 lines) + their loss (30 lines) + top-k
      eval protocol (k=100, parallel approach). DiffGED-single ==
      GedGNN + their k-best. Verify outputs vs local copy (train 2-3
      epochs on the office machine if reference numbers needed).
- [ ] **ERIC** (NeurIPS'22): paper-based (GED-EXP copy is AGPL)
- [ ] **GENN-A***: assess (unlicensed local copy, Cython build)
- [x] **BPSolver** (row 20) — DONE 2026-11-22: faithful Riesen-Bunke 2009 —
      same cost matrix as HungarianSolver but recomputes the TRUE induced
      edit-path cost → certified upper bound (closes the gap left by the
      hungarian estimate finding). Order-dependent among LAP ties (both
      orientations valid bounds; documented). 5 tests; MAE 1.88 vs hungarian
      6.00 on 200 real AIDS pairs. hungarian stays as-is pending decision.
- [x] **SDTEDSolver** (row 21) — DONE 2026-11-22: paper-based (user retrieved
      arXiv:2312.04123; Java reference has NO license → independent impl, like
      AGPL-safe policy). cNT (Alg. 2) + SDTED (Alg. 1, level weights w^i) +
      Riesen-Bunke assembly with true induced edit cost (subclasses BPSolver);
      canonical-encoding cache (Sec. 4.4). Params height=10/k=0/w=1 defaults.
      9 tests incl. config sweep bound checks; **MAE 1.38 vs BP 1.88** on 200
      real AIDS pairs. NOTE: on random synthetic graphs height=1 beats h=10
      (deep random labels add noise) — height matters per-dataset.
- [ ] ~~Wave 2 solver additions: ERIC, GENN-A*~~ **FROZEN (user,
      2026-12-26)**: no new solvers until the §6 evaluation + improvement
      cycle completes — then reassess ERIC / GENN-A* / DiffMatch /
      GEDRanker strictly under the How-to policy (source available +
      compatible license).
- [x] **ExactGED paper** (D'Ascenzo et al., `docs/papers/ExactGED_cameraready.pdf`):
      ILP benchmarking + PUBLISHED OPTIMAL SOLUTIONS DATASET by the FORI
      authors — use in the verification phase to cross-check FORI (and all
      solvers) against independent published optima.

### 4a. FGWAlign EM4 + graph-disjoint split ✅ DONE 2026-11-30 (`2884e0c`) — session log PENDING

Committed from another machine (author `pasquale_77`; CI green; suite 161);
no session log — facts below reconstructed from the commit, protocol context
still to recover:

- [x] `FGWAlignSolver`/`_fgwalign_core`: `early_exit` flag. True (default) =
      official upstream behavior (early stop at simple_LB or patience);
      False = fixed exploration budget of patience × topk projections
      ("EM4 exit-off coverage protocol"). `compute_with_candidates()`
      returns every feasible projection in projection order.
- [x] `ged_lib/dataset/split.py`: deterministic graph-disjoint 60/20/20
      split (seed 20261119, "EM5/EM8 of the frozen FGW-GD Stage 1
      pre-registration"); a pair is kept only when both endpoints fall in
      the same split. NOT the 80/20 pair split of scripts/comparison.py.
- [x] Tests: `tests/test_split.py` + early_exit tests in `test_core.py`
      (suite now 161).
- [ ] **OPEN — recover context**: the frozen "FGW-GD Stage 1
      pre-registration" document (EM numbering, full protocol) is NOT in
      this repo — likely on the office machine. Once found: write the
      missing 2026-11-30 session log and record the EM plan here.

### 5. Code quality phases (P2/P3/P4)

- [x] CI dependency incident (2026-12-26): unpinned CI broke when torch
      2.11 (released after Nov 30) removed `torch.jit.script`, which
      torch_geometric calls at import → collection error in CI (exposed by
      docs-only pushes; local torch 2.10 only deprecates it). Fixed with a
      `torch>=2.0,<2.11` bound in the `ot`/`neural` extras — known-good
      combo: torch 2.10 + PyG 2.7. Revisit when PyG is torch-2.11-safe.
- [ ] P2: shared `_GINBackbone` extraction review after fix wave; unified
      label-map utility; export `GEDTrainer`; `GEDSFSolver`/`FGWAlignSolver`
      in `__all__` only when the import succeeds; `requires_fit` contract
- [ ] P3: trainer shuffle + seed, LR scheduler, upstream training protocol
      (delta graphs, batch, weight decay) — decide per-solver
- [ ] P4.1: clean the 49 ruff errors (2026-12-26 count; 5 auto-fixable), then
      make lint a blocking CI gate
      (remove `--exit-zero` in `ci.yml`)
- [ ] P4.2: GEDTrainer smoke test, failing-solver evaluation test, IMDB/Linux
      end-to-end tests; investigate slow tests (`--durations`)
- [x] Verify `examples/quickstart.py` runs on a clean clone — DONE
      2026-12-26: fresh GitHub clone → dataset load (617 graphs),
      hungarian eval, GED-GW, GEDIOT 1-epoch training + checkpoint all
      run end-to-end

### 5a. Independent LLM verification wave 1 (blind, adversarial) — package READY 2026-12-26

Rationale: user policy "stability over completeness" (§How to work).
Self-contained blind prompts + protocol live in `verification/` (LOCAL-ONLY,
gitignored — they carry per-device paths). Reviewers get code + paper +
(when licensed) upstream snapshots only; reading our own conclusions
(NEXT_STEPS, SESSION_LOG, docs/verification_report.md, AGENTS.md) is
forbidden by the prompts. Reports land in
`verification/reports/<solver>__<model>__<date>.md`.

- [x] Wave 1 prompts written: FORI, AppBMao, BP, SDTED, DiffGED
      (paper-based, no MIT upstream to diff → highest-risk set).
- [x] Pre-freeze fix: `fori.py` now sets HiGHS `mip_rel_gap=0` (the default
      1e-4 would make "exact" only "within gap"); suite 161/161 green after.
- [x] Wave 1 launched 2026-12-26 (evening): one model per solver — five
      different models (Hy4.1 Flash, Deepseek V4.1, Claude Haiku 5.5,
      LongCat2.5, Qwen3.8-Flash) instead of ≥2 per solver. Raw reports in
      `verification/reports/` (local).
- [x] Reconciliation DONE 2026-12-26: every finding reproduced or refuted
      by a probe BEFORE fixing; 9 regression tests; suite 170/170; public
      summary + per-finding dispositions in the "Wave 1" section of
      `docs/verification_report.md`. Highlights: 2 bound violations fixed
      (DiffGED DG-01/DG-05), 1 crash (FORI F1), 1 wrong-values bug
      (SDTED F1, memo depth), 1 budget bug (AppBMao ABM-01), loss/decay
      fixes (DG-04/DG-07).
- [x] **DG-02 DECIDED (user, 2026-12-26)**: truthful provenance — the
      diffged.py docstring now credits the authors' repository as a
      renamed semantic transcription (no license) and lists the inherited
      paper deviations; the user contacts the authors for permission.
      Fallback if no answer: re-derive from the paper (aligning DG-03 to
      Eq. (2), DG-04 to plain BCE, DG-06 to Alg. 3) in a dedicated
      session. DG-03/04/06 stay documented as reference-code variants.
- [ ] Wave 2: collect missing paper PDFs (FGWAlign, GedGNN, SimGNN, TaGSim,
      GPN/Noah, EGSC, GREED, Grasp, GED-GW; Riesen-Bunke 2009 + HED are
      paywalled → documentation-only fallback) → write prompts for
      GraphEdX, Gelato, HED, hungarian + neural core vs snapshots.

### 6. Full evaluation (office machine, week-long, block-based)

- [x] `scripts/comparison.py` CLI-driven + resumable (DONE 2026-11-23):
      `--dataset` (multiple), `--epochs/--test-pairs/--sf-pairs/--seed/
      --device/--solvers/--force/--gelato-k`; one JSON per block in
      `results/blocks/<DS>__<solver>.json`; existing blocks skipped,
      FAILED blocks write nothing (retried on resume); summary table +
      `results/comparison.json` aggregate. All 22 solver variants
      included (FORI-exact as reference; GraphEdX S=max(20, dataset
      max nodes); Gelato with dataset label_map).
      Smoke: `python scripts/comparison.py --dataset AIDS --solvers HED,BP --test-pairs 5`
- [ ] Office machine first: `python scripts/download_taged.py` for IMDB +
      Linux (AIDS already local), then e.g.
      `python scripts/comparison.py --dataset AIDS IMDB Linux --epochs 20`
      (status 2026-12-26: TaGED AIDS present on this laptop; IMDB/Linux NOT
      downloaded; laptop is CPU-only — torch 2.10+cpu — neural blocks belong
      on the office GPU machine; `results/` still holds only the HED/BP smoke)
- [ ] 20 epochs / 2000 test pairs / 10k SF pairs per `PLAN_session16.md` (local)
- [ ] Update `docs/experiment_report.md` with converged results

### 7. Later / optional

- **Strategy (user, 2026-12-26): evaluation-driven improvement** — run and
  test what exists, improve it based on successes/failures, and only
  gradually expand the solver offering. New-solver additions and the
  literature scan are FROZEN until §6 + wave-2 verification + the
  improvement cycle complete.
- Naima tracker trial on this repo (after fix wave stabilizes)
- Literature scan for recent (2025–2026) GED algorithms to add — frozen,
  see strategy above
- `CITATION.cff` + README badges (CI status)

---

## Definition of Done (per item above)

Fixes A/B: regression test added, full `pytest` green, CI green, commit
message references the report section. New solvers: tests + entry in
`docs/solver.md` + experiment numbers added when the evaluation runs.
