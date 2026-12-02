# SimCheck cleanup checklist

This is the separate cleanup checklist for this research task. Keep it current
while the work progresses. Cleanup begins only after the user reviews the
completed research checklist and explicitly approves the cleanup scope. Do not
delete evidence or change approved final figures while the calculation and
manuscript work continues.

The [research checklist](CHECKLIST.md) tracks scientific work. The
[machine-readable register](Z:/p1/sims/Ti/Validation/audit/cleanup-review.json) and
[file inventory](Z:/p1/sims/Ti/Validation/audit/file-inventory.csv) identify paths,
sizes, source dependencies and proposed dispositions. They are not deletion
instructions. Refresh them before the final review.

- [ ] Review the SimCheck module inventory in `code/` before cleanup. The
  November 25 addition comprised `validation_convergence.py`,
  `validation_al.py`, `validation_materials.py`,
  `validation_production_replay.py` and `test_validation_materials.py`.
  Retain one production workflow and the code/tests required to reproduce the
  selected results. Retire superseded probes, duplicate entry points, obsolete
  notebook cells, and their run products after dependency and hash checks.
- [ ] Retire the individual C(T) mesh displacement review render
  `audit/production/convergence/mesh-FT-initiation-displacement.png` after
  cleanup approval. The updated C(T) mesh figure includes the accepted panel.
- [ ] Review the two matched 40-cell hexagonal C(T) rate/sampling diagnostics
  under `audit/production/convergence/hex-psc40-rate` after extraction. Keep the
  comparison and the source/result receipts required for reproduction.
  Review its temporary scripts in `C:/temp/p1-hex-psc40-rate`.
- [ ] Review the rear-edge rotation and half-rate fine hexagonal C(T)
  diagnostics in `audit/production/convergence/fcc-rear-rotation` and
  `hex-mesh-c5f15-rate`, the `fcc-c5-rear-band-rotation` campaign and the
  `fcc-c5-full-rear-rotation` suite and the `hex-psc36-rate` diagnostic.
  Include `hex-mesh-c1f1-compliance`, `hex-mesh-c5f20-rate` and
  `hex-mesh-c5f20-compliance`. The completed C1/F1 dense-rate folder holds
  two ODBs, the full comparison and a superseded source-rate subset.
  Review its temporary scripts and extracted histories in
  `C:/temp/p1-ct-convergence` and the load–unload control in its
  `hex-c1f1-unload` subfolder. The latter's result receipt is in the
  dense-rate folder.
  Review their extraction and launch work, the two temporary UAT ductility
  treatments and the aluminium legend render staging in
  `C:/temp/p1-ct-convergence` and `audit/production/convergence/figure-review`.
- [ ] Review the staging scripts and component receipts in
  `C:/temp/p1-disorder-conversion`. The consolidated
  [disorder sensitivity receipt](Z:/p1/sims/Ti/Validation/audit/production/disorder-conversion-sensitivity.json) and
  [appendix evidence](Z:/p1/sims/Ti/Validation/audit/production/disorder-conversion-appendix/README.md) retain the results of the paired and expanded checks.
  The original shared-mechanics pilot remains the fingerprinted baseline for
  both checks. The population-properties pilot contains the approved calculations.
  The periodic UAT gauge replays, exact tangents and paired archive checks
  are registered under `controls/periodic-uat-body-histories` and
  `controls/periodic-uat-body-tangents`. Review the stopped post-fracture
  kagome tail, unused full-duration hexagonal and FCC input copies, and
  extraction scripts in the same temporary staging directory.
  Review the kagome width trials and matched hexagonal and FCC helpers
  in staging. The accepted kagome stress area and both matched fixture
  studies are linked from the gauge evidence. Keep the original pilot
  receipt while other checks depend on its fingerprint.
  [Periodic UAT gauge evidence](Z:/p1/sims/Ti/Validation/audit/controls/periodic-uat-body-histories/README.md)
- [ ] Review the cohort census, joint-check scripts, UAT field and gauge
  qualification, C(T) native preflight and read-cache directory under
  `C:/temp/p1-disorder-conversion`. Preserve the verified cohort manifest
  and source provenance used by the population replay before cleanup.
  The same staging root contains the full-batch extraction and calculation
  receipts, verification scripts and corruption-test scratch. Keep the
  verified batch until the production replacement has passed review.
  The full population uses the same staging root for its launch and monitoring
  scripts, one-file ODB caches and the native figure-reader test.
  The full audit's `superseded-export-checkpoint` is an earlier generated
  reduction stopped to correct the UAT and C(T) stiffness column labels.
  `before-same-slot-checkpoint` predates the documented native timestamp
  reconciliation. The reader supervisor and restart logs document recovery
  from memory pressure. The final export qualification script and
  `population-replay-before-property-qualification` backup are in the same
  staging root. Keep the final property table, recipe, native selection,
  qualification receipt, and only the supporting receipts and scripts
  needed to regenerate the accepted export. Reconcile these before retiring
  the preliminary export, read caches, and earlier checkpoint copies.
  [Prepopulation checks](Z:/p1/sims/Ti/Validation/audit/production/prepopulation-check.md)
- [ ] Reconcile the separate FCC extension run before retiring staging files.
  Keep its exact cohort, pinned recipe, source checks and accepted combined
  property release. Review the scripts, pilot, caches and logs in
  `C:/temp/p1-fcc-extension` and the audit checkpoint folders after
  verification. Keep the original Paper 1 FCC receipts in their own audit.
  The final release and its source/product hashes are verified. The
  `C:/temp/p1-disorder-conversion/closeout-figure-check-20261130` renders
  are checks of the native figure reader. Review them for retirement
  after the combined Results figures are approved. Keep the manuscript
  candidate results linked to the staged `check_manuscript_results.py`
  and review the separate FCC section-check scratch after sign-off.
  [FCC extension](Z:/p1/sims/Ti/Validation/audit/production/fcc-population-replay/README.md)
- [ ] Preserve the Paper 1 deletion replay in `C:/temp/p1-deletion-replay`
  and the extended FCC job in `C:/temp/fcc-extension-deletion-replay`. The
  property tables, recipes, case receipts, accepted selection and figure
  receipts remain needed through release verification. Reconcile those paths
  to the approved release before reviewing any scratch for removal.
- [ ] Review the task-owned C:/temp/p1-production-review directory after
  the author review. Retain the approved curve and contour sources, selected
  frame receipts and the numerical reproduction scripts needed for the final
  handoff. Review duplicate image formats, intermediate displays, extraction
  scratch and page renders for retirement after integration.
  [Production review](<Z:/p1/sims/Ti/Validation/audit/production/Paper 1 production review.pdf>)
- [ ] Reconcile Excel values, formulas, audit additions and chart links with the
  accepted results. Retain the original literature digitisation. Remove redundant
  audit sheets and backups only after verified recovery and manuscript integration.
- [ ] Retain the user-approved validation figures and their frozen input recipe
  in `Z:/p1/sims/Ti/Validation/audit/paper/approved-figure-recipe.json`. Final figures
  may change only after explicit user approval; diagnostic recalculation is separate.
- [x] Retire4 superseded Figure10 renders after verified author selection16November;
  the 16 November release recorded the exact paths and hashes. Keep original scientific
  sources, calculation provenance and all other current figures. The obsolete
  density-chart renderer is removed so default refreshes cannot recreate it.
- [ ] Review `audit/figure10-fixed-cutoffs-20261123` after the manuscript handoff.
  The canonical PNG, PDF and SVG replaced the previous renders in place and
  the temporary render copies were removed. The folder holds the staged review,
  rollback metadata and data, and the Matplotlib cache. Keep only evidence still
  needed to reproduce or check the `audit/paper` release.
- [ ] Review `Z:/codex-p1-figure10-20261116` alongside the release references.
  The machine-readable register identifies it as the earlier staging root.
  Check the retained release and rollback records for dependencies on its
  scripts and receipts before proposing any disposition.
- [ ] Review `audit/controls/population-materials` and its two serial
  exact-source RVE controls. Keep the binding to the reused triangular control
  and the distinct source-mapped and physical FCC evidence. Review the
  `audit/production` shared mechanics, hexagonal UAT requalification, and
  convergence receipts and figures once the final sources are accepted.
  Review the [hexagonal CT336 source-exact 1 N diagnostic](Z:/p1/sims/Ti/Validation/audit/production/hex-ct336)
  and temporary extractor `C:/temp/p1-ct336-diagnostic/extract.py`.
  Include three hexagonal PSC exact-compliance controls and
  `C:/temp/p1-psc-hex-compliance/extract.py`. Review the inspection-only
  `C:/Users/exy053/AppData/Local/Temp/codex-p1-nextsteps-20261125` folder.
- [ ] Review all audit outputs, including filtering galleries, stiffness history,
  axis examples, modal controls, FCC feasibility controls and published benchmarks.
  Keep the minimum reproducible evidence; remove superseded renders and bulk.
- [ ] Review the current snub-square source downloads,3 tensor/3 CT runs and
  validation overlays under `audit/omidi`; retain author-source identities and
  accepted evidence, remove unsubmitted separate plans if superseded by the
  combined serial manifest. Never remove active queue files.
- [ ] Review `accepted-filter-study`, its64-curve galleries, frozen9-holdout
  controls and dense FCC replay; retain one accepted filter/stiffness API and
  minimal qualification evidence. Review older sampling-unresolved galleries
  and report-history copies for removal only after links are reconciled.
  Include flagged-hex-curves, its nine inspection CSVs, the filter-envelope
  diagnostic, and output-filter-replays deliveries/manifest. Preserve source
  identity and qualification evidence; never remove a running queue.
  Include the separately identified double-precision control and original
  single-precision warning/termination/dead-worker receipts. Reconcile future
  collector dependencies before retiring either attempt; no silent overwrite.
  Include `fixed-cutoff-pilot`, whose case-level results depend on its `events`
  index and source-bound Abaqus extraction receipts.
- [ ] Review FCC initial-event and continuation deliveries, dense-event exports,
  same-interval verification and old subtraction-sensitivity outputs. Preserve
  partial support/failure provenance and the chosen final method, not every plot.
  Include calibration-review native energy histories, train/holdout metadata and
  provisional coefficient plots. A conditional fitted coefficient is not accepted
  production output; retain only the final chosen calibration evidence.
  Include original-flow-strip and Z:/codex-p1-fcc-strip-20261118. Keep the
  deterministic mesh generator, source manifests and verified observations until
  the domain and C(T) transfer checks are resolved.
- [ ] Review the isotropic and FCC stationary-notch extension deliveries in
  `audit/fcc-calibration/eta-verification`. Retain the exact 1 N controls, case
  index, solver and extraction receipts, and the ordered FCC cutoff and existing
  history comparisons. Keep the hexagonal energy receipt, the serial handoff
  and the H190 failed-prefix receipt with their sources. Include the ordered
  80 mm FCC rerun, the supervision report and its earlier figure, and
  the larger PSC preparation, failed first launch, verified onset records,
  and settled [serial queue](Z:/p1/sims/Ti/Validation/audit/psc-eta-q/state.json).
  The failed triangular reference delivery supports its qualified onset prefix.
  Include the 40-cell FCC stationary control [study directory](Z:/p1/sims/Ti/Validation/audit/fcc-calibration/eta-verification/fcc-size/load-separation-n40)
  and [owned queue](Z:/p1/sims/Ti/Validation/audit/fcc40-eta-q), the 30-cell
  [study directory](Z:/p1/sims/Ti/Validation/audit/fcc-calibration/eta-verification/fcc-size/load-separation-n30)
  and [owned queue](Z:/p1/sims/Ti/Validation/audit/fcc30-eta-q). Both original
  linear controls and dense references remain linked in place. Retain the
  180 mm late cutback and timestamp-provenance receipts with the qualified fit.
  Include the 26- and 36-cell stationary case directories, the single
  [archive queue](Z:/p1/sims/Ti/Validation/audit/fcc-eta-archive-q), and the
  PSC-matched [50-cell source-build directory](Z:/p1/sims/Ti/Validation/audit/fcc-calibration/eta-verification/fcc-size/load-separation-n50/source-build).
  Include the 158 mm [refinement study](Z:/p1/sims/Ti/Validation/audit/fcc-calibration/eta-verification/fcc-size/load-separation-n36/middle-notch-refined)
  and its [serial queue](Z:/p1/sims/Ti/Validation/audit/fcc36-refined-q).
  Include the 50-cell postprocessing receipts and the qualified geometry-only
  [46-cell source](Z:/p1/sims/Ti/Validation/audit/fcc-calibration/eta-verification/fcc-size/load-separation-n46/source-build)
  and [56-cell source](Z:/p1/sims/Ti/Validation/audit/fcc-calibration/eta-verification/fcc-size/load-separation-n56/source-build).
  Refresh the machine-readable register before any final disposition.
- [ ] Retain the accepted hex stiffness catalogue and nine source-exact controls;
  reconcile it with saved Props in the population pass. Retire superseded filter
  galleries/conditional CLI routes after the selected capped rule is integrated.
- [ ] Review abandoned Omidi polymer/pin-controlled CT attempts, ring-rotation
  diagnostic, original angular-branch inputs (unsubmitted), released-notch-phase
  controls and unsubmitted refinement/domain plans. Keep only essential rejection
  evidence plus the eventual accepted benchmark and its numerical checks.
  Neither released-source nor Figure2c phase is currently qualified. Reconcile
  the shared Abaqus inspection index with retained INP/ODB paths before deletion.
- [ ] Retain original research INP/ODB/transfer data and useful new simulations.
  Review auxiliary ODBs, logs, prepared-but-unused decks and retry lineages separately.
- [ ] Review `Z:/p1/sims/Ti/Validation/audit/fcc-calibration/tensor`, which was
  prepared but never submitted and is not used. Preserve the actual source-CT
  periodic tensor instead. No removal is attempted during the current work.
- [ ] Verify every serial queue is settled and every retained solver delivery is
  checked before removing its owned scratch. Historical queued/failed receipts
  must be reconciled with their continuation records, not silently rewritten.
- [ ] Review the fingerprinted before-state under `audit/final/before-periodic-filter`
  after final integration. It is currently also the approved figure data source;
  do not delete it while the frozen figure recipe depends on it.
- [ ] Review named temporary work under
  `C:/Users/exy053/AppData/Local/Temp/codex-p1-*`, including scripts, extraction
  intermediates, PDF renders and temporary validation worktrees. Verify dependencies
  and remove registered Git worktrees through Git before deleting their directories.
- [ ] Check `C:/temp` and all task-owned scratch locations. Do not sweep unrelated
  temporary files, other projects or original source data.
- [ ] Resolve ownership of the three adjacent recovery files reported at the
  drive root: `Z:/codex-handbook-recovery.tmp`,
  `Z:/codex-memory-summary-recovery.tmp` and
  `Z:/codex-raw-memories-recovery.tmp`. They appear to contain older Codex
  memory material. Their creator, relationship to SimCheck, and recovery
  value are unverified. Keep them pending a separate owner decision.
- [ ] Resolve pending reference intake and report links before deleting supporting
  extracts or captures. Do not modify the personal memory store as part of cleanup.
- [ ] Perform the final cross-drive inventory and verify that only accepted code,
  research data, figures and necessary provenance remain. Report retained paths,
  removed paths and any residual dependencies to the user.

No automatic deletion is enabled.
