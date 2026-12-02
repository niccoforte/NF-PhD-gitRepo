# p1 Project Status

Read this file for continuation, planning, or handoff work. Durable workflow and safety rules remain in `AGENTS.md`; Git history records completed changes.

## Current Objective

- [Unique SimCheck task checklist](samples/p1-validation/CHECKLIST.md) and its
  adjacent single report own the research work; cleanup is separate. Appendix C
  classifications are closed: quasi-isotropic tri/kagome/hex, orthotropic FCC
  with near-equal axial moduli. No per-ID homogenisation or blanket rerun queue.
  The two-point guard repair recovers517 later processing blanks from existing
  hex curves; it does not imply failed original simulations. Saved Props/MLdata
  remain unchanged. The accepted scalar-stiffness catalogue has1973 hex specimens:
  1964 qualified curve-work estimates and all9 preflagged source-exact elastic
  controls. The9 holdouts completed:6 within5%,3 differ6.4-7.5%. Flag membership
  was frozen before FE; the uniform fallback policy was chosen after review.
  No additional stiffness runs were used in the population replay. The
  author approved the
  [fixed topology-by-test Butterworth schedule](FILTERING.md). Its machine-readable
  values live in [the cutoff registry](code/response_filter_cutoffs.json).
  Qualification covers the screened 10 mm / 20% populations and records the
  sensitivity limits and the independent half-rate comparisons, including the
  larger hexagonal C(T) difference. SimCheck completed Figure 10 and the
  frozen 64-history fixed-cutoff pilot. The pilot verified 31 C(T) event brackets,
  retained one early-damage exclusion, one negative-work diagnostic and two
  censored UAT work endpoints. The shared native-mechanics replay calculates
  30 of 32 C(T) toughness values. Triangular full 661 has early recorded damage
  and hexagonal mechanism 336 has negative signed work. The ordered catalogue
  gives M=9.250/9.079/1.404/8.340 GPa for tri/kagome/hex/FCC. With ASTM eta 2.261
  and the ROM FCC material state, equivalent K differs by +6.06/+4.40/+3.32%
  from matched ordered beam fields. The updated 64-history pilot retains
  ordered conversion for triangular, hexagonal and FCC. Kagome uses approved
  specimen-specific UAT-ratio scaling anchored to its ordered modulus.
  The expanded 60-geometry FCC screen bounds bending-aware KJ sensitivity
  at 1.45% over the observed response fractions. Each C(T) record saves its
  own initial stiffness. The author confirmed use of the ordered A1 notch
  for disordered calculations. The revised appendix shows topology-specific
  KJIC sensitivity and FCC points at a common observed-range plastic fraction.
  Both withheld C(T) cases remain excluded after native ODB reinspection.
  Verified periodic main-body UAT tangents are 9.605/8.306/1.651/8.430 GPa
  for triangular/kagome/hexagonal/FCC. The native main-body moduli are
  9.427/8.980/1.707/8.410 GPa. Kagome uses the narrowest gross main-body
  section for stress. The periodic minimum centreline span is 360 mm and
  the main-body dimension L is 390 mm. Hexagonal uses the full L for stress.
  Matched B21 checks give 1.281 GPa for the periodic cell and 1.280 GPa
  for the ungripped specimen body, versus 1.651 GPa with the archived
  fixture. For FCC, matching the UAT section and mapped beam material
  gives 7.756 GPa by Mohr and 7.781 GPa by B21 homogenisation. The finite
  ungripped and gripped controls give 8.099 and 8.430 GPa. The adopted
  7.400 GPa is the periodic fracture reference E_y under the separate
  prismatic reduction. The 28 disordered UAT archives have 5 ms body fields
  and 0.5 ms grip histories. The staged check estimates body stiffness from
  the native grip slope and its source-specific linear frame correction.
  It retains 28 ductility and 26 work endpoints with body-strain interpolation.
  Matching the kagome gauges shifts pilot toughness by less than 0.5%.
  All 8,004 ordered and disordered pairs pass physical-joint matching.
  Of 26 legacy C(T) exclusions, 19 yield KJ on native replay, six have
  negative signed plastic work and one has earlier damage.
  The complete staged test passes 83 matched pairs (166 histories), all
  nine exact hexagonal UAT fallbacks and byte-identical interruption
  recovery. It gives 83 UAT stiffnesses, 82 ductility values, 66 UAT
  work values and 74 C(T) toughness values. The full replay finished on
  29 November 2026 with 16,008 test records across 8,004 matched pairs and
  zero unrecovered archive or processing errors. All UAT stiffness and
  strength values are available. The replay qualifies 7,974 ductility,
  7,096 UAT work values at 1%, 7,871 elastic C(T) toughness and 7,296 total C(T)
  toughness values. Total toughness is withheld for 538 cases with signed
  negative work, 37 with an intact endpoint that precedes the compliance
  fit, and 133 with earlier recorded damage. Negative-work and compliance
  exclusions are all hexagonal. The author selected the 2.5% work definition
  for Paper 1, with 7,481 qualifying values. The frozen export retains both. The native figure reader uses MPa√m
  directly and computes eligible counts per metric.
  [Population report](Z:/p1/sims/Ti/Validation/audit/production/population-replay/report.md)
  [Population replay](Z:/p1/sims/Ti/Validation/audit/production/population-replay/README.md)
  [Prepopulation checks](Z:/p1/sims/Ti/Validation/audit/production/prepopulation-check.md)
  [Periodic UAT gauge check](Z:/p1/sims/Ti/Validation/audit/controls/periodic-uat-body-histories/README.md)
  Full population integration remains open. The approved Mohr–B21 comparison
  is assigned to Appendix C after the stiffness-matrix methods for the
  Corrections handoff.
  [Updated pilot](Z:/p1/sims/Ti/Validation/audit/production/population-properties-pilot-kagome-area.json) · [Appendix draft](Z:/p1/sims/Ti/Validation/audit/production/disorder-conversion-appendix/README.md)
  [Disorder conversion sensitivity](Z:/p1/sims/Ti/Validation/audit/production/disorder-conversion-sensitivity.json)
  All 168 mesh and 56 PSC histories were
  replayed. The current convergence figures retain three qualified
  archive fallbacks. The C(T) mesh figure shows 83 of 84 J and KJ results,
  and the C(T) PSC figure shows all 24 results through 36 cells. The plotted
  points share one marker convention, with event criteria in the receipts. The recovered Hex 36 point uses the dense half-rate receipt at
  9.087 MPa√m. Only hexagonal mesh C1/F1 lacks a plotted value.
  UAT PSC uses raw histories for its three properties, and both PSC figures
  use the 10–36 cell range.
  The older UAT PSC ductility trend used size-dependent transfer gauge
  heights. The replay uses the main-body height from the archived deck.
  Raw and double-smoothed ductility comparisons with that same gauge retain
  size effects. The convergence plots omit grids and display stiffness in
  GPa and C(T) initiation load in kN. The C(T) mesh includes initiation
  load-line displacement. Both 40-cell
  hexagonal rate replays retained negative filtered work at initiation.
  The half-rate C5/F15 mesh run recovered positive Butterworth plastic
  work and gives KJ = 9.498 MPa√m. Its raw work stays negative.
  Both FCC rear-joint UR3 controls completed. The restraint moves C5/F5
  first damage to the back edge and raises C2/F5 notch-initiation KJ by 3.11%.
  Retain the production pin-only boundary conditions. The eight archived
  remote first-damage loads and equivalent indices are reported separately.
  Four C5 band controls completed and still damaged away from the notch.
  The user stopped the active band F15 job and superseded the remaining
  band runs. All seven full-edge C5 cases completed and were processed.
  F1/F15/F20/F25 give valid notch initiation, with F25 at 32.862 MPa√m.
  The archived C2 decks and results remain the production basis.
  Hexagonal mesh C1/F1 is closed as unavailable for J and KJ under the
  common calculation. Both dense rate replays bracket notch initiation
  but retain negative work with exact compliance. A separate load–unload
  check shows that the initial-stiffness subtraction overstates recovery.
  The convergence plot retains 83/84 points for J and KJ and all load
  and opening values.
  The dense half-rate C5/F20 mesh run and exact 1 N check completed.
  Its accepted raw endpoint gives KJ = 9.261 MPa√m. The observed dense
  and resampled histories both give positive raw work with exact stiffness.
  UAT failure properties and hexagonal C(T) retain material mesh
  or size sensitivity. The actual FCC C(T) PSC mesh is C2/F5 rather than
  the historic circled C5/F5. Population replacement awaits production
  integration and disorder-modulus qualification. The author must approve
  handoff before Corrections updates the manuscript.
  The CT336 exact 1 N check still gives negative signed work (-27,308 Nmm).
  The 300 Hz hexagonal UAT check kept nine elastic fallbacks and flagged 22
  additional window-sensitive curves. The broader inventory confirms 16,000
  paired archive IDs before separate frequency runs, including 9,000 full and
  1,000 mechanism-based FCC specimens. Paper 1 selects FCC simulation IDs
  through 1000 in each disorder family. FCC IDs above 1000 are outside
  Paper 1. The separate FCC replay finished and verified 10,001 pairs and
  20,002 records on 30 November. It preserves the 4,002 existing FCC records
  and adds 16,000 records. Of 23 total C(T) exclusions, 22 are new. All have
  earlier recorded damage. The full-disorder median KJ falls from 31.394
  to 30.770 MPa√m beyond ID 1000. The section and matched-endpoint audit is
  recorded in the handoff review. The combined FCC properties are staged
  separately from the live Paper 2 inputs.
  [FCC extension report](Z:/p1/sims/Ti/Validation/audit/production/fcc-population-replay/report.md)
  The Paper 1 review candidate replays all 8,004 C(T) histories at the
  sample immediately before first observed crack-tip element deletion
  and qualifies 7,812 total toughness values. UAT properties retain the
  same histories and 2.5% work endpoint. The Pareto screen retains 90% of
  each disorder cohort's peak measured UAT strength and stiffness and 90%
  of periodic fracto-cohesive length. The objectives have equal weight.
  All eight cohorts qualify. The author approved retention of the 95 cases
  with unresolved 5 ms precedence, with their existing flags, and the
  existing Hsieh and convergence figures. The handoff record documents
  the paired ASTM–Ortega check and the Table 1 prefactor comparison, with
  the equation in the main Methods. Table 1 includes the approved matched
  20%, 25% and 30% FCC fit (d = 0.995, D_H = 0.411). The completed
  closeout audit reconciles the older strain-branch entries, the final
  modulus sensitivity and the figure/source pointers. The author approved
  the release and Corrections received it for the v4 Word integration.
  The shared release contains the checked property and figure sources.
  The extended FCC deletion replay finished separately with 10,001 qualified
  C(T) results. Paper 2 scalar consumer reconciliation remains open.
  [Release manifest](Z:/p1/sims/Ti/Validation/audit/production/paper1-deletion-release/release-manifest.json)
  [Production review](<Z:/p1/sims/Ti/Validation/audit/production/Paper 1 production review.pdf>)
  [Author handoff record](Z:/p1/sims/Ti/Validation/audit/production/handoff-review.md)
  The FCC notch cut retains the same
  physical joints and struts under the verified perturbation bound. Both
  the legacy method and the production pilot use nominal a₀ = 80 mm. The Al
  UAT overlay uses the author-agreed nominal gauge (176 mm, 414 mm²).
  Its legend sits inside the axes. The filtered 18-1.1 trace peaks
  at 16.344 MPa and ends at the first minimum after force collapse.
  The approved Figure 10 contains 14 fixed-cutoff filtered native values plus
  the disclosed hexagonal 10 mm/20% raw fallback, 3 mm/20% recovery index, and
  two 13% predictions. Its transfer table records five response tolerance
  exceedances relative to the archive baseline, with signed plastic work and
  native initiation brackets. The reference, labels, axes, titles and legend
  retain the approved conventions. The Figure 8 hashes are unchanged.
  `figure10-finalization.json` and `approved-figure-recipe.json` bind this selection.
  The ordered FCC initiation fit is complete at the original 80 mm notch
  of the 20×19 specimen. The observed initiation bracket and full matched
  opening range give a load fit of eta 1.871 and a work fit of 1.786. Ortega
  plus the load fit gives 128.88 N/mm and 33.95 MPa√m, +0.46% and +0.23%
  against the screened beam fields of the same model. Eta 1.871 remains a
  calibration comparison. The author selected ASTM eta 2.261 for the FCC
  calculations. Replay with the final production inputs remains open. Raw
  histories and alternate elastic subtraction give different residual trends.
  The 40-cell direct fit gives 2.176 by load and 2.085 by work with full
  initiation coverage, using the qualified 180 mm prefix before late cutbacks.
  The matched 0.50–0.5625 load secant rises from 2.002 to 2.178 at the same
  normalized plastic opening. The 30-cell 120/130/140 mm set gives
  2.363/2.298 with full initiation coverage. The completed 26-cell fit gives
  2.177/2.144. The 36-cell estimate is 2.650/2.385 with full coverage, flagged
  because the 158 mm companion has 0.119% stabilisation energy at the fitted
  opening. Its outer-notch load secant is 2.185. The isolated 158 mm companion
  repeat reached full coverage and returned 2.703/2.452. Its 0.166%
  stabilisation energy at the fitted opening exceeds the 0.100% check, so
  the three-notch 36-cell point stays flagged.
  [Retry evidence](Z:/p1/sims/Ti/Validation/audit/fcc-calibration/eta-verification/fcc-size/load-separation-n36/middle-notch-refined/fit-comparison.json)
  The matched 50-cell fit is
  2.209/2.075 with full coverage. Both companions stopped after initiation,
  leaving qualified converged histories. At common normalized plastic opening
  0.003574, the 40/50-cell local load fits are 2.140/2.209 while the outer-pair
  secants are 2.138/2.093 over different notch intervals. The 40–50 change is
  smaller than the notch and compliance sensitivity. The 46/56-cell decks
  are prepared, with solver submission on hold. The asymptotic value remains
  unresolved. The four-size display fixes its inverse-square limit to ASTM.
  [40-cell evidence](Z:/p1/sims/Ti/Validation/audit/fcc-calibration/eta-verification/fcc-size/load-separation-n40/eta-results.json)
  · [30-cell evidence](Z:/p1/sims/Ti/Validation/audit/fcc-calibration/eta-verification/fcc-size/load-separation-n30/eta-results.json)
  · [26-cell evidence](Z:/p1/sims/Ti/Validation/audit/fcc-calibration/eta-verification/fcc-size/load-separation-n26/eta-results.json)
  · [36-cell evidence](Z:/p1/sims/Ti/Validation/audit/fcc-calibration/eta-verification/fcc-size/load-separation-n36/eta-results.json)
  · [50-cell evidence](Z:/p1/sims/Ti/Validation/audit/fcc-calibration/eta-verification/fcc-size/load-separation-n50/eta-results.json)
  The potential-energy and long-strip checks remain diagnostic because of
  their separate material and local-field limits.
  Omidi reproduction is deferred. Its published elastic calibration stays
  supporting evidence, with the source notch-phase discrepancy recorded.
  The larger stationary series has settled. Kagome 30/36 load fits are
  2.190/2.180 and triangular 40 gives 2.287. The triangular original notch
  recorded initiation before a later solver failure. All three fits use
  full observed overlap. Hexagonal has no qualifying common monotonic plastic
  branch, and its work partition remains open.
  [Current numerical evidence](Z:/p1/sims/Ti/Validation/audit/fcc-calibration/eta-verification/supervisor-20261123/report.md)
  The shared GUI inspection index maps actual retained INPs/ODBs, with source
  reference values/navigation in the single report. Nine flagged raw/filtered
  hex curves show that all flags arose only from >5% window spread.
  OriginalIDs1-1000 remain the population scope; no ML migration/training or
  manuscript edits have occurred. Remaining sequence is shared-method integration,
  mesh-before-UAT/FTPSC, Al triangular benchmark check, full population replacement,
  Results/manuscript integration, then user-reviewed cleanup. Author-closed side
  investigations are not reopened.


- The manuscript revision has a common compliance/notation description and an
  implemented FCC prismatic plane-strain elastic route. At nominal20% physical
  material inputs, canonical FCC gives E3=24.6GPa, chi=.57457199 and
  M_I=8.34026648GPa. Twenty-one focused constitutive/axis tests pass. This does
  not regenerate historical population values or validate the FCC plastic-area
  factor. Exact figure populations/frame provenance, density retention and the
  final numerical method still require reconciliation. Principal-strain and
  common-axis plot sources are prepared separately from historical assets.
- The full p1 archive was downloaded to `Z:/p1/HPCarchive`. Read-only comparison
  confirmed all 212,198 files / 995,745,698,879 bytes and directory/type/size
  agreement with `/data/SEMS-TaoLab/Niccolo-Forte/p1` on 23 October 2026.
  The requested quick content check matched SHA-256 for 160 complete files and
  1 MiB head/middle/tail chunks from 36 larger files: zero mismatches/errors,
  371,540,157 bytes read per copy. Deterministic seed 20261023 covered all 156
  defined disorder/lattice/UT-FT/file-type strata; it is not a full-file checksum
  proof for the whole archive. Source files were unchanged during their reads.
  The checked live p2 jobs use p2 MLdata/field banks, not the p1 raw archive;
  MLdata contains no symlinks into p1. No active p1 job was listed.
  Z: still reports filesystem Warning/Full Repair Needed and DirtyBitSet=True;
  the physical USB disk reports Healthy/Online. No independent second full
  backup was verified, no filesystem repair was run and no HPC data was deleted.
  Transfer confidence, filesystem integrity and single-drive loss remain separate
  questions. The researcher retains the deletion decision; the sample is not
  automatic cleanup authority. Existing loaders and selective B3 paths stay unchanged.
- Ti validation is consolidated in `Z:/p1/sims/Ti/Validation`, with101 ODBs,
  740 retained original files and full relocation hashes. The former HPC
  validation folder was deleted by the researcher. Forty-eight retained
  density-campaign tri/kagome/hex fracture histories are recovered with8,788
  genuine samples and19,576,675 monitored STATUS records. Source fingerprints
  are unchanged at read-only extraction. Fifteen histories are short; one has
  a genuine NaN post-deletion tail. The audit preserves times/missingness and
  bypasses the exporter's discarded-last-sample/artificial-zero-tail behavior.
- The validation calculation route now brackets first tensile LE11=.1105 in
  all48 cases and keeps whole-element deletion separate. Saved outer-section
  damage supports reusing preceding prefixes; unsaved interior states and the
  source's unpublished VUSFLD remain explicit limits. Selected pre-crossing
  KE/IE is at most.2854%, not a claim about startup/post-fracture dynamics.
- All48 exact-source periodic B21 conversion controls are available and use
  modified-material2D conversion1/S11 once, without double plane-strain mapping.
  All48 exact elastic compliance controls are complete (4 reused,44 new).
  All48 native cases are recalculated under the initial-triangle convention
  alongside distinct dissipation work estimates. Eleven benchmark cases provide
  37 current comparison rows, including10 converged QS loading prefixes and
  5 eligible matched-recovery estimates. Exact-source QS load/unload checks
  remain separate counterfactual histories. The tri10/.16 loading original and
  finer numerical retry failed before the criterion and are not extrapolated.
  A failed tri10/.13 load has a reviewed criterion-containing converged prefix.
  The B21 Explicit plastic axial/bending probe recorded zero artificial energy.
- Hsieh AppendixD explicitly subtracts the initial-slope triangle. That
  calculation gives negative area even for clean pre-criterion QS hexagonal
  states. Measured nonlinear recovery fixes recoverable-work accounting but
  does not reproduce the published work definition; IE-SE dissipation and
  recovery eta-J estimates remain separate from source-convention calculations.
  Selected plots read `audit/final/validation-results.csv`; no source/paper
  values are replaced. The researcher accepts the quantified kagome comparison;
  no further kagome agreement campaign is required.
- Full Figs8a/8b/10 overlays and dimensional comparisons are integrated into
  ValConvPlots. Fig10 provides18 digitised points with graphical bounds; only
  3mm comparisons are direct, while10mm values require declared sqrt(l) scaling.
  Source Fig8 normalisation and printed Fig10 density ambiguity remain visible.
  Original digitisation is preserved. The workbook retains its additive audit
  sheet and Deshpande!A50:L73 mirror with verified backups and no further edits.
- All20 Review lattices.py findings are reconciled. Nine bounded foundation
  repairs preserve canonical tri/kagome/hex/FCC properties and graph conventions.
  Full/disordered stiffness geometry remains unresolved; exact archived inputs
  bypass it here. Square/45square belongs to later orthotropic work. Shared
  exporters/calculation defaults, p2 datasets and paper/PSC values are unchanged.
  PSC and supervisor-agreed sizes/criteria remain deferred. No user code
  clarification blocks current validation. All queued auxiliary jobs are now
  settled;7 of10 matched unloads completed,5 pass the numerical closure screen,
  with failed controls explicitly retained. A new missing-case completion
  campaign now has4qualified new3mm prefixes: triangular13%/16% and kagome13%/16%.
  Kagome13% terminated after initiation and is retained without a fracture rerun.
  The hexagonal10mm/16% restart completed: KJ=5.3487MPa sqrt(m), positive
  area and endpoint KE/IE=.464%; it is included provisionally in Figs8a/10.
  Earlier KE/IE exceeds5% until.0239s, so a3.333times longer loading-rate
  control is armed after the two missing cases via `serial-continuation-20261102`.
  Endpoint screening is not full-history quasistatic qualification. The3mm/13%
  worker then stopped at.0195s with no known cause. Its partial source is retained;
  its unchanged restart also exited by18:40London2November, with field21/200
  and solver time.01068s saved. Queue and continuation workers are absent;
  neither10mm/13% nor the slower-rate control started. The cause remains
  unknown and the host did not reboot. Sources are retained and queue/owner
  states now require review; no solver is running. The earlier detached-process
  probe was not evidence of survival through this later interruption.
  `audit/new-validation/queue-resume-20261102/state.json` owns live status. It uses
  verified transformations of archived A1 inputs, not today's generator
  defaults. New13% hexagonal cases use nx80 without a new convergence claim.
  Abaqus input preflight passed; original inputs/catalogue remain unchanged.
  Two new13% hexagonal linear controls completed. Uniformly scaled existing
  sources reuse verified linear controls with explicit C/k derivation and parent
  identities, never nonlinear/dynamic equivalence. There are53calculated cases,
  159all-case rows,47selected rows/16cases and14numerically available paper cases. Every
  previously selected field/value is unchanged. New remaining simulations still
  require event/energy qualification before plotting.
  Triangular native comparisons are+0.66 to+5.38%, kagome+9.16 to+19.42% versus
  dimensional Fig10 (10mm requires declared sqrt(length) inference). Both3mm
  hexagonal initial-triangle values remain invalid; separate recovery estimates
  differ by+9.17%/.16 and+13.68%/.20 from direct references. The calculation
  audit is reproducible; universal source-method agreement is not established.
  The researcher requests a3November cutoff. Finalise the available numerical
  comparison and bounded limitations; kagome's9.8-19.4% direct3mm residuals alone
  do not require another rerun programme. Four absent plot points comprise two
  unsolved13% cases and two completed3mm hexagonal negative-area cases; the
  rate control addresses an existing10mm16% point. Keep measured/derived/scaled
  result provenance explicit when finalising the paper comparison.
  A no-rerun option is calculated separately: existing3mm hex16/20% recovery
  indices3.0710/4.6112 and exploratory13%3/10mm predictions2.1039/3.8411.
  Alternative linear-density extrapolation gives1.9159/3.4980; these two
  predictions are not independent validation points. The four values are now
  adopted for mixed-evidence display with common study markers and case-specific captions,
  source-bound to the unchanged native/recovery CSV; they are not four new native
  fracture results. Workbook and manuscript replacement remain pending.
  The49completed mapped ordered conversion controls pass current source/input
  checks, SPD and work/energy closure. All236 historical StiffMatrix INPs use
  physical123000MPa,.3 material. Retention is conditional on the correct source
  state, not the folder name. Appendix C remains the symmetry approximation;
  scalar stiffness/FT conversion and final filtering still require consistent
  implementation. Mesh/PSC, population processing and paper replacement follow
  the unique checklist. No new population solver programme is queued.
  Current paper exports distinguish native initial-triangle KJ, two accepted
  nonlinear-recovery indices and two explicit predictions at nominal relative
  density. Other energy controls stay diagnostic. The underlying native
  calculation and its unavailable negative-area values are unchanged.
  FTval/shared calcFT still retain the historical path;
  the corrected values are in external CSVs read by ValConvPlots.
  Marker sizes/layering now expose overlaps without coordinate jitter. Two
  explicitly labelled Fig.8b sqrt(3) hypothesis views preserve the original plot
  and all source K values; neither is an established reference correction.
  Paper legend wording is Current study. The maintained validation report has
  the final-paper checklist, including direct3mm primacy and explicit10mm
  length-scaled-reference wording; manuscript integration remains deferred.
  The file inventory and cleanup-review register cover code, workbook additions/legacy
  cells, raw/derived audit evidence, early reviews and named temporary work.
  Cleanup remains deferred until the final method and integration are accepted.
- The authorised existing Ti FCC periodic/20% nodal-disorder STATUS dataset
  processing and local/HPC archive delivery are complete. The generated labels,
  aligned banks and visual report are ready for the separate ML workflow.
  Other lattices, new FEA and ML architecture/training integration remain outside
  this completed data-processing task.
- Broader p1 research objective and phase remain `To be confirmed`.

## Authoritative Working Surfaces

- Abaqus generation and export: `SIMscripts/A1_FractureToughness-Ductility.py` and the active `SIMscripts/A2_*.py` exporters.
- Opt-in damage route: `SIMscripts/A2_DamageOUTpostProcess.py`,
  `resources/damage.py` and p2 `HPC/studies/Damage/review_damage.py`; readable products under
  `p2-DisorderML/samples/damage-audit/` (periodic) and the separate
  `p2-DisorderML/samples/damage-disordered/` comparison.
- ML-ready processing: `code/DataProcessing.ipynb`, `code/InputsOutputs.ipynb`, `resources/data_processing.py`, and `resources/MLdata.py`.
- Current validation plots are in `code/ValConvPlots.ipynb`; other mechanics
  notebooks and their roles are identified in `code/AGENTS.md`.
- Ti validation inputs/results: `Z:/p1/sims/Ti/Validation/README.md` and
  `case-index.csv`; use `file-manifest.json` for historical-path resolution.
- Validation audit: `code/validation_history_audit.py`, `validation_modal.py`,
  `validation_calculations.py`, `validation_benchmark.py`, `validation_comparison.py`,
  `validation_diagnostics.py`, `validation_failure_audit.py`, `validation_controls.py`,
  `validation_work_partition.py`, `validation_results.py`, `validation_inventory.py`
  and serial `validation_queue.py`; evidence under the external
  collection's `audit/`; readable report and unique task checklist in
  `samples/p1-validation/` within this paper folder.
  The canonical OneDrive workbook's Validation audit sheet is a sensitivity view,
  not replacement paper values. Resolve work/initiation limits before promotion.

## Last Verified State

- Repository structure and static guidance were reviewed on 2026-08-09.
- The original August review did not execute Abaqus/data workflows. The periodic
  damage pass opened the two selected ODBs in Abaqus 2024 Python:
  21 recorded frames each, original mesh/connectivity agreement, unchanged source
  SHA-256 hashes, zero missing expected SDEG/STATUS records. Final observed failed
  body parents: UT 83/2319, FT 7/2259. Twelve synthetic damage tests passed; full
  contract validation passed (78 non-failing, zero failed). This does not validate
  the complete archive, unreported beam section points or any new FEA.
- The four authorised disordered INPs validate independently: graph-degree
  original joints, producer-derived +/-sqrt(2) mm coordinate bounds, straight
  original FE chains and exact canonical edge sets. UT 397/747 have 9,463/9,461
  body elements and 2,319 parents each, excluding 830 grips each. Both FT files
  have 4,429 elements/2,259 parents. The maxB UT/FT pair shares exactly matching
  coordinates for all 788 common original joints. FT maxB/maxK INPs are
  byte-identical; exported STATUS/SDEG, displacements, reaction/loading and raw
  histories also match exactly, so they are duplicate exported responses, not
  independent specimens. All four exports contain 21 actual frames, zero missing
  expected STATUS/SDEG observations and no reactivation; source hashes remain
  unchanged. Final failed parents/elements: UT 397 95/97; UT 747 92/93; each FT
  9/9. Sixteen synthetic mapping/reduction tests pass. Independent live-ODB
  verification matches all 583,422 STATUS values, all 192,276 parent/frame
  failure and known masks, and 277,820 section SDEG values at five frames/file.
  The separate visual report retains all four file results and their provenance.

## External Requirements

- Abaqus Python/CAE and a valid license for model or ODB behavior.
- The relevant local `Z:/p1/data/Ti/...` data or QMUL HPC archive/scratch paths.
- The exact target lattice, disorder, mechanics mode, and scientific validation authority.

## Decisions And Next Task

- The researcher selected binary fracture: any constituent whole-element
  STATUS=0 gives parent 1; all known active constituents give 0; otherwise unknown.
  SDEG remains diagnostic.
- Production array 32085486 completed all 91 batches/18,002 records with zero
  errors. All 18,002 FIELDd NPZ/JSON pairs are checksum-verified locally:
  18,000 disordered plus the separate periodic pair, reconciled by 91 receipts.
  Corrected bank job 32095821 completed 0:0 in 1 h 13 min using bank-code-4c435cf.
  Original bank 32085487 was cancelled before execution and remains superseded.
- Four allD NPZ banks are verified in HPC p2/MLdata and local FCC MLdata,
  with exact existing ordered UT 8882, FT 8928 and MULTI 8811 populations and ID 0.
  Full bank byte hashes match; geometry, source hashes and saved field layouts
  reconcile. The frozen builder validated binary arrays, masks, onset and exact
  serialization round trips; the separate delivery proof checks byte identity,
  metadata/layout/coverage and D/mask headers without loading full label tensors.
- Recorded corpus checks cover 2,622,439,219 raw STATUS positions and 865,222,188
  parent/frame labels, with zero missing observations, unknown observed parents
  or reactivation. Independent native ODB comparison remains bounded to eight
  preflight products: 1,171,296 raw positions and 384,552 parent/frame labels.
- Eleven short UT histories preserve their actual prefixes. Each UT bank has
  50 absent sample frames/115,950 masked parent-frame entries; FT has none.
  Frame counts/presence and NaN unavailable times distinguish these from unknown
  observed STATUS; no interpolation or failure carry is applied. The real
  periodic0/UT601 prefix check, 13 bank tests and 13 report tests passed. Earlier
  contract validation recorded 85 non-failing/zero failed checks.
- The complete visual report is p2 samples/damage-dataset/README.md. Its
  execution/ folder retains per-file results/receipts, four bank proofs, source
  equivalence/padding evidence, HPC layout and directory-level source inventory.
  Frozen code, manifests and result records are checksum-verified in the remote
  FCC archive's damage-261016/execution.tar.gz; four bank JSON audit reports
  are in its bank-reports/ folder. MLdata retains its NPZ/CSV training/testing files.
- Home p1/Ti/disNodes/0.2/FCC/damage-261016 now retains only 94 successful logs.
  Copies also accompany the completed job's archived results.
  All 120 non-log launch files and four JSON reports from each local/HPC MLdata
  folder were removed after verifying the archived copies. NPZ hashes, arrays
  and all 19 remaining MLdata files are preserved. The processing archive is
  /data/SEMS-TaoLab/Niccolo-Forte/p1/Ti/data/disNodes/0.2/FCC/damage-261016.
- All 91 production scratch roots and the task-owned local staging/helpers are
  removed. Original ODB/INP/FIELDu/curves are preserved. The scheduled follow-up
  was deleted at the researcher's request and was not recreated.
