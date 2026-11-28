# Improve ML Accuracy — continuation brief

Read this brief alongside your existing chat's unfinished work and the user's
new annotations; reconcile overlaps rather than restarting or replacing them.
Do not load the sibling handoffs or the full source conversation by default.
Damage extraction, repository context optimisation, and surrogate design
optimisation are separate tasks. This brief owns model accuracy, loss machinery,
experiment review, regression-test examples and diagnostic notebooks.
It has not been dispatched automatically. New submissions require explicit scope.

## Current priority order (3 November; supersedes older next-step wording)

### 2 November authorised continuation

- [x] Submit15 CNN2/MSE feature fits: UT control/no-xy/no-designable/
  no-interfaces/no-present/no-context; FT control/no-xy/no-designable/no-pins/
  no-tip/no-tip-offsets/no-tip-distance/no-present/no-context. Seed42;
  post-refresh model-side suppression preserves operational masks and width.
  Immutable0fec8bf; gate35173267, fits35173268–35173282; all complete0:0/reload passed.
- [x] Submit six CNN2+spatial fits, UT0.1 all-edge/FT0.001 fixed-tip-box,
  seeds42/43/44; and missing CNN3/MSE seeds43/44 (four). Reuse verified CNN2
  and CNN3 seed42 evidence; fresh feature controls provide same-revision bridge.
  Immutable0fec8bf; gate35173283, fits35173284–35173293; all complete0:0/reload passed.
- [x] Download/verify/review all25 fits:450 files/7.12GB SHA256 matched. Updated
  feature-audit and Locality reports use matched controls, actual STATUS regions,
  TRAIN mean/variation and cost. Proposed field shortlist: UT CNN2+spatial0.1,
  FT CNN3/MSE. Feature attribution is one seed; retain full context until FT
  no_xy is confirmed on the chosen depth. Fresh/reused CNN2 repeat differences
  and descriptive global intervals are explicit. WINNER remains unchanged.
- [ ] Accept task-specific field configuration; if pruning FT inputs, confirm
  no_xy with matched full-context fits/seeds on that depth rather than assuming
  CNN2 gains transfer to CNN3. Avoid an additional broad feature sweep.
- [ ] Agreed HPO sequence: separate UT/FT field searches (about30 trials each),
  then freeze generators, regenerate TRAIN-only OOF fields and tune independent
  Predicted+True curves; confirm seeds, locked test last. Explicit submission
  approval remains outstanding. No new serial-curve gain is assumed; UT spatial
  peak-height/location safeguards still require downstream evaluation on CNN2.
- [ ] Defer signed second-difference supervision (change between recorded
  displacement increments) until CNN/spatial/feature results resolve. It is
  distinct from target-derived sudden-motion weighting. If revisited, invert
  affine scales first, mask valid triples and fit scales on TRAIN only; do not
  call recorded-index differences physical acceleration or use a large preset.
- [ ] **Deferred candidate — verified post-failure target masking (28 November):**
  compare the full-response control with curve/displacement supervision masked
  strictly after verified complete loss of load-bearing capacity. Detached-strut
  motion, contact and reaction ringing may dominate this tail when the intended
  target is quasi-static response; benefit is untested. Establish a task-specific
  criterion from sustained load loss and, where available, STATUS/connectivity;
  freeze TRAIN-calibrated thresholds before comparison. Preserve the fracture
  drop, event frame, observed STATUS labels and original time positions. Use
  explicit masks with finite tensor placeholders; distinguish post-failure
  targets from missing solver output. Average valid points per specimen before
  averaging the batch. Keep the scalar work-of-fracture cutoff a separate
  decision. Compare identical splits and common evaluation windows, reporting
  retained coverage, peak, onset, load drop and pre-failure curve/field errors.
  This records a later ablation only; no implementation, data filtering, winner
  change or HPC submission is authorised by this note.

- [x] Submit isolated follow-ups from8ca82d5: CNN confirmation/depth (ten),
  FT spatial balance (five), STATUS balance/UT confirmation (six). CNN/spatial
  gates passed; STATUS gate later passed too. PROJECT_STATUS and report-side jobs.tsv
  receipts own IDs/live state; do not repeat submissions.
- [x] Review/download CNN confirmation/depth and FT spatial balance:270 files,
  4.25GB SHA256 verified. Existing Locality/Loss reports own the completed review.
  CNN2 global/local gains replicate on42/43/44; CNN3 is one seed only. Accepted
  WINNER unchanged pending acceptance; OOF/curve confirmation is not authorised
  by this monitoring task. FT small spatial coefficients are one-seed candidates.
- [x] Resolve the requested UT spatial paired review: field gain is supported,
  but peak-height/location means deteriorate and paired bootstrap intervals for
  curve/peak/work changes cross zero. Keep a conditional loss recommendation;
  do not claim a universal winner or invent post-hoc acceptance thresholds.
- [x] Download/verify/review the remaining66 STATUS-balance, curve-term,
  FT-box and robust-loss fits:886 files/6.05GB SHA256 matched. Existing STATUS
  and labelled Loss subreports own the completed results. UT STATUS has a small
  replicated field/local gain; FT auxiliary still lacks displacement benefit.
  FT-box spatial0.001 is a one-seed candidate; MSE beats MAE globally. Curve
  derivative/bundle deterioration is distinct from peak-height-term benefits.
  Keep WINNER unchanged pending acceptance and do not repeat these studies.
- [x] Submit FT-box spatial screen (gate33799292; fits33799293–33799296): four seed42 coefficients0.001/0.003/
  0.01/0.1; both endpoints inside fixed box, whole-field MSE and scales unchanged.
  Reuse the fresh zero control; compare with all-edge balance. No STATUS weights.
- [x] Submit independent true-field curve-term study (gate33799243; fits33799244–33799291): eight arms × UT/FT ×
  three seeds =48 fits. True fields for both training/validation; unchanged base
  MSE for additive arms, fixed selection, historical shared oracle kept separate.
  Completed review includes per-term global/peak/post-peak/work, TRAIN-mean and
  variation metrics. Predicted+True deployment confirmation remains a separate
  decision. See Loss guide and report-side receipts; avoid repeat submissions.
- [x] Refresh maintained Independence/Input/Locality/Loss/STATUS/Variations
  reports; large four-column galleries replace superseded prediction triples.
  Historical true-field/shared-encoder curve-loss study stays separately labelled
  and now includes peak/post-peak windows, TRAIN means, costs and log histories.
- [x] Download/verify/review eight STATUS and13 FieldVariations fits:348 files,
  6.56GB match SHA256. Main Loss report includes actual STATUS-event and mean
  field evidence. No model has been automatically promoted.
- [ ] Lower-priority confirmation: UT residual and FT Gaussian candidates;
  explicit damage feedback only after loss balance; existing damage-to-curve
  input work remains deferred. FT residual is unsupported in the independent run.

- [x] Finish the source-layout cleanup and verification: named entry points and
  reviews under `HPC/studies/<Study>/`, imported helpers in resources; keep
  FieldToProperty's production rename and all active frozen job sources intact.
- [x] Review `independent-losses-261022-mixed` and its twelve retained banks:
  all30 folders downloaded/SHA256 verified; `samples/loss-study/README.md`
  contains the three-seed comparison and integrated global/local visual review. UT spatial and FT sudden
  are task-specific candidates; FT spatial fails the global-error safeguard.
  Neither combined curve preset is a universal winner. Dynamic weighting is
  tested, not adopted; keep the accepted baseline pending researcher review.
- [x] Implement and submit the independent Damage field-only screen: exact native
  strut consumer/head, field-only control, damage-only, auxiliary coefficients
  0.1/1; seed42,450 epochs/patience52, execution/reload gate. No initial OOF or
  curve fits; no true future damage input or inferred topology deletion. Gate
  33533900 and eight dependents33533901–33533908 use immutable633dbba; inspect
  actual status before any retry. Completed report: samples/status-study/.
- [x] Implement the isolated field Locality screen in `HPC/studies/Locality/`:
  degree-only, existing/gated local graph, adjacency/relative-geometry attention,
  one/two-block masked CNN. Latest researcher green light authorizes the screen;
  check PROJECT_STATUS for actual gate/submission before repeating anything.
- [x] Review/download all16 completed Locality fits33395470–33395485. Report:
  samples/locality-study/. CNN2 is the strongest single-seed candidate in both
  tasks; no curve benefit or multi-seed promotion has been established.
- [ ] Confirm promising field candidates across42/43/44, then generate their
  OOF banks and retrain Predicted+True curves. Evaluate frozen readouts too.
- [x] Implement the authorised13-fit FieldVariations screen: FT-only crack-face,
  UT/FT residual targets, FT-only box2/4, UT/FT Gaussian amplitude1/3 × width0.15/0.25.
  Gaussian coordinate is retained time-frame index, highest at the central two
  frames, positive at start/end. Reuse the plain Locality control, no CNN or
  combined changes. Check PROJECT_STATUS for execution before repeating jobs.
- [ ] If revisiting spatial loss, first assess task-specific coefficients/scales
  using final generators only. FT's tested0.1 coefficient strongly worsens global
  fields and its broader tip box, despite slight gains at actual STATUS onset
  endpoints. Do not spend on fresh OOF banks before a useful field-only result.
  Proposed FT coefficients0.001/0.003/0.01 versus existing0/0.1 evidence; no
  redesign until the balance question is answered. Submission receipts and PROJECT_STATUS own current execution state.
- [x] Check the existing historical true-field custom-curve-loss comparison:
  samples/loss-study/historical-shared-true-field/README.md. Same shared curve architecture/split,
  one seed; custom presets worsen overall RMSE even with true fields. It is not
  a completed independent Case1(i) oracle comparison. The matched independent test is now authorised above; do not repeat old shared runs.
- [ ] If peak errors still warrant loss changes after improving fields: MSE plus
  one train-scaled peak-height OR soft-location term, with other custom terms
  disabled. Isolate it with independent true-field inputs before Mixed deployment.
  Retire the unchanged full combined preset from immediate repeats; legacy loss
  classes/checkpoints remain valid. No new curve-loss job is implied.
- [ ] Keep maintained notebooks/metrics aligned with retained changes, including
  the interactive field viewer, UT/full and FT/zoom truth/prediction/error,
  curve error bars, fixed local-motion/peak/work metrics and log-scale losses.
- [ ] Only after field/architecture ablations: focused HPO, seed confirmation,
  frozen final selection and one locked-test evaluation. No active sharing HPO,
  correction pipeline, damage-feedback refinement or gradient instrumentation.

Case1(i)+Predicted+True is the current practical policy, not proof that its fields
are sufficiently accurate or that every optional implemented feature helps.
Future damage-to-curve inputs are a TODO AFTER the field/damage screen; do not
bundle them with the first auxiliary-output test. Full delivered banks contain
STATUS only. The26 October original-INP check supports prioritizing STATUS:
Ti softening is deliberately very short; SDEG measures degradation, not preceding
plasticity. Defer SDEG-only/both and new exports unless bounded observations
show useful intermediate information. Do not call the old STATUS-overridden
severity pure SDEG. The Damage guide owns the training-only balancing convention,
four-arm STATUS screen and deferred fair loss-budget/unknown-mask comparison.
Both auxiliary heads already update shared field representations; explicit
predicted-damage feedback remains a separate architecture test. Existing Tokenisation,
physics/strain and optimisation handoffs own those deferred directions. Output
PCA/autoencoder remains conditional on a demonstrated compression need.
Numerical fracture-metric acceptance tolerances remain unagreed; show fixed
metrics and trade-offs rather than inventing a pass/fail rule after seeing data.

### Latest input/seminar decisions

- [x] Submit MAE/Smooth-L1 field-only screen: gate33812045, fits33812046–33812053; fresh MSE/MAE/beta0.1/beta1,
  UT/FT, seed42. Eight final fits, no CNN/STATUS/derivative/OOF/curve changes.
  Same physical selection and train standardization; named Loss guide/receipts
  own submission. Results/review remain outstanding; no adopted improvement.
- [ ] Original physical-context contribution remains unmeasured individually.
  Feature audit in samples/input-feature-audit/ separates raw presence from
  mandatory operational masks, task-specific BCs and redundant tip coordinates.
  The2 November authorisation supersedes the old recommendation-only scope:
 15 fits now include raw-present/all-context controls on CNN2. Check current
  PROJECT_STATUS before any submission; do not duplicate completed/queued work.
- [ ] Retain FT gated-GNN/relative-geometry confirmation as lower priority than
  CNN2. Degree is task-specific and off. Do not combine unconfirmed candidates.
- [ ] All predictive report generators place variation/collapse below global
  TRAIN-mean plots; show spread separately from accuracy and keep classification
  metrics for STATUS-only. AcademicWriting owns reusable report order.
- Abandon the seminar's average-strain→macro-stress, beam-stress reconstruction
  and Ku=F proposals per the author's explicit decision. Do not revive them as
  pending PINN tasks. This does not cancel separately authorised damage work.
- Defer RNO/operator architecture changes. If needed later, compare an unchanged
  spatial encoder with direct20-frame, GRU, and continuous-time recurrent
  decoders, each task independently and fixed full-history evaluation. Start
  six seed42 fits; confirm improvements across seeds. No new exports, arbitrary
  time-resolution or loading-path claims from the current20-frame dataset.
  FNO/Geo-FNO and graph-kernel alternatives require explicit initial geometry,
  FT occupancy/topology and local detail; no periodic physical BC assumption.
  Primary reading: Liu et al.RNO https://arxiv.org/abs/2210.17443;
  Li et al.Geo-FNO https://www.jmlr.org/papers/v24/23-0064.html;
  graph kernels https://arxiv.org/abs/2003.03485 and multi-level kernels
  https://arxiv.org/abs/2006.09535. PINO's PDE-residual machinery
  https://arxiv.org/abs/2111.03794 does not resolve our missing valid fracture
  residual; the abandoned Ku=F/stress reconstruction is not revived by PINO.

- Pretraining means common lattice representation followed by specimen-sensitive
  fine-tuning; it does not imply per-test-specimen training. Prefer a later verified-early-response→full-history curriculum versus
  scratch at matched total updates. Masked independent random disorder may
  teach mainly a mean, while fixed topology can be memorised. One periodic
  specimen cannot teach the range of fracture behaviour.
  Deferred, not submitted; preserve all held-out specimens.

### Authorised isolated field variations

Use one explicitly frozen independent field control per task, seed42, original
MSE/split/scalers/budget. Do not silently change the control to CNN2 before its
confirmation. First screen final generators only; no OOF or curve retraining.

| Question | New fits | One change per fit |
| --- | ---: | --- |
| Static crack face | 1 | FT only: initial_crack_face; zero-init new projection column, unchanged common weights. FT26 retained nodes; omit unnecessary UT null fit. |
| Residual field coordinates | 2 | UT/FT separately predict training-mean residuals with per-node/frame/component scale and0.1 pooled-scale floor; evaluate physical reconstruction. |
| FT crack-tip emphasis | 2 | FT only: inside A1 CrRegMESH box weights2/4 versus outside1, normalized to specimen valid-entry mean1. Same box/features; no target-event weighting. |
| Gaussian frame emphasis | 8 | UT/FT × amplitude1/3 × width0.15/0.25, center0.5 retained-frame index. Baseline1 retained; weights normalized over valid entries. No regional/event weighting. |

Total13 new seed42 fits plus two reused matched controls. All other settings
fixed:384/8/3, batch2, AdamW,450 maximum epochs/patience52. Report global and
confirmed STATUS-event errors, FT box and local-motion timing/sign, cost and
parameter counts. Confirm worthwhile isolated variants across seeds 43/44 before
combining changes; only then pay for OOF banks and Mixed curve adaptation.

## Cleanup

- **Owner: HPC Cleanup chat** (researcher clarification3 November). Remote
  home/scratch/archive ordering, conventions and manual sign-off belong there.
  Do not duplicate that audit or filesystem cleanup in this Accuracy chat.

## Case 1(i) follow-ups

### Damage handback — full-bank ML integration next

`HANDOFF-DAMAGE.md` is the completed dataset handback FROM Damage Modeling TO
this Accuracy task. All four allD banks are delivered locally and on HPC; label
extraction, building, transfers and the old six-fixture replay are closed work.
Do not repeat them or treat the diagnostic fixtures as the training population.

- [x] Add a masked native-strut damage consumer, exact specimen/geometry joins,
  aligned frame0 slicing and save/reload checks against the actual MULTI banks.
- [x] Agree the first isolated ML experiment: field-only control, damage-only,
  and auxiliary binary strut-fracture loss0.1/1 on independent UT/FT generators.
  Class balancing fits train only; report damage accuracy separately from field benefit.
- [x] Prepare its matched control and GPU execution gate, then final-generator
  pilot. OOF fields/curve retraining follow only for useful candidates. Do not
  add it to the frozen current loss study. No new ODB
  processing, corrector or true-future-damage inference input is needed.

Use the full-bank masks and exact existing split, never frame/strut-level splits.
The consumer/experiment is implemented and submitted; the handback alone was
not accuracy evidence. Review the completed learning arms before promotion.

The user selected Case1(i) for the next source and custom-loss studies. Prepare
the input study first, with predicted/true/mixed and corrected/mixed-corrected
training sources, then isolated spatial/temporal/both field and soft-peak curve
loss comparisons. Reuse the completed baseline and its frozen banks. All
deployment results use predicted fields; correctors require nested training-only
cross-fitting for downstream corrected-field training. Keep this checklist active.
Input suite `independent-inputs-261015` completed; do not resubmit it.
Its18 October report selects `corrected_mixed` by fixed four-output validation
MSE ratio (.7437907 versus P .7569784). All1,167 files are SHA256-verified locally;
see `../samples/field-input-study/README.md` for modest per-output gains and the
true-field diagnostic. The22 October cost review and researcher decision now
select `mixed` (Predicted+True) for continued work, without correction. The
original numerical selection remains evidence, not the active policy. Windows runs live in
`Z:/p2` (user relocation), never checkout `data/`; generated reports belong only
in `Z:/00-PhD-gitRepo/p2-DisorderML/samples/`, not Documents/OneDrive copies.
Use the selected deployable input policy for the loss study, not automatically
raw predicted-only training. Set `LOSS_CURVE_SOURCE=mixed`,
`INPUT_SUITE=independent-inputs-261015`, `FIELD_BANK_SUITE=independent-losses-261018`.
Reuse its12 compatible field banks; submit only12 adapted MSE curve fits plus6
frozen-raw-field curve-loss fits under `independent-losses-261022-mixed`, with a
new disposable Mixed gate. Obsolete corrected-source loss jobs were cancelled
and their incompatible outputs removed; never reuse them as Mixed controls.
Submitted from20474b3: gate32868320 and18 full fits32868321–32868338. Their
afterok dependencies protect the gate and unfinished banks; check current status
before continuing, not another submission. PROJECT_STATUS owns latest evidence.
See PROJECT_STATUS and the compiled input-study report for live-check evidence;
do not resubmit completed or already queued work. True-field oracle evaluation cannot supply
unavailable deployment inputs. Loss coefficients remain provisional fixed presets,
not established optima; the run README records their exact values and provenance.

### Current decision suite and imported deferred ideas (12 October)

This remains the active detailed checklist, not a completed/disposable brief.
Performance takes priority over sharing. Initial screening now allows no more
than2% relative deterioration in each of FOUR global RMSEs: UT/FT fields and
UT/FT curves, separately, on identical validation specimens. It is not a final
fracture-quality verdict. Require similar/improved fracture-sensitive results:
signed local motion, timing/sign/path proxies, curve peaks, postpeak/ductility
and work using established definitions. Compare fixed, separately reported
loss components under identical train-fitted scales, NOT weighted training-loss
totals whose coefficients differ across ablations. Keep event counts, seed
variation and global errors visible; damage path/onset metrics follow the new
consumer. Numerical local tolerances remain to agree. This review rule does not
retroactively change frozen checkpoint/HPO selection or active job losses.
The user confirmed the following revised numbering. Local implementation is now
in `resources/MLcrossfit.py`, the existing dual runner/preflight and
`HPC/studies/Independence/B4_Independence.sh`. The original jobs failed at the split-ID
representation guard and were cleaned after correction. Replacement
`independence-261013-r1`, source6b0db82, gate31448215 and production31448216–31448245,
is fully COMPLETED0:0. All24 case fits and six banks are downloaded outside Git
to `Z:/p2/MULTI/Dual/Transformer/` after the researcher's relocation.
Review `../samples/independence-review/README.md` before further experiments.
Case1(i) is the current practical recommendation: four independently trained
models. Mean validation skill percentages across three seeds are UTfield6.11,
FTfield24.20, UTcurve4.55, FTcurve18.73; current joint Case3(ii) gives5.09,13.30,
3.43,−0.17. End-to-end FT curve collapse also occurs without UT/FT sharing.
This is evidence about the tested configuration/training, not proof of gradient
conflict or failure of every possible DUAL model. Preserve the pending safeguards
and locked-test boundary; no training/default changes are implied by the review.
The adjacent run README owns exact settings, bank provenance and invocation:

| Case | Separate training groups | Gradient boundary |
| --- | --- | --- |
| 1(i) | UT field, FT field, UT curve, FT curve (four) | Frozen fields feed independent curve fits |
| 1(ii) | UT field→curve, FT field→curve (two) | End-to-end within each mode, never between modes |
| 2a(i) | UT field, FT field, dual curve (three) | Frozen independent fields |
| 2a(ii) | Independent fields→dual curve (one) | End-to-end, shared curve stage |
| 2b(i) | Dual field, UT curve, FT curve (three) | Frozen shared field stage |
| 2b(ii) | Dual field→independent curves (one) | End-to-end, shared field stage |
| 3(i) | Dual field, dual curve (two) | Frozen field stage |
| 3(ii) | Current joint DUAL (one) | Both stages shared and jointly trained |

Main eight cases use suffix p. True-only curve input removes curve→field gradients,
so do not label it connected training or mechanically double all cases into t/p.
Saved true-field substitution is diagnostic, not a trained true-field oracle.
Staged fits use three-fold training-only out-of-fold predictions, with fold-local
scalers and separate inner selection IDs. Reuse independent banks in1(i)/2a(i),
shared banks in2b(i)/3(i). Evaluate deployable curves on predicted fields throughout.
Use one complete-pair split, identical feature information/masks/train-only scales,
three training seeds, matched per-task block capacity and training opportunities;
report total parameters/runtime and source mismatch. Fully independent means no
shared trainable projections, embeddings, normalisation parameters or optimizers,
not merely private encoder tails. The user now explicitly defers gradient
norm/cosine logging: compare performance first; mixed errors do not prove interference.
Compare on validation; leave locked test untouched until selection is frozen.

After this comparison, isolate WINNING-architecture follow-ups: initial crack-face
feature; FT-only A1 fine-mesh-box weighting; taskwise residual fields; local graph
block (then gated residual graph or attention-specific bias if justified);
spatial/temporal/both losses; corrected curve loss; auxiliary true-field
curve supervision; and the new sudden/non-affine weighting. Existing independent
loss trials are completed evidence, not experiments never tried. New runs must
use the matched population/configuration. Detachment is covered by staged versus
end-to-end controls; an online stop-gradient fit is optional only if scheduling
needs separating from gradient effects. Do not combine all changes at once.

### Locality/attention checklist — owned here, isolated from current loss comparisons

Use `HPC/studies/Locality/README.md` for the current controlled plan. The MSE
architecture screen can run independently of loss-study completion once its
implementation/gate is ready; combine winning changes only in a later test.

- [x] Degree-only independent screen completed: task-specific degree/8, absent
  FT nodes masked; optional input implemented but off in the accepted winner.
  Single-seed UT−0.64%/FT+0.06% global RMSE; no adopted benefit.
- [x] Retest LocalFieldGraph and gated residual independently: completed in
  Locality. Gated FT−3.52% is a lower-priority confirmation candidate, not a winner.
- [x] Adjacency-function attention and relative edge-geometry screen completed:
  add a learned per-head bias to attention
  logits using the validated task-specific initial graph. Retain global
  attention, FT absence and initial crack-crossing exclusions. Compare adjacency
  alone before adding relative edge geometry or graph distance; no extra tokens,
  dense per-node neighbour-ID vector or future-damage topology leakage.
- [ ] Evaluate the implemented one/two-block masked CNN variants in the isolated
  Locality screen. Implementation is complete, not an established accuracy gain.

Keep these predictive-accuracy comparisons in this chat; Tokenisation owns
motif discovery, not their accuracy verdict. No new handoff/chat is needed.
Do not bundle degree, GNN, attention bias, CNN and damage into one experiment.

**13 October priority clarification:** equal normalized MSE is an architecture
control, not a verdict against custom losses. After selecting the sharing setup,
prioritise matched MSE versus spatial/temporal field and corrected curve-loss
comparisons, reporting local-motion and peak/work metrics alongside global error.
Also prioritise three curve-training sources: predicted only, true only, and both.
All three must be evaluated on predicted fields for the deployment comparison;
true-field evaluation is an additional oracle diagnostic only. Use training-only
cross-fitted predictions where a frozen upstream model supplies training inputs.
True-only curve training cannot send gradients to the field generator; explicitly
separate that source comparison from claims about end-to-end architecture.
The sharing verdict now selects Case1(i); the source/loss follow-ups are prepared
through `HPC/studies/B4_Field-source-study.sh`, separate from the old suite.

Correction to the earlier verdict: fixed FT crack-tip-box weighting is a valid,
user-approved physical region priority, not leakage/cheating or a rejected idea.
Keep outside-region supervision and whole-field/inside/outside reporting. Dynamic
sample-specific weighting is a separate comparison, not a compulsory replacement.
Gaussian frame weights are implemented in the isolated FieldVariations screen:
1 + a*exp(-0.5*((q-0.5)/sigma)^2), mean-normalised over valid entries, with q the
retained frame index scaled0–1. Widths sigma .15/.25 and amplitudes
a 1/3 compare to uniform weighting. Check training-side event timing before claiming
the midpoint is typical; retain positive tail weights and per-frame reporting.
Do not mix Gaussian/regional/sudden weights in the first comparisons.

Field correction is now prepared after the independence verdict: a small residual
field-to-field model, initially separate by task, trained on held-out-fold field
predictions paired by specimen ID with true fields. Freeze the upstream model;
use field supervision first and assess both a fixed curve readout and subsequent
curve adaptation separately. Out-of-fold generators/scalers must not train on
their held-out specimens; final validation/test are never corrector training data.
Nested OOF correction, fixed-curve diagnostics and corrected-source adaptation
are implemented and evaluated in the completed input study. The cost-aware
decision does not retain correction in the active pipeline. No guarantee that
missing fracture information can be reconstructed.

Full available user/assistant histories of **Assess unified ML model feasibility**
(`019efa77-a47f-7693-9e6e-f606f5fc784f`), **Summarize GNN chat changes**
(`019daade-2de6-7391-abc3-3595077a4296`) and **Review cleanup folder**
(`019e22ce-8242-7570-a6ed-0a77fef97948`) were read on13 October through the
reconnected PC. All three may now be archived; nothing was automatically archived.
No additional experiment is needed from those histories: staged pretraining,
curriculum, topology attention and conditional output compression are covered below.
Load-conditioned decoding is already deferred later in this brief. The existing
CurveOutputs “Cleanup Ideas To Preserve” section retains uncertainty, Deep Ritz
and generative ideas; do not duplicate or activate them. The old RNN/GraphGPS/AE
notebook plans and obsolete wiring fixes do not become new work. Current DATA's
autoencoder reducer still returns None; no integrated reducer support is claimed.
No old code/notebooks need resurrecting.
Retain only these conditional alternatives, with no implementation/job authority:

- Separate field and true-field-curve pretraining followed by supervised joint
  fine-tuning; a true→predicted field curriculum is distinct from the existing
  auxiliary true-field loss, detached gradients and frozen-source fits. Consider
  only if the current interface evidence warrants it. Prefer source sampling
  over silently treating interpolated fields as physical states.
- Relative-distance/edge attention bias is already deferred. LocalFieldGraph
  supplies initial edge geometry before FIELD attention, not attention-logit bias
  and not curve-stage graph processing. An attention-specific comparison must
  add evidence beyond that control; no bundled GraphGPS/edge-token/damage redesign
  and no use of true future damage in disorder-only inference.
- Output compression only for a demonstrated cost/capacity need: train-only PCA
  first, held-out physical-curve reconstruction including peaks, ductility/work
  and worst cases. Legacy PCA helpers exist; this is not a verified dual reducer
  contract. Full curves and the field intermediary remain baseline. No input PCA
  before node tokenisation; motif discovery is separate. Consider an autoencoder
  only if PCA is insufficient, after verifying fit/inverse/checkpoint support.

Real dynamic-weight illustration now uses specimen8701's saved validation fields,
both original downloaded INPs (same retained initial coordinates verified), current
reference edges and saved train-only jump scales. See
`samples/accuracy-continuation/dynamic-weights-8701/README.md`:40 individual node/frame
maps plus UT/FT overviews, dynamic weights only, per-frame means in titles. This is
retrospective algorithm evaluation, not learned weights or an accuracy experiment.
Centred temporal abruptness has no endpoint contribution; spatial scores still
apply. Full winner-based dynamic training remains deferred with the other ablations.

**Reconciled ownership (8 October):** Improve ML Accuracy has now read the full
available user/answer history of Dual Model and this brief, reconciling them
with current code and the user's later decisions. Dual Model can be archived;
do not replay its commands. Keep this file until its detailed pending checks
and incoming references are consolidated elsewhere. PROJECT_STATUS's current
entries supersede the historical scheduler states and older proposals below.
In particular, the recovery/property runs are completed and reviewed, soft/soft
peak loss is implemented with comparison jobs submitted, and sudden/non-affine
weighting is implemented and CPU-tested but not yet GPU-tested/submitted.
None of those changes establishes a final accuracy winner.

Retained checks beyond the experiment queue: notebook controls and saved-report
dashboards listed below; controlled perturbed-input/pin-boundary illustrations
and scale-aware boundary-tolerance validation against the producer; keeping the
human test guide aligned with newly added tests. The historical task-embedding
diagnostic also remains a proposal: inspect gradients/updates and compare zeroed
or swapped embeddings with fixed checkpoint weights and validation IDs. Low
sensitivity alone is not a bug because task context and heads also identify the
task. These checks are not newly executed or authorised as extra HPC jobs by
this reconciliation. Newer user decisions retain priority; cancelled raw-damage
maximisation/direct-curve/Pareto-search proposals remain cancelled. Sibling
briefs were not loaded during this retirement audit.

Continue the Dual Model work in this thread; do not reimplement completed work.
Read repo AGENTS, applicable nested instructions and p2 PROJECT_STATUS first.
Canonical checkout: `/Users/niccoloforte/Desktop/Code/NF-PhD-gitRepo`.
The matched-suite implementation is `37350e9`; its batch bootstrap correction
is `6a3aee1`, published to both Git hosts and deployed before submission.
Consult PROJECT_STATUS for the latest verified scheduler state. Never
change a staged study or checkpoint to match newly edited source.

Preserve legacy DATA/MODEL/Transformer workflows and historical checkpoints.
The dirty .gitignore, FieldOutputs/test_field_loss.py and three notebook changes
pre-date the handoff: do not revert or commit them casually. Keep source notebooks
in p2/code, artifacts in ignored data/, human examples in ignored p2/samples.
Avoid duplicate trainers, loss implementations, notebook copies and classes.
Architecture remains owned by resources/MLdual.py; field losses by MLfield.py;
metrics/loaders by MLmetrics.py. This thread now coordinates their joint work.

Current user decisions: leave both data/ and samples/ ignore policies unchanged;
cross-computer data organisation is deferred. Soft-versus-soft peak-location
supervision is agreed in principle, with hard location retained for reporting
and the existing peak-height term retained. This documentation update does not
alter submitted jobs. Accuracy has now implemented explicit `peak_target_mode="soft"`
in CombinedCurveLoss / `target_mode="soft"` in SoftPeakLocationLoss, with saved
serialization and tests. Historical missing/default modes remain hard-target.
Corrected-loss submission evidence is recorded below. The user separately authorised
a true-field-to-property HPC test for UT Strength/Ductility/WoF and FT K_JIC.

8 October update: remaining property30367256/30367272 and joint30326584/30326586
verified COMPLETED 0:0, downloaded with B3 and checksum-checked. Do not repeat.
The ten-run comparison now includes residual (.837071) and true-field auxiliary
(.796952); neither improves every output. Property oracle R² values are .566/.760/
.963/.930 for strength/ductility/WoF/K_JIC on793 validation specimens, not predicted
fields. Reports/plots are in samples/accuracy-continuation/.
Corrected-loss follow-up submitted from c29d77f: gate30813256; full30813257–30813260,
two frozen sources × combined_no_location/combined_soft. Existing MSE controls
have matching source/configuration hashes and splits and were not repeated.
Full requests240h/oneGPU/12CPU/90GB; afterok gate preserves B1 archive workflow.
Last check: gate waiting for resources, full jobs for dependency. Inspect these
before any further submission. No new GPU success or corrected-loss accuracy yet.
Bounded thickness association uses29 train/validation specimens, no locked test:
weak simple correlations but broad batch-bootstrap intervals and batch confounding.
The user now parks further thickness auditing: retain provenance, but do not infer
no effect, alter features or regenerate data. The ten-run leader is provisional;
no configuration has been promoted to a default. Sudden/non-affine weighting is
now opt-in in StructuredFieldLoss and wired into DUAL; CPU-tested, not GPU-run or
accuracy-validated. The isolated B4 `--variants baseline,sudden` pair preserves
the anchor and fixed selection, with no derivative penalties. Do not repeat the
old magnitude/activity weighting as a substitute. See the runner README for the
formula, scope and proposed matched three-seed DUAL-versus-independent decision.
That independent control is not implemented/submitted; the user has now accepted
the 2% field margin and expanded the suite as specified above. Core reports lead with training-mean-relative
RMSE skill and new local-motion NRMSE; archived scores stay unchanged.
Recheck peak jobs after SSH is restored, without duplicates.
The user's latest annotations explicitly permit reconciling Tokenisation, Damage
and Optimisation briefs; these have been updated. Physics/strain has a separate
feasibility brief. No chat dispatched or physics/damage model implemented.

### Reconciliation from the Accuracy chat

Read current PROJECT_STATUS before treating earlier job states below as live.
Eleven completed matched-suite archives (six original, recovery detach/winner_probe/
curve_predicted/curve_true/ft_region) have been downloaded with B3. Residual/
true_field were still running at 18:25 BST on 4 October. Do not resubmit.
Eight joint runs have identical 7137/793/881 IDs. Joint scores: baseline .863022,
crack_face .807569, local_graph .902120, partial .841817, private .827576,
late_frame .865194, detach .866487, ft_region .809125. This is one-seed validation,
not a final winner. FT-region is a fixed geometric prior, not sudden-motion weighting.
Fresh curve_true fit, true input: UT RMSE1.639/FT3039.064; curve_predicted fit,
predicted input: UT4.360/FT6678.813. Source substitution degrades either fit.
Two-curve fit selection scores must not be ranked with four-output joint scores.

Property probe now submitted from immutable source47fabb9 through B1:
preflight30367256 (64 pairs/one epoch/4h), full30367272 (450 maximum epochs,
early-stop52,240h), afterok gate with kill-on-invalid-dep. Both PENDING at18:25 BST;
GPU execution still unverified. Both use 1GPU/12CPU/90000MB, andrena/pilot_andrena.
Home snapshot: /data/home/exy053/p2/MULTI/FieldToProperty/Transformer/field-property-261004/source.
Archive: /data/SEMS-TaoLab/Niccolo-Forte/p2/MULTI/FieldToProperty/Transformer,
labels field-property-preflight-261004 and field-property-261004. Inspect existing
IDs before acting; no duplicate submissions. It trains on true fields, joins
archived properties by unique specimen ID and leaves test targets unevaluated.

User reiterates sudden sample-specific motion, not large displacement, as the
weighting goal. Existing activity weights do not meet that distinction; keep
them excluded. No CNN, strain targets, damage extraction or PINN term added.
Keep stage two without an explicit disorder/latent bypass; such a bypass would
change the interpretability of the field bottleneck and requires a separate test.
Fixed Ti/FCC/BC channels and per-DOF boundary flags remain unnecessary.

The user-authorised bounded thickness provenance follow-up is complete: 33 paired
ML specimens, 66 INPs, 11 batches. All input coordinates match exactly and field
initial coordinates match within 5e-7 mm, with matching stems/source basenames.
Early sampled batches6538720/6538745 vary thickness per specimen/task; all nine
later sampled batches share a single UT/FT thickness across their three inspected
specimens. Sampled1000/1001 straddle the contrast. Archived conditional assignment
is consistent with first-UT thickness reuse, but batch6892743's B1 initial1901
disagrees with its INPs1001–1100. Merged Windows field paths cannot establish exact
response ODB provenance. Do not extrapolate to all IDs, infer density/error effects,
add features or regenerate records. Thickness/property association checks are now
authorised; use the verified INP-to-ID rows and training/validation properties,
report batch confounding and limited power. A nonsignificant trend does not
establish irrelevance. No thickness feature, filtering or FEA change is authorised.
Evidence: samples/accuracy-continuation/thickness-provenance.md and hashed JSON.

Tokenisation handoff was reconciled in handoffs/TOKENIZATION_NEXT_STEPS.md with actual
correlation-weighted PCA/KMeans code and read-only vault notes. Other handoff
briefs were not loaded during that original reconciliation; the newly authorised
follow-up now adds the retained concepts below to their dedicated briefs.
For later dedicated-task reconciliation, retain: damage is edge-specific, actual
element-to-strut membership, any failed constituent marks a broken strut, absent
FT edges separate from later breakage, missing deleted outputs not "intact",
irreversibility and visual validation. Nodal broken-fraction is only a summary;
shared displacement/damage heads do not enforce consistency. Optimisation should
retain curves initially, investigate field localisation/progressive-participation
proxies and direct properties, validate against real mechanical objectives, and
avoid force/energy reconstruction. No extra exports or optimisation code here.

### Validation review status

The 28 checks in test_dual_contract.py are automated software regression tests,
not 28 research models or a record of researcher sign-off. The user has reviewed
and corrected samples, but there is no evidence that they personally audited
every test assertion. Do not claim that approval or that passing tests prove
the entire scientific formulation correct.

Relevant assertions encode the corrected sample contract: UT800/FT788 nodes,
nominal tip (120,95) not a node, 26 retained crack-face nodes, UT2319/FT2259
initial struts, FT degree5 at (100,100), removal of its three downward links and
retention of (120,90)-(120,100). Tests use self-contained fixtures, not the ignored
sample generators. They also cover software-only behaviour such as gradients,
checkpoint reload and HPO locks which a geometry illustration cannot validate.
Owner: **Improve ML Accuracy**. The current guide is now in
`samples/accuracy-continuation/test-guide.md`, covering all 31 current tests,
with measured mask/gradient counterexamples and linked physical examples.
All 31 passed locally. Preserve the following maintenance requirements for that
human-readable guide
in `p2-DisorderML/samples/` covering EACH test in `test_dual_contract.py`, including
software checks, not just geometry assertions. Inventory the current tests by
name; 28 is the previously verified count, not a permanent expected count.
For every test show what it checks, why, how its inputs/manipulation/assertions
work, expected versus observed outcomes/tolerances, what failure it detects and
what it does NOT establish. Include small numerical examples where useful, but
prioritise labelled diagrams/plots and concise explanations over raw tables/code.
Examples: masked-node perturbation before/after; gradient paths that should be
active/blocked; predictions before/after checkpoint reload; a timeline for lock
and recovery tests. Related tests may share a figure, but each needs an explicit
entry. Link scientific assertions to corrected samples/producer evidence and a
deliberately broken counterexample that should fail. Reuse existing illustrations
where accurate; do not create notebook copies in data/ or make automated tests
depend on ignored samples. Request review of uncertain physical expectations,
not approval inferred from successful execution. Existing INP evidence is one
paired specimen, not an exhaustive archive audit. Preserve the documented
pin-boundary tolerance caveat. Keep it synchronized when tests change; it is not
an exhaustive archive or interactive-browser validation.

## Authorised matched suite and continuation

The existing runner now also implements late_frame, ft_region, winner_probe,
curve_predicted and curve_true. B4_Dual-experiments.sh submits thirteen isolated
variants through B1 from an immutable home snapshot, gated by its all-mode GPU
preflight. See ../HPC/DualOutputs/README.md for exact CLI, source/selection semantics,
weights and paths; PROJECT_STATUS is the submission record. Do not resubmit
existing labels or confuse a dependency queue entry with completed training.

Submitted suite: `dual-compare-260930-r1`, immutable source `6a3aee1`.
Preflight **29601762 completed 0:0 in 9m11s**, with all thirteen tiny archives
verified. Live audit on 4 October found no queued/running jobs: six full runs
completed (baseline, partial, private, crack_face, local_graph, late_frame).
Residual, ft_region, true_field, detach and winner_probe failed BEFORE Python
on sbg10: "Unable to locate a modulefile for 'miniforge'". The two curve fits
were cancelled through their dependency on winner_probe. Six successful archives
contain model.json/model.mdl, predictions, metrics and logs. No full-run accuracy
comparison was performed in that storage audit. Empty failed scratch is not
scientific evidence against those variants. Diagnose/validate the environment
before requesting scoped replacement submissions; never rerun successful jobs
by blindly submitting the whole suite. No storage-cleanup task is assigned here.
On 4 October the user authorised fixing this failure and resubmitting exactly
the five failed plus two cancelled experiments. Recovery is now submitted as
`dual-recovery-261004`, immutable source `0b9215e`: preflight 30326583;
residual 30326584, ft_region 30326585, true_field 30326586, detach 30326587,
winner_probe 30326588, curve_predicted 30326589 and curve_true 30326590.
All depend on the preflight; both curve fits also depend on winner_probe.
sbg10 is administratively drained with reason `modules`; the site bootstrap
works on login-01 and sbg23: after reconnection, preflight 30326583 was verified
COMPLETED 0:0 in 9m05s with all thirteen archives, and winner_probe 30326588
COMPLETED 0:0 in 2m43s with its field-source diagnostics. At approximately
15:47 BST the six training jobs were RUNNING with advancing epochs. No accuracy
comparison performed. No model/loss change was needed for this
node-specific failure. ../HPC/DualOutputs/README.md owns recovery IDs, paths and evidence;
consult PROJECT_STATUS before acting. Inspect existing jobs, do not resubmit.

| Variant | Job | Isolated question |
| --- | --- | --- |
| baseline | 29601763 | Fresh matched fully shared reference |
| partial | 29601764 | Private final field block |
| private | 29601765 | All field encoder blocks private |
| crack_face | 29601766 | Static crack-face input only |
| local_graph | 29601767 | Shared local messages with task-specific initial graphs |
| residual | 29601768 | Train-mean residuals and variation scaling |
| late_frame | 29601769 | Fixed positive late-load emphasis |
| ft_region | 29601770 | A-priori FT crack-tip neighbourhood emphasis |
| true_field | 29601771 | Auxiliary true-field curve supervision in joint training |
| detach | 29601772 | Stop curve gradients into field predictions |
| winner_probe | 29601773 | Frozen HPO winner, field-input substitution only |
| curve_predicted | 29601774 | Fresh curve stage trained on frozen predicted fields |
| curve_true | 29601775 | Fresh curve stage trained on true fields |

Preflight requests four hours; all thirteen dependents request 240 hours, one
GPU, 12 CPUs and 90,000 MB on andrena/pilot_andrena. The first attempt
`dual-compare-260930` failed before Python: module was absent in its batch
environment (29598744), so dependents 29598745–29598757 cancelled automatically.
The correction initialises site modules and exports HOSTNAME for their logging;
it did not prevent the distinct miniforge-availability failures above.

Use the HPO winner configuration (field THREE blocks, curve FOUR blocks), all
paired data, seed42/split42, 450 maximum epochs/early stopping. Baseline, partial,
private, crack-face, graph, residual, true-field auxiliary, detach, late-frame
and FT-region runs are independently compared. Old activity localisation is
excluded; its definition does not answer the user's local-anomaly question.
Repeat promising variants across seeds before interpreting sharing/capacity.

### Follow-up experiment priorities (not yet submitted)

First inspect the already-submitted suite. Subsequent candidates, owned by
Improve ML Accuracy and requiring explicit submission scope, are:

1. Repeat baseline and promising variants over TRAINING seeds (initialisation,
   minibatch shuffling, dropout), initially holding split seed42 and specimen IDs
   fixed. Use the same seed set across variants and report dispersion. Changing
   the dataset/split seed is a separate generalisation study, not this control.
2. Matched curve-loss comparison: MSE; combined loss with peak-location weight
   zero; combined loss with corrected soft/soft peak location. Keep other
   combined-loss terms/configuration fixed when isolating the peak term, retain
   peak-height supervision when enabled, and report hard location/height/work
   errors as well as curve MSE. Existing CombinedCurveLoss already includes
   PeakStressLoss via peak_weight. Distinguish the later optional field-source
   true/predicted × loss comparison from the current source-only suite.
   The explicit soft/soft correction is now implemented and regression-tested;
   select its saved option for this comparison. Preserve historical checkpoint
   semantics and do not modify the original suite. The user has now authorised
   this follow-up; jobs30813256–30813260 are submitted. Inspect before resubmitting.
3. Local non-affine displacement weighting, ONLY after the affine/local-separation
   examples and boundary/conditioning checks described below are validated.
4. Curve-stage sharing controls with fixed field sources if the interface
   results warrant them; do not change both stages simultaneously.
5. Capacity-matched field-sharing comparisons to distinguish extra parameters
   from the effect of sharing. This complements, not replaces, matched seeds.

Damage supervision still requires validated strut labels. Temporal decoding and
graph-relative attention biases remain deferred; no extra HPO or design search
is implicitly requested by this list.

winner_probe uses frozen winner weights with true-field substitution, no fit.
The two curve_* runs instead train fresh identically seeded shared UT/FT curve
networks, freezing the winner's field generator and switching only its source:
predicted fields versus true fields. Select on two curve scores; four-output
selection is unchanged elsewhere. Save both source evaluations for each curve
checkpoint. True-field results are oracle diagnostics, not disorder-only
deployment results. In-sample field predictions on training cases are not
cross-fitted; validation remains held out. No curve-depth HPO is implied.

Late-frame weights: raw 1+(t−first)/(last−first), then per-specimen valid-mean-one;
same across tasks/components, no dynamic error feedback. FT region: raw2 inside,
raw1 outside, UT1, same normalisation. Validated A1 dN=.2 reference box selects
125 retained nodes (x96.6..173.6,y54..136 in producer cell-size10 units), not an
Abaqus edge set. Global/inside/outside errors saved for every suite member.
Component weighting is parked: present scale-adjusted errors do not justify a
blanket U2 preference. This does not establish identical component difficulty.

Proposed affine-departure weighting is NOT implemented in this suite. For each
node/frame use task-specific initial neighbours and initial disordered edge
vectors. Fit a local displacement gradient A to (Uj−Ui)/length against
(xj−xi)/length, then calculate the RMS fit residual. Uniform translation and
affine displacement fields have zero residual, unlike current activity weights.
Validate neighbour rank/conditioning, masked targets and boundaries; at a node
with too few independent neighbours the residual is not informative. Fit a
robust positive residual scale on training data only, floor it, and use
1+g*q/(1+q), g initially1, normalised over valid values, detached from gradients.
This would weight the existing displacement error, not penalise true fracture
gradients into smoothness. Elastic non-affinity can also trigger it: it is a
kinematic localisation proxy, not a plasticity/damage label. Show affine and
local-separation samples before implementation. Temporal slope-change weighting
would be a different isolated test, not an implicit part of this proposal.
This is an adaptation of local best-affine-residual reasoning, not a validated
FCC damage classifier; background: Falk & Langer (1998),
https://doi.org/10.1103/PhysRevE.57.7192.

## Earlier implementation and evidence

The existing HPC/DualOutputs/A0-HPC-Dual-test.py accepts --experiment:
baseline, crack_face, local_graph, partial, private, true_field, detach, residual,
localization. Its --base-model-json anchors fresh experiments to saved dual
architecture/training/loss configuration, not saved weights. Use fixed split
seed 42 independently of training seed; record parameter counts and split hash.
All nine modes passed full-800-node synthetic train/save/diagnostic/reload checks;
23 dual tests and 14 field-loss tests passed. This is not GPU/accuracy validation.

- Baseline has shared field blocks and shared curve blocks, task embeddings,
  masks and separate small output heads. Task streams do not attend across tasks.
- Partial defaults to shared early field blocks and a private last field block.
- Private separates ALL FIELD ENCODER BLOCKS, but not projections or curve stage.
  It is not complete task independence. These tests isolate an intervention,
  not the cause of every downstream curve error. At winner depth 3, field
  parameters are 5.98M / 7.76M / 11.31M; capacity is a confound.
- LocalFieldGraph is one shared message MLP consuming distinct UT/FT initial
  edge lists and specimen-disordered edge vectors/lengths, before global
  attention. No additional tokens, hard adjacency-only attention or evolving
  fracture. Reuse reference_field_edges. Counts UT2319/FT2259; FT degree5 at
  (100,100); three downward connections removed, (120,90)-(120,100) retained.
- crack_face reuses the existing opt-in initial_crack_face feature: 26 retained
  FT nodes, UT zero. Compare baseline/crack-only/graph-only separately first.
- true_field adds supervision on true fields through the SAME curve network
  (default auxiliary coefficient .5). detach independently blocks curve-to-field
  gradients. Neither is a third model. Default joint gradients are unchanged.
- residual is optional: each node/frame/component learns (U−training mean)/scale,
  with per-location training variation floored at .1 times the original pooled
  frame/component scale. One saved affine inverse reconstructs physical U, and
  the curve input uses the same residual coordinates. No existing run was changed.
- localization reuses current bounded target-activity displacement weighting,
  with spatial/temporal penalty coefficients zero. See limitations below before
  interpreting this as anomaly or crack-region weighting.
- Legacy graph_semantics="fcc_initial_v1" explicitly opts into the corrected
  FT cut/bidirectional graph; historical defaults/loading remain unchanged.
  Corrected legacy GNN training requires native FT788 (unmasked legacy pooling),
  while the dual graph handles masked canonical800. Transformers are unaffected.

## Completed runs and what their evidence says

All requested transfers finished through B3 on the Mac. Full HPO's archive-relative
path is `MULTI/Dual/Transformer/HPO/dual-joint-hpo1`, including DB and checkpoints.
The current Windows root is external `Z:/p2`; Mac-only copies await ZIP reconciliation.
Job26375307 completed in 9d14h05m: 45 complete,10 pruned,1 waiting retry; NOT 200
evaluations. Winner46, epoch58, fixed score .82661694 (earlier37: .83263056).
Validation RMSE skill vs training mean: UTfield4.20%, FTfield16.55%, UTcurve4.06%,
FTcurve12.14%. Better joint score does not mean all branches improved.
Full archive/missing-older-HPO inventory: samples/hpc-archive-review.md.
Shared ML-HPOpostProcess.ipynb supports dual; DualPostProcessing uses best/.

Twelve completed independent/dual loss trials and three preflights are local.
Names: loss-{UT|FT|DUAL}-{baseline|spatial|temporal|both}-260917, under their
UT/FT Field/Transformer or MULTI/Dual/Transformer parents. Do not resubmit them.
Independent field spatial RMSE is UT .96039 / FT .10852 versus final dual HPO
1.03037 / .12308. Independent validation counts799/804 versus dual793 and
different capacities/training mean this is not a controlled superiority claim.
The independent routes remain viable fallbacks, not abandoned code.

### Same-checkpoint true-field substitution already exists for four loss runs

Physical curve RMSE, predicted-field input → true-field input, same793 specimens:

| Run | UT | FT |
|---|---:|---:|
| baseline | 4.501 → 4.761 | 6672.490 → 7921.395 |
| spatial | 4.412 → 4.689 | 7538.217 → 7674.865 |
| temporal | 4.620 → 3.928 | 6493.434 → 8018.200 |
| both | 4.362 → 4.098 | 7031.547 → 7719.865 |

These are saved true_field_curves.npz, not newly trained oracles. FT worsens for
all substitutions; UT improves for temporal/both. Distribution mismatch or
co-adaptation is plausible, not proved. Do not infer that inaccurate fields are
physically preferable or that field errors cannot cause curve errors.
Trial1 still lacks this saved diagnostic. The authorised winner_probe generates
the winner comparison with reconstructed original DUAL_DATA/context;
its model.json stores reference features, not every sample's pin memberships.
Do not silently replace sample-specific context with the reference flags.

Review end-to-end curves, same-checkpoint substitutions, and true-field-trained
curve baselines separately. Field sharing alone cannot locate curve-stage
interference. Curve-only sharing controls with fixed field sources may be a
subsequent experiment; avoid simultaneously changing both stages before these
diagnostics. Keep matched samples/transforms and distinguish frozen versus
retrained downstream networks explicitly.

### Loss provenance: correct the user's understandable assumption

Final HPO winner fields use MaskedFieldMSELoss; curves use MSELoss. Trial1 also
uses MSE. HPO allowed curve mse OR CombinedCurveLoss; winner selected mse by the
fixed selection score. The later custom spatial/temporal field losses were NOT
in that HPO. They ran in separate loss trials. Do not claim the final HPO used
all custom losses or that MSE is universally best; studies/seeds are limited.
New architecture runs anchored to this winner inherit those loss choices.
Explicitly state active loss classes and nonzero coefficients before future jobs.

The saved study contains 34 completed MSE trials (best fixed score .82661694)
and 11 completed combined-loss trials (best .86242156). This is not a matched
loss ablation: architecture, coefficients and optimisation also vary. The fixed
score rewards baseline-relative MSE, not peak/work/ranking quality. Combined loss
also changes per-specimen scaling (target-range normalisation versus train-fitted
task scaling), as well as adding derivative/feature objectives. Predicted-field
error could interact with these objectives, but is not established as the cause.
The submitted source tests do NOT isolate loss choice. A later matched
true/predicted-source × MSE/corrected-combined comparison could do so.

## Latest user clarifications and the next decisions

The earlier sample-review brief remains applicable: spatial/temporal supervision
already exists, so do not present it as a new method. Crack-face-only is a small
interpretable boundary-cue ablation, not a promised large gain: coordinates already
encode much of the location. Do not bundle degree, orientation counts and incident
length statistics into a new feature set; degree is only a possible later comparator.
Architecture ownership has moved from Dual Model into this Accuracy continuation.
Keep architectural and loss changes separate; inspect all four outputs, regional
errors, signed displacement jumps, true/predicted-field curve behaviour and seed
stability on validation, not repeated locked-test inspection.

Review the controlled input gallery in samples/: show actual perturbed coordinates
and offsets, label the deliberately moved node, and zoom the relevant pin boundary.
Keep reference coordinates invariant across specimens; displayed sample geometry
must not conceal the perturbation. Define/test a scale-aware circle-boundary
tolerance against the producer's intended inclusion rule, using inside, exactly
on-boundary and outside cases under rescaling/translation. Do not use a tolerance
large enough to erase genuine disorder-induced pin-membership changes. This issue
is documented, not already fixed. Damage and strain targets need separate explicit
data contracts; do not relabel initial crack-face membership as evolving damage or
perform additional Abaqus exports through this brief. The old draft's "no new
jobs" sentence is superseded only by explicitly authorised submissions.

1. **Weighting needs correction in interpretation, not a silent code change.**
   Current q combines mean squared scaled neighbour displacement differences
   and adjacent temporal first differences; then sqrt/component averaging,
   bounded 1+gain*q/(1+q), and specimen-mean-one normalisation. It is not |U|,
   but smooth affine loading has nonzero gradients and upper nodes can have
   larger temporal increments. It is NOT sudden-change/acceleration or local-
   anomaly detection. The user's concern is valid. Compare illustrations of
   rigid translation, affine loading and local separation before proposing a
   new weight. Consider deviations from a local affine motion fit/training-only
   expected gradients, and changes in load-normalised temporal slope. A raw
   neighbour mean is boundary-biased; avoid claiming it solves the issue.
2. **Component and frame weights:** user wants evidence-led U2 and late-frame
   emphasis. Final HPO physical U1/U2 RMSE: UT .7869/1.2264, FT .0639/.1619.
   Divide each error by its saved training frame/component scale: UT .3871/.3363,
   FT .0503/.0393. U2 has larger physical error but U1 larger standardised error.
   These are pooled scale comparisons, not location-wise specimen-variation skill.
   Standardised first→last frame RMSE grows UT .0898→.5381, FT .0257→.0716.
   A modest late-frame experiment is justified; blanket U2 priority depends on
   mechanical objectives, not raw magnitude alone. Quantify per-component/frame
   baseline skill and curve sensitivity; retain positive weights and fixed
   unweighted validation reporting. Late-frame weighting is now part of the
   authorised suite above; component weighting is parked.
3. **FT region prior:** user means an a-priori crack-tip neighbourhood, NOT the
   actual realised crack path. This is a reasonable independent experiment.
   FCC A1 CrRegMESH = [xCrE−2.1a,xCrE+5.6a,H/2−4.1a,H/2+4.1a], a=unitCellSize;
   CrRegSTAT is a different smaller box. Meshing selects edges in the former.
   Validate task units, xCrE vs nominal tip, initial/reference coordinates and
   node/edge membership before reuse. Show a labelled mask; choose modest
   FT-only positive regional weights and retain outside-region supervision.
   The suite now implements that bounded prior with whole-field/inside/outside
   and curve reporting; it does not classify damage.
4. **Damage:** local graph gives useful endpoints/representations for a future
   strut head, but does not itself predict damage. A head can read endpoint
   embeddings plus edge geometry to predict strut histories without new
   Transformer tokens. Handle endpoint-order invariance, masks/absent struts,
   loss imbalance and valid frame alignment. Do not remove edges based on true
   future damage during inference. Validated labels must come from the separate Damage variable processing task FIRST.
5. **Residual model:** optional experiment, NOT a change to all predictions.
   Mean is task-specific, node-specific, frame-specific, component-specific and
   training-only. Compare physical-unit errors/diversity/curves; floor small
   variation. Work through the numerical example in samples before running.
6. **Design diagnostics are not HPO:** for a fixed model, ask whether predicted
   good designs are actually good using held-out known FEA cases. Top10 recovery,
   objective ranks/regret/false feasibility do not optimise hyperparameters,
   generate designs or train the model. Selection rule remains unchanged.

## Deferred ideas: retain explicitly, do not silently launch

- Temporal/load-conditioned decoder: no need to average201 curve points to20
  fields. First audit whether relevant events are observed; interpolation does
  not recover missing event physics. Higher-frequency export needs approval.
- Graph-relative attention bias: later comparison, separate from local messages;
  keep long-range attention. No hard adjacency-only Transformer.
- GNNExplainer: defer until graph benefit/model reliability are established;
  no separate explainer handoff was sent.
- NN derivatives/saliency: diagnostic first, not model-derived importance weights
  that may reinforce current blind spots. No sensitivity-based weighting added.
- Curve integrals: current UT diagnostic uses each curve's own postpeak1%
  crossing and reports missing crossings. FT full-domain work is a proxy, not
  fracture toughness or initiation work. Validate physical cutoff definition
  before changing objectives. A weighted MOO sum needs fixed reference/train-
  only normalisation and several trade-off weights while retaining both axes;
  it is not equivalent to recovering an entire Pareto front.
- Soft peak-location mismatch: current SoftPeakLocationLoss compares softmax-
  weighted predicted x with hard target argmax x. Exact prediction may have
  nonzero loss. Illustrative x=(0,1,2),y=(0,1,.99),beta20: hard1,soft1.450,
  normalized squared penalty .05066. This is not curve smoothing. Consider an
  explicitly versioned soft-versus-soft term (now agreed in principle) with the same scale/beta and
  exact-match zero/finite-gradient tests; retain hard peak-position diagnostics
  since soft centroid is not always the physical maximum. Disable only this
  term in a new combined-loss trial if necessary; do not alter archived losses
  or assume higher beta alone fixes consistency. Final winner MSE is unaffected.
  Precisely: leave the prediction's soft centroid unchanged, replace only the
  hard target argmax by the target's soft centroid using the SAME beta and
  target amplitude scale. Equal curves then produce equal centroids/zero loss.
  Keep all other combined-loss terms fixed in an isolated comparison; test
  exact equality, shifted peaks, broad/double peaks and finite gradients.
  No corrected peak-loss implementation or training is included in this suite.
- Drop raw sum-of-element-failure maximisation, standalone direct-curve benchmark
  and standalone Pareto-specimen search per the user's earlier cancellation.
  Retain design-screening diagnostics here; curve/field-only design objectives belong to the separate Surrogate optimisation task.

## Review material and continuation order

### Collect and visualise this suite

1. Read the home manifest and scheduler status before downloading. Launch and
   logs: `/data/home/exy053/p2/MULTI/Dual/Transformer/dual-compare-260930-r1/`.
   `jobs.tsv` is authoritative; `source/` is the immutable submission snapshot,
   including the earlier test/trial/loss scripts. The maintained scripts remain
   in the home Git checkout's `p2-DisorderML/HPC/` directories.
2. B1 stages to `/gpfs/scratch/exy053/<job-id>`, writes `mlruns/`, copies outputs
   and logs into archive `p2/MULTI/Dual/Transformer/<suite>-<variant>`, then
   removes scratch only after success. Failed scratch is retained. Check exit
   status AND archived model/results/logs; a queue entry alone is not a pass.
3. Download each completed variant with the existing macOS script, from repo
   root, for example:

   ```bash
   bash p2-DisorderML/HPC/B3_ML-transfer-mac.sh MULTI Dual Transformer dual-compare-260930-r1-baseline
   ```

   This creates only artifacts under ignored `data/`. Do not copy notebooks or
   processing scripts there. The preflight's thirteen tiny outputs have names
   `<suite>-preflight-<variant>` and demonstrate execution, not predictive skill.
4. In maintained `code/ML-DualOutputs.ipynb`, set `LOAD_RUN` to that local run,
   `LOAD_MODEL=True`, `LOAD_DATA=False`, `RUN_HPO=False`, `RUN_TRAINING=False`.
   This inspects a checkpoint without raw MLdata or accidental retraining.
   Reconstructing source-conditioned predictions needs matching DUAL_DATA;
   plotting existing saved arrays does not.
5. In `code/ML-DualPostProcessing.ipynb`, change `RUN_DIR` to the same run and
   rerun from the top. Both UT/FT curve and field dashboards, component/frame
   errors, diversity, paired errors, live field viewers and log-loss plots
   already consume the saved contract. Keep one maintained notebook in code/.
6. Its source-comparison helper uses explicit `*_predicted_field_curve_sample_metrics.csv`
   when available and `*_true_field_curve_sample_metrics.csv`, joined by ID.
   For curve_true, standard curve outputs also use true fields: they must NOT
   be labelled predicted-field inference. Missing explicit predicted tables in
   this case raise an error. For ordinary runs, standard predictions are the
   valid fallback. winner_probe preserves the source winner's history; it has
   no NEW training epochs. Do not interpret that inherited loss plot as a refit.
7. Read `results/design_diagnostics.md` for readable ranking/top10/regret
   reports; the JSON is for cross-run aggregation. These are implemented in
   MLmetrics and the experiment runner, not a dedicated existing notebook
   dashboard or a retroactive addition to old runs. `ft_region_metrics.json`
   provides inside/outside/global errors for the FT-region test. Interpret
   these alongside the existing spatial viewer, not raw weighted loss alone.
8. Compare fixed validation scores only within comparable training modes:
   four-output joint fits versus baseline; two-curve fits against each other.
   Compare physical per-task metrics and train-mean skill across all modes,
   joined by identical sample IDs/splits. Inspect oracle/deployable sources,
   epochs and parameter counts. Use ML-HPOpostProcess only for the original
   Optuna study: this fixed ablation suite is NOT another HPO database.

### Notebook backlog — owned by Improve ML Accuracy

Existing DualPostProcessing supports saved UT/FT curve/field diagnostics, live
field viewers, log-scale losses and same-checkpoint field-source comparisons.
Shared ML-HPOpostProcess supports dual Optuna studies. These capabilities do NOT
mean that every new experiment switch or diagnostic already has notebook UI.

Pending targeted work, preserving current cells/user edits and familiar syntax:

- Expose design ranking/top-recovery/false-elite/regret from the saved reports;
  distinguish UT cutoff work from the FT full-domain work proxy.
- Display dedicated FT inside/outside/global region comparisons from saved
  ft_region_metrics.json, alongside the existing spatial viewer.
- Expose fresh-run configuration for implemented sharing, graph/crack-face,
  residual, interface and fixed-weight options in DualOutputs, through shared
  framework methods rather than duplicate HPC subprocess/training logic.
- Provide a matched suite-level comparison of all four outputs, source mode,
  splits, seeds, parameter counts and epochs. Four-output joint selection scores
  and two-curve fit scores are not interchangeable.

Prefer existing notebooks for single-run controls/diagnostics. A small dedicated
ablation-comparison notebook under p2/code may be justified for repeated multi-run
review; propose it before creation, and do not create one notebook per variant
or any notebooks in data/. Broad notebook rewrites require a scoped plan. Missing
new artifacts must be clearly reported while older runs remain reviewable.
All loss axes remain logarithmic; worked feature/weight calculations stay in
samples/. This backlog is documented, not already implemented by this handoff.

### Earlier visual explanations

Generated on29Sep, ignored under p2/samples: dual-sharing-{baseline,partial,private}.png,
dual-peak-loss-explanation.png, dual-field-difficulty.png,
dual-clarification-evidence.md; reproducible via explain_dual_sharing.py.
Existing dual-experiment-examples.md and hpc-archive-review.md remain useful.
The user's reading-position question concerns Improve ML Accuracy, not this
thread. Its latest annotation references the earlier implementation report
beginning "The implementation and slides are complete for this phase". Resume
conceptual reading with the subsequent response beginning "I checked the current
code. No changes made. Two corrections to my earlier explanation are important";
then the status response "All twelve trials completed successfully". Review the
preceding implementation report too if only its job table has been read. Actual
read status cannot be observed; these are verified message anchors only.
The user will finish reading/annotating from the quoted correction response and
then paste this handoff into Improve ML Accuracy. Await that user-led transfer;
do not automatically dispatch it or treat the unread material as approved.

Next address the recorded incomplete experiments and compare matched
validation results. Keep baseline/crack-only/graph-only and encoder controls
separate. Use the same home→scratch→archive workflow, complete diagnostics,
source provenance and up-to-date Git. Keep locked test unused for development.
Retain the full201 curve intermediary and separate-model fallback. Do not let
this handoff expand into all deferred projects automatically.
