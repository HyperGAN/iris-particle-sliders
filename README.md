> **Calculated memory planning:** training **80 GiB VRAM / 64 GiB host RAM** (512×512, B=2, FP32 DiT/adapter; BF16 TE); sampling **68 GiB VRAM / 64 GiB host RAM** (1024×1024). See [MEMORY.md](MEMORY.md) for checkpointed/phase variants, attention fallback and exact limits. These are conservative calculated budgets, not measured peaks.

> **Fresh native training uses core 0.18.1, ParticleGAN 0.18.1 and `particle-joint2-r16-v1`, the current leaderboard winner.** The anima-2b-v2, 0.16.0 and HNDL results below retain their original environments.

**Opt-in new-cohort initialization:** [cached fresh, strict FULL and RAW velocity API](docs/explicit-cached-fresh-initialization.md). Use the recorded source for each archived cohort.

**Current finished-image guidance:** use existing Golden Hour **G0.012 RAW32**,
fixed D `0.018000000000000002` / bank `0.03`, horizon128. The four-case primary
intended-effect ON−OFF mean is `0.020561928239961464`; the separate completed
fresh-seed mean is `0.01689556334167719` on the original two neutral prompts.
Use exact options `lr=0.012`, `d_lr_mult=1.5000000000000002`, `prior_lr_mult=2.5`,
`ema_decay=null`. [Scope, native1024 consumer and how-to](docs/finished-output-learning-rates.md)
· [portable values](docs/finished-output-rate.json). Reuse the saved checkpoint
and scores; no repeated search or additional confirmation is required.

The earlier native128 RAW128 **response-SSE diagnostic** selected G0.004;
its development `0.41552692957922055` and six-example held-out
`0.46889995235620385` remain in [historical evidence](LEARNING-RATES.md#historical-native128-research-recipe).
It is not the current finished-output selector. The public factory/HNDL/render qualifications apply to their respective recorded sources.

Earlier qualifications and their reproduction commands remain in the [archived source](https://github.com/HyperGAN/iris-particle-sliders/tree/7236ede009983b9fdbe020c5eed7c65a466ba408).
A separate opt-in build now connects the actual native Iris hooks to shared
HyperGAN develop/HNDL projection and spatial critic graphs. See
[the profile, exact pins and qualification limits](HYPERGAN-HNDL.md).

For the new common session/CLI interface, see [LIFECYCLE.md](LIFECYCLE.md).

# Iris particle sliders

Fresh native fits select `particle-joint2-r16-v1` with core 0.18.1 and
ParticleGAN 0.18.1 (`unified_v20`). Iris uses its own RGB velocity teacher and
joint, single-stream and pixel attention. Each logical Q/K/V/O projection has
a zero-up rank-16 shared-net branch with its own router; all branches share
one width-384 mixing net and a 256×4 bank. The joint2 critic reads each
[candidate, target, neutral] triplet per position in one width-128 spectrally
normalized encoder and scores `0.5 * (J(c, t, n) - J(t, c, n))`, mean-pooled,
so the target itself scores exactly zero (sigma 0.15). Pass
`--network-profile anima-2b-v2` to replay archived cycle28 runs; their FULLs resume with the product
revision that wrote them (RAW loading is unchanged). Use `iris-slider-train` and
`iris-slider-response` with the usual model and prompt arguments. The pinned
parent commit `9d69389a` retains the original training and RAW environments.
Use [the 0.16.2 product revision](https://github.com/HyperGAN/iris-particle-sliders/tree/2def87b8fc0dea246a95d2ca72b137b346bd3293) to resume earlier paired FULL checkpoints.


The installed trainer uses the shared ParticleGAN game on native `[1,3,H,W]` RGB velocity fields.

## Install

Python >=3.11; install your selected PyTorch >=2.7.1 build first:

```bash
python -m pip install '.[dev]'
iris-slider-train --print-card
```

The shared package and upstream `speridlabs/iris-3b` are immutable Git dependencies.
No native runtime, model weights or shared implementation is vendored here.
[backend.lock.json](backend.lock.json) records source and model pins.
See [VALIDATION.md](VALIDATION.md) for the historical qualification archive.

## CPU software check

```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  iris-slider-train --dummy --steps 5 --stop-after 2 --outdir outputs/iris-check
iris-slider-train --dummy --steps 5 --resume outputs/iris-check/training.pt \
  --outdir outputs/iris-check
iris-slider-response --dummy --adapter outputs/iris-check/response-adapter.pt \
  --row 0 --out outputs/iris-check/velocity.pt
python -m pytest -q --basetemp="$(pwd)/test-tmp"
```

`--dummy` uses actual upstream tiny IrisDiT with random weights and synthetic
text, on CPU, without downloads. It proves native forward/gradient/serialization
wiring only. It does not train an Iris-3B model or establish image quality.
Use a `/ml2` checkout for the old loader path tests, which enforce that model
caches live under `/ml2`.

The total `--steps` budget is part of the shared recipe/checkpoint signature.
Resume into the directory containing the same checkpoint and matching history,
or use a fresh output directory to branch from an earlier checkpoint. If the
final export was interrupted after saving the completed `training.pt`, resume
that checkpoint into a fresh directory to regenerate the adapter without
optimizer updates.

For fresh Joint2 fits, Export v2 uses the frozen RGB velocity pairs before
writing `response-adapter.pt`. Keep `response-adapter.pt.export-v2.json`
alongside it. The reader checks the delivered bytes against this receipt.
`training.pt` retains the original parameters and optimizer state. A
terminal recovery repeats only the delivery step, and an older untagged
checkpoint keeps its original export behavior.

Keep the budget unchanged on resume; use `--stop-after` for an earlier checkpoint within
that budget. Fresh runs default to stock Unified v20. The public `bispf` and `bispf_optimized` presets remain explicit options.
Shared balanced sampling, independent D/G row/noise streams, optimizer state,
critic penalty, particle prior and actual participating bank are restored by the
shared checkpoint API. Old gmix checkpoints cannot silently resume this objective.

## Native response training

Full Iris/Qwen model loading, GPU memory fit, convergence and quality remain
unmeasured. Device admission belongs to the training coordinator. No GPU job,
service or active source checkout was changed for this proposal.

After the coordinator stages the pinned model snapshots and admits a device:

```bash
iris-slider-train --checkpoint /ml2/models/iris-3b \
  --text-dir /ml2/models/Qwen3-VL-4B-Instruct \
  --cache-dir /ml2/iris-sliders/cache --device cuda:DEVICE --text-device cpu \
  --height 512 --width 512 --batch 2 --steps 1600 \
  --outdir /ml2/iris-sliders/engine
```

Local official snapshots are the default. `--allow-hub` explicitly permits pinned
snapshot downloads. The loader validates the Iris config/weight hashes and every
load-relevant Qwen file before allocating the model. Weight-only download size is
20,825,832,024 bytes; no memory-fit claim follows from that size.

Prompt JSON contains at least two `neutral`/`positive` rows plus optional identical
prompt `controls`; see [the example](configs/iris/prompts-warm-light.json).
The collector runs the native neutral FlowDPMSolver trajectory, retaining only
selected x/t states. Shared `IrisResponseAdapter.prepare` evaluates frozen positive
and neutral teachers at those same states. Full text-layer embeddings, masks, null
conditioning, times and native fields are bound in the shared checkpoint signature.
The runtime computes null text through the pinned encoder instead of trusting its
unchecked external null-embedding cache.

The student uses neutral text, with its adapter active on the conditional branch
only. CFG uses the native strict open interval `0 < t/1000 < 1`, and the null branch
stays at adapter strength zero. Targets are unipolar positive-prompt velocities;
negative strengths are rejected. Global `image_condition_features` and its collision
gate cover the complete response dataset before game construction.

`particle_sliders.field_critic.FieldCritic` is the shared spatial raw-logit critic,
extracted from the historical campaign without changing its math. The shared GAN compares
Gaussian response noise against noise plus `(student - target) / response_scale`,
with the public adversarial objectives, critic penalty and prior regularizer.
The old sketch, isotropic calibration and FormulationGame do not run on this path.

In the default native engine profile, the optional `--critic hndl` arm calls the shared
`HNDLConditionalReadoutCritic` and released HNDL 0.8.2 resolver/builder. Only that
critic flattens native responses; the public PG penalty keeps the RGB field.
Its source, resolved plan and HNDL sources bind the checkpoint. Changing critic
requires a fresh cohort. Missing/wrong optional dependencies fail before native
runtime allocation. The spatial field critic is the default.

```bash
python -m pip install '.[hndl]'
iris-slider-train --dummy --steps 5 --critic hndl --outdir outputs/iris-hndl
iris-slider-response --dummy --adapter outputs/iris-hndl/response-adapter.pt \
  --out outputs/iris-hndl/velocity.pt
```

`--diversity-report` uses the product's vendored observer bridge in the
default distribution. Install the `diagnostics` extra in that environment to
use the pinned HyperGAN implementation. The report describes within-condition
response variation at a fixed timestep.

## Exports and inference limits

`training.pt` is the strict resumable shared checkpoint. `response-adapter.pt`
contains only the shared export (actual hooked adapter parameters and the same
128x4 particle bank), fixed configuration and signature. Exported weights are the
last shared update, with no product-specific EMA added. `train.jsonl` logs actual
GAN metrics, and `run.json` records the exact resolved recipe and source signature.

`iris-slider-response` rebuilds the bound native contexts and loads the export
through `ConditionalParticleGAN.load_export_state_dict`, then returns a native RGB
velocity tensor for one bound row. It is a response evaluation, not an image.
It requires the same runtime, native source, base, conditioning and recipe.

**Native FlowDPMSolver image rendering of these new GAN exports is unqualified.**
`iris-slider-infer` rejects `.pt` exports before model allocation. The shared image
binding also rejects Iris trajectory rendering; no unrelated sampler is used to
make a claimed image-generation result. Pretrained-model sampling and held-out
quality checks require a separate coordinator-approved qualification.

The archived `iris-native-routed-particle-v3` safetensors format remains available
to `iris-slider-infer` for historical use with matching source pins. Earlier core
pins are rejected; retain the original pinned source/environment for those artifacts.

On that native render command, add `--step-gains` with a JSON array containing
one gain per solver interval. For example, `--steps 4 --strength 0.5 --step-gains
'[1.5, 1.5, 0.5, 0.5]'` illustrates the input format. Keep each effective
strength within `[0, 1]`. The image sidecar records the native shifted sigma
grid and applied strengths. Constant-gain parity is verified with the official
solver on CPU.

On the archived Golden Hour RAW128 profile, early-heavy strength raised the
four-case mean finished-image gain from +0.00509 to +0.00755 at the same
nominal strength of 0.5. It improved all four cases. All twelve new images
passed independent integrity. This profile uses the RAW128 checkpoint with the
adapter on the positive branch of native CFG3, 1024-pixel images, and the
100-step second-order FlowDPMSolver. The evidence includes the native sigma
grid and exact gains for that replay.
[Per-case evidence](evidence/golden-hour-raw128-scheduled-strength.json)

### Calibrated activation gating

Supply an explicit calibrated plan and a wheel built from core commit
`b1f780decc516808cfd3019d5e5b674457161f86`. Iris verifies the shared module
bytes while the strict installed core continues to own checkpoint loading.
[Shared steering implementation](https://github.com/HyperGAN/particle-sliders/pull/269)

```bash
iris-slider-infer --adapter "$RAW_ADAPTER" --prompt "$PROMPT" \
  --strength "$CALIBRATED_STRENGTH" --gate-plan "$GATE_PLAN_JSON" \
  --steering-wheel "$CORE_STEERING_WHEEL" --out "$OUTPUT_PNG"
```

The plan records `method`, `parameter`, and the `calibration_sha256` of
the record that produced those settings. For CFP, provide the fitted unit
`direction` in Iris solver-channel space and the calibrated threshold as
`parameter`. For CLABS, provide the same type of direction, the calibrated
bias, an explicit integer `seed`, and the `clabs` fields `mean`, `std`,
`epsilon`, `setpoint`, `proportional_gain`, `integral_gain` and `beta`.
The matched `random` control uses a rate and seed. All settings come from
the caller's calibration record. Select one of `--gate-plan` and
`--step-gains`. The gate accepts a source-matched native safetensors export
whose metadata declares RAW weights and disabled EMA.

Iris projects the FP32 spatial channel means of the noisy image entering the
native denoiser before the adapter edit. The solver duplicates this state
for CFG, so one decision controls the existing adapter scope for the whole
native interval. Iris uses the shared CFP or CLABS allocation equations with
its own routed adapter as the intervention. The sidecar records the
calibration digest, native sigma grid, projections, probabilities, decisions
and realized sigma-weighted strength. Replay the decisions with
`--step-gains` using each effective strength divided by the original nominal
strength.

Fit the direction on separate matched positive and neutral Iris trajectories
at the same solver coordinates and conditioning protocol. Calibrate the
budget with the adapter active on a separate split and compare with matched
OFF and constant-strength outputs on held-out cases using the intended-effect
score. Assess catastrophic output failures independently.

On four held-out Golden Hour RAW128 cases, CFP averaged +0.00510553 over
OFF and +0.00405687 over its constant control. CLABS averaged +0.00513827
over OFF and +0.00440889 over its constant control, with three wins and one
tie. All four matched comparisons for each gate passed independent image
integrity checks. The random timing comparison has incomplete integrity
coverage. The [per-case evidence](docs/golden-hour-raw128-adaptive-strength.json)
records the fitted plans, calibration, native sigma grid, realized strengths,
and image hashes.

The pinned CUDA source identifies FP32 as the scalar multiplication precision
for this captured runtime. All eight CFP and CLABS controls use the nearest
representable FP32 constant on their native sigma grid. Two match the gated
scalar dose exactly. The largest absolute dose difference is 9.67e-9.
[Pinned CUDA multiplication](https://github.com/pytorch/pytorch/blob/70d99e998b4955e0049d13a98d77ae1b14db1f45/aten/src/ATen/native/cuda/BinaryMulKernel.cu#L33-L39) · [Shared exact-dose check](https://github.com/HyperGAN/particle-sliders/commit/07dbd331c3a548709949032c01ce19e7c64a2520)

#### Replay the measured Golden Hour RAW128 CLABS profile

Use the archived ParticleGAN 0.10.1 RAW128 response runtime and the frozen
conditioning named in the per-case evidence. The captured sampler uses
1024 × 1024 FP32 RGB, 100 second-order FlowDPMSolver intervals with shift 4,
and BF16 denoiser autocast. It applies the resolved adapter strength to the
positive prediction at CFG 3 and uses strength zero for the separate negative
prediction. The public `iris-slider-infer` example uses the joint CFG forward
and the source-matched safetensors format.

The recorded nominal strength is 0.5. Active calibration selected CLABS
bias `-0.12136021007487631` at 201 of 400 firings. The per-case evidence
includes the fitted direction, feedback parameters, calibration digest,
checkpoint digest, native noise seeds, and exact decimal gate seeds. Parse
the gate seed as an integer to preserve all 64 bits.
[Measured plan and per-case evidence](docs/golden-hour-raw128-adaptive-strength.json)

With the original local capture available, set `IRIS_CAPTURED_CAMPAIGN` to its
campaign directory, `IRIS_CAPTURED_REPLAY` to the captured replay directory
containing `captured_replay.py`, and `NEW_REPLAY_DIR` to an unused output
directory. The captured command prepares the registered CLABS case with its
original plan.

```bash
CUDA_VISIBLE_DEVICES='' HIP_VISIBLE_DEVICES='' \
  PYTHONPATH="$IRIS_CAPTURED_CAMPAIGN:$IRIS_CAPTURED_CAMPAIGN/pg0101-rollout-v1/site:$IRIS_CAPTURED_CAMPAIGN/pg0101-rollout-v1/stock-core-src" \
  "$IRIS_CAPTURED_CAMPAIGN/iris-env/bin/python" -B "$IRIS_CAPTURED_REPLAY/captured_replay.py" \
  --stage "$NEW_REPLAY_DIR" --method clabs --case case0 --arm gated
```

Preparation checks the archived plan, gate decisions, and dose before writing
`prepared-replay.json` with the original guardian command and environment.
The guarded replay verifies the native pre-edit trace and PNG hash. Use
`--arm constant` with a separate output directory to replay that case’s
recorded comparison.

The separate fixed early-heavy study used the full integrated dose of
constant strength 0.5.
[Shared calibration and controls](https://github.com/HyperGAN/particle-sliders/blob/b1f780decc516808cfd3019d5e5b674457161f86/docs/strength-schedules.md)

The archived trainer is restricted to `iris-slider-train-legacy --allow-legacy --dummy`,
or `legacy_train.train(TinyRuntime(), ..., allow_legacy=True, dummy=True)` on CPU.
All archived raw resume and real-model training requests fail before checkpoint
reads or model allocation/mutation. The fixture writes RAW `adapter.safetensors`
and `run.json`, marks `resume_supported=false`, and writes no `training.pt`.
Use the default ParticleGAN trainer for supported training/resume.
See [FORMULATION.md](FORMULATION.md) for the archived formulation.

Adapter setup closes its hooks if a device transfer, later registration, or
inference initialization fails. A clean retry can reuse the same native runtime;
unrelated pre-existing hooks are preserved. This repair changes the source-bound
checkpoint identity: new qualification uses a new cohort, with no automatic
rebind of historical checkpoints or active training sources.

Source: Apache-2.0. Native Iris/Qwen: Apache-2.0. Shared core/ParticleGAN: MIT.

Learning-rate controls and preserved defaults: [LEARNING-RATES.md](LEARNING-RATES.md).

Earlier training environments, packaging checks and public qualification evidence remain available in the [archived source](https://github.com/HyperGAN/iris-particle-sliders/tree/7236ede009983b9fdbe020c5eed7c65a466ba408).

## Merge Iris sliders

Install the `merge` extra and run

```sh
particle-slider-merge --model iris --slider warm.safetensors 0.8 --slider cool.safetensors -0.3 --out mixed.safetensors
iris-slider-infer --adapter mixed.safetensors --strength 0.75 --prompt "a room" --out /ml2/renders/room.png
```

Archived native v3 adapters keep independent routers and clouds. The merged adapter uses the original [0, 1] global strength. For inference-v2 RAW inputs, use the same merge command with the two .pt files, then use `particle_slider_merging.task.open_merged_inference` with `operation="response"` to evaluate the saved native velocity adapter.
