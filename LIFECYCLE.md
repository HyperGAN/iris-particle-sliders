# Iris common lifecycle

Fresh paired fits use shared core 0.18.0, ParticleGAN 0.18.0 and `particle-joint2-r16-v1`.
The routed `native-engine-v1` profile and the separate HNDL wheel also use core 0.18.0 and ParticleGAN 0.18.0.
Use the [separate HNDL build](HYPERGAN-HNDL.md) for the optional network profile.
Use the [archived lifecycle](https://github.com/HyperGAN/iris-particle-sliders/blob/7236ede009983b9fdbe020c5eed7c65a466ba408/LIFECYCLE.md) to reproduce earlier cohorts.

This derivative registers backend `iris` for `particle_sliders.lifecycle`.
The core owns preparation dispatch, updates, checkpoints, export,
evaluation and cleanup. The product factory owns native loading/conditioning,
geometry and sampler differences. This is a new source cohort; keep original
pinned runs and receipts with their original loaders.

Current and future ParticleGAN sessions disable EMA with `ema_decay=None`.
Training, evaluation, export and inference use RAW weights; do not add EMA
averaging, comparisons or selection. Historical EMA artifacts retain their
original loaders and provenance.

```python
from particle_sliders.lifecycle import SessionConfig, open_session
config = SessionConfig('iris', 'new-iris-cpu-v1', dummy=True, steps=4,
    height=16, width=16, trajectory_steps=4, records_per_pair=2, ema_decay=None,
    rows=[dict(neutral='a red cup', positive='a shiny red cup'),
          dict(neutral='a blue bowl', positive='a shiny blue bowl')])
with open_session(config) as session:
    session.train(stop_after=2)
    session.checkpoint('new-run/training.pt')
with open_session(config, resume='new-run/training.pt') as session:
    session.train()
    session.export('new-run/adapter.pt', selection='raw')
```

Strengths remain [0,1]; reference-image conditioning is unsupported.
Iris PG image rendering fails closed until native FlowDPMSolver parity;
`evaluate` returns native RGB velocity, not an image. Local native options are
`checkpoint`, `text_dir`, `cache_dir`, `device`, `text_device`; downloads remain disabled.
The base loader supports `base_precision='float32'` only; its CUDA autocast
does not change base storage precision. Adapters and routed particles stay FP32.
The model device may be CPU or CUDA; the common factory requires `text_device='cpu'`
until shared RNG collection covers that separate option. The original product
CLI remains available with its original device contract on its original pins.
The tiny fixture requires both devices to be `cpu` and rejects native model paths.
Native `cache_dir` defaults to
`/ml2/iris-particle-sliders/cache`, matching the original product CLI, and must
remain under `/ml2`. Explicit checkpoint/text paths must be local directories.
These options are checked before the runtime factory is invoked.

Write `config.as_dict()` as JSON to use `particle-slider capabilities`,
`particle-slider train`, `particle-slider evaluate` and `particle-slider render`.
Run `particle-slider --help` for the common arguments. Use a fresh output
directory for each CLI continuation to preserve old metrics and receipts.
Training packets and inference artifacts have different versioned schemas;
exports cannot resume training. New source pins require a new cohort or a
reviewed explicit migration.

The core sdist includes IMAGE-LIFECYCLE.md with the public factory, capability,
packet and error contracts. Backend dependencies stay isolated: Qwen and Fibo
use different Diffusers Git revisions and are not a joint environment promise.
Use CPU thread limits and offline mode for these fixtures. They do not qualify
pretrained behavior, GPU memory, convergence or image quality.

The original `iris-slider-train`/`iris-slider-response` commands retain their
product packet schemas and loaders. Use `particle-slider` for common session
packets and RAW-only exports; neither entrypoint silently converts the other's
packets. The [archived derivative audit](https://github.com/HyperGAN/iris-particle-sliders/tree/9fea40c6a942c4f3fc686486df9a7133da43f6d7/evidence/derivative-audit)
records validation for the original PR1 cohort. See
[INTEGRATION-AUDIT.md](INTEGRATION-AUDIT.md) for its integration inventory and deferred checks.

## Native-only velocity inference (v2)

`session.export_inference` creates a distinct v2 artifact with the selected
adapter/particle tensors and verified native source/model/architecture identity.
It omits training configuration, rows, teachers, critics and optimizers. Neither
v1 exports nor historical product packets are promoted to v2 implicitly.

```python
from particle_sliders.inference import open_inference

with open_session(config) as session:
    session.train()
    session.export_inference('new-run/native-raw.pt', selection='raw')

# Later, without the training rows or teacher cache:
with open_inference('new-run/native-raw.pt', operation='response') as inference:
    velocity = inference.response(prompt='a red cup', height=16, width=16,
                                  timestep=500, cfg_scale=3., strength=.5, seed=7)
    assert inference.selection == 'raw'
```

The example continues the tiny fixture above. For native weights pass only local
runtime `options`: `checkpoint`, `text_dir`, `cache_dir`, `device`, `text_device`,
`base_precision`. The artifact fixes the tiny/native architecture and synthetic
base seed; runtime options cannot override these. Defaults are 16x16 for tiny
and 512x512 for native; empty prompt means native empty-text conditioning.
`timestep` is an explicit native coordinate in [0,1000]. `cfg_scale` is [0,20].
Each response uses seeded Gaussian RGB input at that coordinate and returns raw
velocity, not an image or a denoised sample. The conditional adapter and frozen
null branch retain the training CFG policy, including open interval endpoints.

The registered `particle_sliders.inference_backends` factory constructs only
the native runtime, hooks, routed bank and response adapter. It never falls back
to training preparation. Use `particle-slider infer --mode response` with local
runtime/request JSON for the same operation. Render refuses before allocation.

Training preflight checks staged precision and rejects ignored native requests.
The pure update hook checks frozen-base/FP32/parameter ownership before PG updates;
rejection preserves the session. `native_cleanup` restores borrowed modes,
gradient flags and checkpoint settings as hooks are removed. The native
observation context restores registered model buffers and the prompt cache;
core restores adapter state, modes and RNG. No pretrained parameter copy is made.

See `CORE081-ADOPTION.md` for canonical hashes, adoption scope and remaining gates.
