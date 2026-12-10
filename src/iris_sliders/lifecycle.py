"""Iris factory for the common image lifecycle; response-only until solver parity."""
import torch
from particle_sliders.lifecycle import Backend, Binding

from .cleanup import native_cleanup, run_cleanup
from .native import (CAPABILITIES, INFERENCE_BACKEND, PROTOCOL, RUNTIME_KEYS, admitted,
                     load_runtime, model_identity, observation, validate_runtime)

_TRAIN = {'rows', 'steps', 'seed', 'batch', 'height', 'width', 'trajectory_steps',
          'records_per_pair', 'teacher_cfg', 'preset', 'response_scale', 'sigma',
          'critic_hidden', 'critic', 'network_profile', 'lr', 'd_lr_mult', 'prior_lr_mult'}
_RUNTIME = RUNTIME_KEYS


def validate(options):
    from .train import configuration
    if set(options) - (_TRAIN | _RUNTIME | {'dummy', 'base_precision', 'ema_decay'}):
        raise ValueError('unknown Iris session option')
    validate_runtime(options)
    if any(type(options.get(key, 512)) is not int for key in ('height', 'width')):
        raise ValueError('Iris height and width must be integers')
    config = configuration(**{key: value for key, value in options.items() if key in _TRAIN})
    from .runtime import validate_shape
    validate_shape(config['height'], config['width'])


def prepare(options, *, runtime=None, construction=None):
    # Direct staged callers receive the same allocation-free gates as Backend.open.
    validate(options)
    from .train import configuration, build_game
    config = configuration(**{key: value for key, value in options.items() if key in _TRAIN})
    if runtime is None:
        runtime = load_runtime(options, config['seed'])
    if any(parameter.is_floating_point() and parameter.dtype != torch.float32
           for parameter in runtime.model.parameters()):
        raise ValueError('the staged Iris base must use float32 weights')
    restore = native_cleanup(runtime.model)
    game = None
    try:
        kwargs = (dict(saved_initialization=construction.receipt, cohort_id=construction.config["cohort"])
                  if construction is not None else {})
        game = build_game(runtime, config, **kwargs)
        spec = INFERENCE_BACKEND.specification(
            game.backend, model_identity=model_identity(runtime),
            protocol=PROTOCOL,
            configuration=dict(dummy=options.get('dummy', False), seed=config['seed'],
                               **({'network_profile': config['network_profile']} if 'network_profile' in config else {})))
    except BaseException as error:
        run_cleanup(([game.backend.adapter.close] if game is not None else []) + [restore], primary=error)
        raise
    def close():
        run_cleanup([game.backend.adapter.close, restore])
    def before_update(request):
        return admitted(game.backend) and game.prior.z is game.backend.particles
    return Binding(game, close, inference=spec, before_update=before_update,
                   observation=lambda: observation(runtime))


def preflight(options, request, staged):
    if request['native']:
        raise ValueError('Iris training sessions evaluate bound rows; use native inference for new prompts')
    if set(staged) - {'runtime', 'construction'}:
        raise ValueError('unknown Iris staged runtime argument')
    runtime = staged.get('runtime')
    if runtime is not None and any(p.dtype != torch.float32 for p in runtime.model.parameters()):
        raise ValueError('the staged Iris base must use float32 weights')


class IrisBackend(Backend):
    def open(self, config, *, operation='train', construction=None, **kwargs):
        from .train import PAIRED, PAIRED_PROFILES, fresh_profile
        profile = fresh_profile(config.options.get("network_profile"))
        if profile in PAIRED_PROFILES:
            if profile == PAIRED:
                from particle_sliders.joint2_attachment import NativeConstruction
            else:
                from particle_sliders.anima_v2_attachment import NativeConstruction
            if construction is None and operation == 'resume':
                raise ValueError("Use open_training with the original FULL for a paired resume")
            construction = construction or NativeConstruction(config.as_dict(), None)
        return super().open(config, operation=operation, construction=construction, **kwargs)

    def open_training(self, config, *, resume=None, **staged):
        from .train import PAIRED, PAIRED_PROFILES, fresh_profile
        profile = fresh_profile(config.options.get("network_profile"))
        if profile in PAIRED_PROFILES:
            if profile == PAIRED:
                from particle_sliders.joint2_attachment import open_native_training
            else:
                from particle_sliders.anima_v2_attachment import open_native_training
            return open_native_training(self, config, resume=resume, **staged)
        from particle_sliders.lifecycle import open_session
        return open_session(config, resume=resume, **staged)


BACKEND = IrisBackend('iris', CAPABILITIES, prepare, validate, preflight=preflight)
