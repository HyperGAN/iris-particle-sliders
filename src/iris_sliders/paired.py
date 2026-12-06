"""Cycle28 attention and the paired-form objective on Iris native RGB velocities."""

import torch
from iris3b.models.blocks.single_stream import SingleStreamBlock
from iris3b.nn.attention import JointAttention, SelfAttention

from particle_sliders import anima_v2
from particle_sliders.anima_v2_attachment import Cycle28AttentionAdapter, ProjectionSlice
from particle_sliders.anima_v2_game import AnimaV2Game
from .image_bindings import ImageResponseAdapter, IrisResponseAdapter


def trunk_projections(model):
    """Follow Iris' own MHA/GQA layouts for image, text, and single-stream slots."""
    for name, layer in model.named_modules():
        if isinstance(layer, JointAttention):
            streams = (("_x", "proj_x"), ("_y", "proj_y"))
        elif isinstance(layer, SingleStreamBlock):
            streams = (("", "attn_proj"),)
        elif isinstance(layer, SelfAttention):
            streams = (("", "proj"),)
        else:
            continue
        for suffix, output_name in streams:
            fused = getattr(layer, "qkv" + suffix)
            if fused is None:
                for role in "qkv":
                    attr = role + "_proj" + suffix
                    yield ProjectionSlice(name + "." + attr, getattr(layer, attr))
            else:
                width = fused.out_features // 3
                if width * 3 != fused.out_features:
                    raise ValueError("Iris fused attention must pack three equal-width projections")
                for index, role in enumerate("qkv"):
                    yield ProjectionSlice(f"{name}.qkv{suffix}.{role}", fused,
                                          output_start=index*width, output_stop=(index+1)*width)
            output = getattr(layer, output_name)
            if output is not None:  # Terminal text stream may have no output projection.
                yield ProjectionSlice(name + "." + output_name, output)


class PairedIrisResponse(IrisResponseAdapter):
    def __init__(self, runtime, adapter, identity):
        self.runtime, self.adapter = runtime, adapter
        ImageResponseAdapter.__init__(self, "iris", runtime.model, adapter, model_identity=identity)

    def metadata(self):
        return dict(super().metadata(), formulation=anima_v2.PROFILE,
                    conditioning_features="frozen target and neutral native RGB",
                    target_names=list(self.adapter.names), geometry=anima_v2.geometry(),
                    fresh_initialization=getattr(self, "fresh_initialization", None))


def build(runtime, response_rows, config, identity, saved_initialization, cohort_id):
    adapter = Cycle28AttentionAdapter(runtime.model, trunk_projections(runtime.model)).to(runtime.device)
    try:
        backend = PairedIrisResponse(runtime, adapter, identity)
        prepared = [backend.prepare(row) for row in response_rows]
        critic = anima_v2.PairedFormCritic(prepared[0].target.shape[1]).to(runtime.device)
        if saved_initialization is None:
            receipt = anima_v2.initialize_fresh(adapter, critic, particles=adapter.particles,
                                                seed=config["seed"], cohort_id=cohort_id,
                                                source_identity=identity)
        else:
            receipt = saved_initialization
        backend.fresh_initialization = receipt
        game = AnimaV2Game(backend, prepared, critic, particles=adapter.particles,
                           conditions=torch.cat([anima_v2.pair_condition(row.target, row.neutral)
                                                 for row in prepared]),
                           sigma=anima_v2.SIGMA, response_scale=anima_v2.RESPONSE_SCALE,
                           preset=anima_v2.PRESET, batch_size=config["batch"],
                           seed=config["seed"], total_steps=config["steps"],
                           recipe_overrides={k: config[k] for k in ("lr", "d_lr_mult", "prior_lr_mult")
                                             if k in config})
        game.initialization = receipt
        return game
    except BaseException:
        adapter.close()
        raise
