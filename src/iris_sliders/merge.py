"""Keep each Iris source's particle cloud, native router and attention-output projection."""
import json
from contextlib import contextmanager
from pathlib import Path

import torch
from safetensors import safe_open

from .card import card
from .checkpoint import read_metadata


def _inference_identity(packet):
    spec = packet["specification"]
    config = dict(spec["configuration"])
    if not config["dummy"]:
        # Only TinyRuntime uses the init seed to construct frozen base weights.
        config.pop("seed", None)
    return dict(spec, configuration=config)


def _cohort(path, _model):
    with Path(path).open("rb") as stream:
        if stream.read(2) == b"PK":
            from particle_slider_merging.native import raw_identity
            return raw_identity(path, {"iris"}, identity=_inference_identity)
    record = read_metadata(path)
    fixed = card()
    for key in ("model_id", "model_revision", "text_revision", "iris_commit", "core_commit"):
        if record.get(key) != fixed[key]:
            raise ValueError(f"Incompatible Iris {key}")
    from .adapters import RoutedProjection
    from .formulation import record as formulation_record
    from .legacy_train import restore_declared

    stamp, declared = restore_declared(record)
    if record["formulation"] != json.loads(json.dumps(formulation_record(stamp, declared))):
        raise ValueError("Iris slider formulation differs from its native stamp")
    # Source training LR and batch size can differ between independently trained sliders.
    formulation = dict(record["formulation"], declared={
        k: v for k, v in record["formulation"]["declared"].items() if k not in {"g_lr", "adv_batch"}
    })
    with safe_open(str(path), framework="pt") as f:
        keys = set(f.keys())
        if not record["targets"] or "particles" not in keys:
            raise ValueError("Iris particle cloud and targets required")
        shapes = {}
        for key in keys:
            tensor = f.get_tensor(key)
            if tensor.dtype != torch.float32 or not tensor.isfinite().all():
                raise ValueError(f"Invalid Iris adapter tensor {key}")
            shapes[key] = list(tensor.shape)
        expected = {"particles": [int(stamp.spec["parts"]), int(stamp.spec["particle_dim"])]}
        with torch.device("meta"):
            for i in range(len(record["targets"])):
                prefix = f"bank.layers.{i}."
                down = shapes.get(prefix + "down.weight", [])
                up = shapes.get(prefix + "up.weight", [])
                if len(down) != 2 or len(up) != 2 or min(*down, *up) < 1:
                    raise ValueError(f"Incomplete Iris projection {i}")
                base = torch.nn.Linear(down[1], up[0], bias=False)
                for name, tensor in RoutedProjection(base, stamp).state_dict().items():
                    expected[prefix + name] = list(tensor.shape)
        if shapes != expected:
            raise ValueError("Iris adapter tensors differ from the native projection schema")
    return {**{key: record[key] for key in ("base_sha256", "model_config_sha256", "protocol", "targets")},
            "formulation": formulation, "tensors": shapes, "dummy": bool(record.get("validation", {}).get("dummy"))}



def merge(request):
    from particle_slider_merging.union import write_union

    # One canonical identifier also permits merging an earlier result through either CLI alias.
    return write_union(dict(request, model="iris"), validate=_cohort)


@contextmanager
def native_sources(path):
    with safe_open(str(path), framework="pt") as handle:
        ordinary = "iris_sliders" in (handle.metadata() or {})
    if ordinary:
        yield ((path, 1.0),)
    else:
        from particle_slider_merging.union import open_union
        with open_union(path, model="iris") as sources:
            yield sources


def _open_inference(artifact, **kwargs):
    from particle_slider_merging.union import read_manifest
    if read_manifest(artifact, model="iris")["cohort"].get("backend") != "iris":
        raise ValueError("Render archived Iris particle unions with iris-slider-infer --adapter")
    from particle_slider_merging.image_projections import native_image_provider
    return native_image_provider("iris", {"iris"}, "qwen", identity=_inference_identity).open_inference(artifact, **kwargs)


merge.open_inference = _open_inference
