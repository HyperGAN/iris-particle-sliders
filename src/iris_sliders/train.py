"""Train native Iris response fields with the installed shared ParticleGAN API."""

import argparse
import hashlib
import importlib
import json
import math
from contextlib import nullcontext
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

import torch
from filelock import FileLock, Timeout
from particle_sliders.field_critic import FieldCritic, seed_initialization_rng
from particle_sliders.lifecycle import atomic_json, atomic_save, updates
from particle_sliders.engine import ConditionalParticleGAN, validate_engine_domain
from iris_sliders.image_bindings import IrisResponseAdapter, image_condition_features

from .adapters import new_particles
from .formulation import archived_stamp
from .card import IRIS_COMMIT, MODEL_REVISION, TEXT_REVISION, card
from .checkpoint import config_digest
from .runtime import validate_shape
from .teacher import collect_response_rows, load_prompts

TRAINING_SCHEMA = "iris-conditional-engine-training-v1"
EXPORT_SCHEMA = "iris-conditional-engine-response-v1"


# Fresh paired fits train the joint2 winner; archived anima-2b-v2 (cycle28) runs still resume.
PAIRED = "particle-joint2-r16-v1"
ARCHIVED_PAIRED = "anima-2b-v2"
PAIRED_PROFILES = (PAIRED, ARCHIVED_PAIRED)
PAIRED_PG_RELEASES = ("0.16.2", "0.17.0", "0.18.0", "0.18.1")
JOINT2_PG_RELEASE = "0.18.1"
PAIRED_CRITICS = {PAIRED: "joint2", ARCHIVED_PAIRED: "paired-form"}
STOCK_PRESET = "unified_v20"


def fresh_profile(network_profile=None):
    from .profiles import default_profile, select_profile
    release = version("particlegan")
    if network_profile is None and release in PAIRED_PG_RELEASES and default_profile() == "native-engine-v1":
        # ParticleGAN 0.16.2 predates joint2; it keeps its recorded anima-2b-v2 default.
        network_profile = PAIRED if release == JOINT2_PG_RELEASE else ARCHIVED_PAIRED
    if network_profile in PAIRED_PROFILES:
        supported = (JOINT2_PG_RELEASE,) if network_profile == PAIRED else PAIRED_PG_RELEASES
        if default_profile() != "native-engine-v1" or release not in supported:
            raise ValueError(f"Iris {network_profile} requires the stable native product and a supported ParticleGAN release")
        return network_profile
    return select_profile(network_profile)


def training_card(network_profile=None):
    from .profiles import verify_runtime
    selected = fresh_profile(network_profile)
    if selected in PAIRED_PROFILES:
        from particle_sliders.paired_profiles import paired_profile
        return dict(product="iris", format=EXPORT_SCHEMA, model_revision=MODEL_REVISION,
                    particlegan=version("particlegan"), geometry=paired_profile(selected).geometry(),
                    response="native RGB pixel velocity", checkpoints="FULL and RAW")
    profile = verify_runtime()
    result = {**card(), "format": EXPORT_SCHEMA, "core_commit": profile['core_commit'],
              "shared_core_version": version('particle-sliders-core'),
              "particlegan": version('particlegan'),
              "trainer": "particle_sliders.engine.ConditionalParticleGAN",
              "protocol": {"response": "native RGB velocity [1,3,H,W]",
                           "student_conditioning": "neutral", "cfg_adapter_branch": "conditional_only",
                           "objective": "g_adv+public_prior;d_adv+public_penalty",
                           "rendering": "unqualified; raw response evaluation only"}}
    if selected != 'native-engine-v1':
        from iris_sliders_hndl import verified_profile
        result['network_profile'] = verified_profile()[1]
    return result


def configuration(
    rows,
    *,
    steps=1600,
    seed=7,
    batch=2,
    height=512,
    width=512,
    trajectory_steps=100,
    records_per_pair=2,
    teacher_cfg=3.0,
    preset=STOCK_PRESET,
    response_scale=1.0,
    sigma=None,
    critic_hidden=None,
    critic=None,
    network_profile=None,
    lr=None,
    d_lr_mult=None,
    prior_lr_mult=None,
):
    """The total update budget and all data/architecture choices bind resume."""
    from .learning_rates import recipe_overrides
    rates = recipe_overrides(lr=lr, d_lr_mult=d_lr_mult, prior_lr_mult=prior_lr_mult)
    from .profiles import verify_runtime
    network_profile = fresh_profile(network_profile)
    paired = network_profile in PAIRED_PROFILES
    sigma = (.15 if paired else 1.) if sigma is None else sigma
    critic_hidden = (128 if paired else 16) if critic_hidden is None else critic_hidden
    critic = (PAIRED_CRITICS[network_profile] if paired else "field") if critic is None else critic
    if paired:
        if (sigma, response_scale, critic_hidden, critic, preset) != (
                .15, 1., 128, PAIRED_CRITICS[network_profile], STOCK_PRESET):
            raise ValueError("Iris paired profile requires its recorded sigma/scale, critic and recipe")
    else:
        verify_runtime()
    if network_profile == "hypergan-hndl-engine-v1":
        from iris_sliders_hndl import verified_profile
        verified_profile()
        if critic != "field":
            raise ValueError("hypergan-hndl-engine-v1 uses the shared HNDL spatial field critic")
    if not paired and critic not in ("field", "hndl"):
        raise ValueError("critic must be field or hndl; a changed critic requires a fresh cohort")
    if critic == "hndl":
        try:
            actual_hndl = version("hndl")
            importlib.import_module("hndl")
        except ImportError as exc:
            raise ImportError("install iris-particle-sliders[hndl] before selecting --critic hndl") from exc
        if actual_hndl != "0.8.2":
            raise RuntimeError("the qualified optional HNDL critic requires hndl==0.8.2")
    if type(critic_hidden) is not int or not 1 <= critic_hidden <= 1024:
        raise ValueError("critic_hidden must be an integer in [1,1024]")
    if (
        not isinstance(rows, list)
        or len(rows) < 2
        or any(
            not isinstance(row, dict)
            or not all(isinstance(row.get(key), str) and row[key].strip() for key in ("neutral", "positive"))
            for row in rows
        )
    ):
        raise ValueError("at least two valid paired prompt rows are required")
    if not math.isfinite(teacher_cfg) or not 0 <= teacher_cfg <= 20:
        raise ValueError("teacher CFG must be finite and in [0,20]")
    if (
        type(trajectory_steps) is not int
        or trajectory_steps < 1
        or type(records_per_pair) is not int
        or not 1 <= records_per_pair <= trajectory_steps
    ):
        raise ValueError("records_per_pair must be in [1,trajectory_steps]")
    if height * width > 1048576:
        raise ValueError("this Iris release is limited to one megapixel")
    # Reject the wrong PG release/domain before any native model forward.
    validate_engine_domain((1, 3, height, width), response_domain="continuous_field")
    if type(steps) is not int or steps < 1 or type(batch) is not int or not 2 <= batch <= 512:
        raise ValueError("positive total steps and a batch in [2,512] are required")
    if type(seed) is not int or not 0 <= seed < 2**63 - 100:
        raise ValueError("invalid seed")
    if preset not in (STOCK_PRESET, "bispf", "bispf_optimized"):
        raise ValueError("choose the stock ParticleGAN recipe or an explicit BISPF preset")
    if any(not math.isfinite(v) or v <= 0 for v in (response_scale, sigma)):
        raise ValueError("response_scale and sigma must be finite and positive")
    result = {
        "rows": json.loads(json.dumps(rows)),
        "steps": steps,
        "seed": seed,
        "batch": batch,
        "height": height,
        "width": width,
        "trajectory_steps": trajectory_steps,
        "records_per_pair": records_per_pair,
        "teacher_cfg": teacher_cfg,
        "preset": preset,
        "response_scale": float(response_scale),
        "sigma": float(sigma),
        "critic_hidden": critic_hidden,
        "critic": critic,
    }
    result.update(rates)
    if network_profile != "native-engine-v1":
        result["network_profile"] = network_profile
    return result


def build_game(runtime, config, *, saved_initialization=None, cohort_id=None):
    """Bind the actual hooked bank once; shared core owns every GAN update."""
    from .profiles import verify_runtime
    profile = fresh_profile(config.get('network_profile', 'native-engine-v1'))
    if profile not in PAIRED_PROFILES:
        verify_runtime()
    runtime.device = next(runtime.model.parameters()).device
    devices = [runtime.device.index or 0] if runtime.device.type == "cuda" else []
    bank = None
    try:
        with torch.random.fork_rng(devices=devices):
            seed_initialization_rng(config["seed"], devices)
            response_rows = collect_response_rows(
                runtime,
                config["rows"],
                seed=config["seed"],
                height=config["height"],
                width=config["width"],
                trajectory_steps=config["trajectory_steps"],
                records_per_pair=config["records_per_pair"],
                cfg_scale=config["teacher_cfg"],
            )
            identity = {
                "iris_commit": IRIS_COMMIT,
                "model_revision": MODEL_REVISION,
                "text_revision": TEXT_REVISION,
                "base_sha256": runtime.base_sha256,
                "model_config_sha256": config_digest(runtime.raw["model"]),
            }
            if profile in PAIRED_PROFILES:
                from .paired import build
                return build(runtime, response_rows, config, identity, saved_initialization,
                             profile if cohort_id is None else cohort_id, formulation=profile)
            # Retain the existing routed architecture only. Its historical
            # FormulationGame, sketches and normalization never execute here.
            stamp = archived_stamp()
            from .profiles import adapter_bank
            bank = adapter_bank(runtime.model, stamp, profile)
            bank.to(runtime.device)
            particles = new_particles(stamp, runtime.device)
            backend = IrisResponseAdapter(runtime, bank, particles, model_identity=identity)
            prepared = [backend.prepare(row) for row in response_rows]
            conditions = image_condition_features(prepared)
            if profile == "hypergan-hndl-engine-v1":
                from iris_sliders_hndl import spatial_critic
                critic = spatial_critic(prepared[0].target.shape[1], conditions.shape[1],
                                        tuple(prepared[0].target.shape[2:]), config["critic_hidden"]).to(runtime.device)
            elif config["critic"] == "hndl":
                from particle_sliders.hndl_critic import HNDLConditionalReadoutCritic

                critic = HNDLConditionalReadoutCritic(
                    prepared[0].target.numel(), conditions.shape[1], hidden=config["critic_hidden"]
                ).to(runtime.device)
            else:
                critic = FieldCritic(
                    prepared[0].target.shape[1], conditions.shape[1], width=config["critic_hidden"]
                ).to(runtime.device)
            return ConditionalParticleGAN(
                backend,
                prepared,
                critic,
                conditions=conditions,
                particles=particles,
                response_domain="continuous_field",
                response_scale=config["response_scale"],
                sigma=config["sigma"],
                preset=config["preset"],
                total_steps=config["steps"],
                batch_size=config["batch"],
                seed=config["seed"],
                sampling="balanced",
                recipe_overrides={key: config[key] for key in ("lr", "d_lr_mult", "prior_lr_mult") if key in config},
            )
    except BaseException as error:
        from .cleanup import run_cleanup
        run_cleanup([bank.close] if bank is not None else [], primary=error)
        raise


def load_packet(path, *, schema):
    packet = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(packet, dict) or packet.get("schema") != schema:
        raise ValueError(
            "unsupported Iris checkpoint schema; legacy gmix checkpoints require the legacy trainer"
        )
    config = packet.get("config")
    if not isinstance(config, dict) or configuration(**({"network_profile": "native-engine-v1"} | config)) != config:
        raise ValueError("invalid Iris checkpoint configuration")
    if "export_policy" in packet:
        from particle_sliders.export_v2 import EXPORT_V2, verify_receipt
        if packet["export_policy"] != EXPORT_V2 or config.get("network_profile") != PAIRED:
            raise ValueError("invalid Iris export policy")
        if schema == EXPORT_SCHEMA:
            verify_receipt(path)
    return packet


def preflight(config, *, resume=None, stop_after=None, dummy=False):
    stop = config["steps"] if stop_after is None else stop_after
    if type(stop) is not int or not 1 <= stop <= config["steps"]:
        raise ValueError("stop_after must be in [1,total steps]")
    packet = load_packet(resume, schema=TRAINING_SCHEMA) if resume else None
    if packet is not None:
        if packet["config"] != config or packet.get("dummy") != bool(dummy):
            raise ValueError("resume configuration differs; the original total step budget must be retained")
        completed = packet.get("game", {}).get("completed_steps")
        if type(completed) is not int or not (0 <= completed < stop or completed == stop == config["steps"]):
            raise ValueError("stop_after must exceed the completed checkpoint step")
    return stop, packet


def train(runtime, rows, outdir, *, resume=None, stop_after=None, dummy=False, **options):
    config = configuration(rows, **options)
    return _run(lambda: runtime, Path(outdir), config, resume, stop_after, dummy)


def _run(make_runtime, outdir, config, resume, stop_after, dummy):
    outdir.mkdir(parents=True, exist_ok=True)
    lock = FileLock(outdir / ".iris-training.lock")
    try:
        acquired = lock.acquire(timeout=0)
    except Timeout as exc:
        raise RuntimeError("Iris output directory is in use") from exc
    with acquired:
        stop, packet = preflight(config, resume=resume, stop_after=stop_after, dummy=dummy)
        _check_output(outdir, resume, packet)
        return _train_game(make_runtime(), outdir, config, stop, packet, dummy)


def _check_output(outdir, resume, packet):
    checkpoint = outdir / "training.pt"
    log = outdir / "train.jsonl"
    receipt = outdir / "run.json"
    if not any(path.exists() for path in (checkpoint, log, receipt, outdir / "response-adapter.pt")):
        return
    if resume is None:
        raise FileExistsError("Iris training output already exists; resume or use a new output directory")
    if packet["game"]["completed_steps"] == packet["config"]["steps"]:
        raise ValueError("recover terminal exports into a new output directory")
    if not checkpoint.is_file() or not log.is_file() or not receipt.is_file():
        raise ValueError("incomplete Iris output; resume the checkpoint in a new output directory")
    if not checkpoint.samefile(resume):
        with checkpoint.open("rb") as current, Path(resume).open("rb") as supplied:
            if hashlib.file_digest(current, "sha256").digest() != hashlib.file_digest(supplied, "sha256").digest():
                raise ValueError("destination training checkpoint differs from the supplied resume checkpoint")
    completed = packet["game"]["completed_steps"]
    summary = json.loads(receipt.read_text())
    previous = None
    with log.open() as stream:
        for line in stream:
            step = json.loads(line)["step"]
            if type(step) is not int or step < 1 or (previous is not None and step != previous + 1):
                raise ValueError("training log has discontinuous steps")
            previous = step
    if (previous != completed or summary.get("completed_steps") != completed
            or summary.get("config") != packet["config"] or summary.get("validation", {}).get("dummy") != packet["dummy"]):
        raise ValueError("training log or receipt differs from the resume checkpoint; use a new output directory")


def _train_game(runtime, outdir, config, stop, packet, dummy):
    game = build_game(runtime, config, saved_initialization=packet.get("initialization") if packet else None)
    primary = None
    try:
        if packet is not None:
            game.load_state_dict(packet["game"])
        last = None
        # A terminal FULL can rebuild a missing export without retraining.
        for stats in updates(game, stop) if game.completed_steps < stop else ():
            last = stats
            with (outdir / "train.jsonl").open("a") as stream:
                stream.write(json.dumps(stats) + "\n")
            print(json.dumps(stats), flush=True)
        (outdir / "train.jsonl").touch(exist_ok=True)
        state = game.state_dict()
        signature = state["config"]
        scoped = {"initialization": game.initialization} if config.get("network_profile") in PAIRED_PROFILES else {}
        # Untagged FULLs retain their historical raw export, even on terminal recovery.
        delivery = nullcontext()
        if config.get("network_profile") == PAIRED and (packet is None or "export_policy" in packet):
            from particle_sliders.export_v2 import EXPORT_V2, export_weights, write_receipt
            from .native import observation

            scoped["export_policy"] = EXPORT_V2
            groups = [row["neutral"] for row in config["rows"] for _ in range(config["records_per_pair"])]
            delivery = export_weights(game, groups=groups, observation=lambda: observation(runtime))
        full, raw = outdir / "training.pt", outdir / "response-adapter.pt"
        atomic_save(full,
            {"schema": TRAINING_SCHEMA, "config": config, "dummy": bool(dummy), "game": state, **scoped})
        with delivery as calibration:
            atomic_save(raw, {
                "schema": EXPORT_SCHEMA, "config": config, "dummy": bool(dummy),
                "adapter": game.export_state_dict(), **scoped,
            })
        if calibration is not None:
            with full.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            write_receipt(raw, dict(calibration, full_sha256=digest, completed_steps=game.completed_steps))
        receipt = {
            "schema": TRAINING_SCHEMA,
            "config": config,
            "completed_steps": game.completed_steps,
            "pg_version": signature["pg_version"],
            "recipe": asdict(game.recipe),
            "objective": signature["objective"],
            "generator_arm": signature["generator_arm"],
            "response_shape": list(game.response_shape),
            "source_signature": signature,
            "validation": {
                "dummy": dummy,
                "real_weight_validation": False,
                "quality_validated": False,
                "rendering": "unqualified; raw native velocity responses only",
            },
            "last": last,
        }
        if last is None:
            receipt["recovered_completed_checkpoint"] = True
        if calibration is not None:
            receipt["export_policy"] = calibration["policy"]
            receipt["export_status"] = calibration["status"]
        atomic_json(outdir / "run.json", receipt)
        return receipt
    except BaseException as error:
        primary = error
        raise
    finally:
        from .cleanup import run_cleanup
        run_cleanup([game.backend.adapter.close], primary=primary)


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--dummy", action="store_true", help="actual tiny Iris on CPU; no downloads")
    result.add_argument("--print-card", action="store_true")
    result.add_argument("--prompts", type=Path)
    result.add_argument("--steps", type=int, default=1600, help="fixed total budget; retain on resume")
    result.add_argument("--stop-after", type=int, help="checkpoint early within the original total budget")
    result.add_argument("--seed", type=int, default=7)
    result.add_argument("--batch", type=int, default=2)
    result.add_argument("--preset", choices=(STOCK_PRESET, "bispf", "bispf_optimized"), default=STOCK_PRESET)
    result.add_argument("--response-scale", type=float, default=1.0)
    result.add_argument("--sigma", type=float)
    result.add_argument("--lr", type=float, help="PG base/G rate; omitted uses preset")
    result.add_argument("--d-lr-mult", type=float, help="D rate = lr * multiplier")
    result.add_argument("--prior-lr-mult", type=float, help="routed bank rate = lr * multiplier")
    result.add_argument("--critic", choices=("field", "hndl", "joint2", "paired-form"))
    from .profiles import default_profile
    result.add_argument("--network-profile", choices=(default_profile(), *PAIRED_PROFILES), default=None)
    result.add_argument("--critic-hidden", type=int)
    result.add_argument("--teacher-cfg", type=float, default=3.0)
    result.add_argument("--height", type=int, default=512)
    result.add_argument("--width", type=int, default=512)
    result.add_argument("--trajectory-steps", type=int, default=100)
    result.add_argument("--records-per-pair", type=int, default=2)
    result.add_argument("--outdir", type=Path, default=Path("outputs/iris-engine"))
    result.add_argument("--resume", type=Path)
    result.add_argument("--cache-dir", type=Path, default=Path("/ml2/iris-particle-sliders/cache"))
    result.add_argument("--checkpoint", type=Path)
    result.add_argument("--text-dir", type=Path)
    result.add_argument("--device", default="cpu")
    result.add_argument("--text-device", default="cpu")
    result.add_argument("--allow-hub", action="store_true")
    return result


def make_runtime(args):
    if args.dummy:
        if args.allow_hub or args.checkpoint or args.text_dir or args.device != "cpu":
            raise ValueError("--dummy accepts only the CPU tiny native fixture")
        from .tiny import TinyRuntime

        return TinyRuntime(args.seed)
    from .runtime import IrisRuntime

    return IrisRuntime(
        cache_dir=args.cache_dir,
        checkpoint=args.checkpoint,
        text_dir=args.text_dir,
        allow_hub=args.allow_hub,
        device=args.device,
        text_device=args.text_device,
    )


def main(argv=None):
    args = parser().parse_args(argv)
    if args.print_card:
        print(json.dumps(training_card(args.network_profile), indent=2))
        return
    rows = load_prompts(args.prompts)
    if args.dummy:
        args.height = args.width = 16
        args.trajectory_steps = 4
    options = {
        key: getattr(args, key)
        for key in (
            "steps",
            "seed",
            "batch",
            "height",
            "width",
            "trajectory_steps",
            "records_per_pair",
            "teacher_cfg",
            "preset",
            "response_scale",
            "sigma",
            "critic_hidden",
            "critic",
            "network_profile",
            "lr",
            "d_lr_mult",
            "prior_lr_mult",
        )
    }
    # Package/release and configuration gates run before native runtime allocation.
    validate_shape(args.height, args.width)
    if args.resume and options["network_profile"] is None:
        saved = load_packet(args.resume, schema=TRAINING_SCHEMA)
        options["network_profile"] = saved["config"].get("network_profile", "native-engine-v1")
    config = configuration(rows, **options)
    _run(lambda: make_runtime(args), args.outdir, config, args.resume, args.stop_after, args.dummy)


if __name__ == "__main__":
    main()
