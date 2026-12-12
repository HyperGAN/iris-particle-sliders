
import pytest
import torch

from iris_sliders import response, train
from iris_sliders.teacher import load_prompts
from iris_sliders.tiny import TinyRuntime
from particle_sliders.engine import _hash


# Fresh runs default to joint2; archived anima-2b-v2 runs still train, resume and export.
@pytest.mark.parametrize("network_profile", [None, "anima-2b-v2"])
def test_paired_tiny_iris_resume_raw_and_gqa(tmp_path, network_profile):
    options = dict(steps=2, batch=2, height=16, width=16, trajectory_steps=2, records_per_pair=1)
    if network_profile is not None:
        options["network_profile"] = network_profile
    rows = load_prompts(None)[:2]
    path = tmp_path / "run"
    train.train(TinyRuntime(7), rows, path, stop_after=1, dummy=True, **options)
    saved = train.load_packet(path / "training.pt", schema=train.TRAINING_SCHEMA)
    expected = network_profile or "particle-joint2-r16-v1"
    assert saved["config"]["network_profile"] == expected
    assert saved["config"]["critic"] == ("joint2" if network_profile is None else "paired-form")
    assert saved["initialization"]["formulation"] == expected
    assert saved["game"]["config"]["pg_version"] == "0.18.0"
    train.train(TinyRuntime(7), rows, path, resume=path / "training.pt", dummy=True, **options)
    raw = train.load_packet(path / "response-adapter.pt", schema=train.EXPORT_SCHEMA)
    actual = response.evaluate(TinyRuntime(7), raw)
    assert raw["adapter"]["completed_steps"] == 2 and torch.isfinite(actual).all()
    runtime = TinyRuntime(7)
    game = train.build_game(runtime, raw["config"])
    try:
        assert game.network.particles.shape == (256, 4)
        assert hasattr(game.network, "net") == (network_profile is None)
        assert any(name.endswith("k_proj_y") for name in game.network.names)
        assert any(".qkv." in name for name in game.network.names)
        game.step()
        game.step()
        assert _hash(game.export_state_dict()) == _hash(raw["adapter"])
        assert torch.equal(game.evaluate(0), actual)
    finally:
        game.backend.adapter.close()


def test_paired_registered_raw_session():
    from particle_sliders.inference import open_inference
    from particle_sliders.lifecycle import SessionConfig
    from iris_sliders.lifecycle import BACKEND, INFERENCE_BACKEND

    config = SessionConfig("iris", "native-tiny-iris-v2", rows=load_prompts(None)[:2],
                           dummy=True, height=16, width=16, steps=2, seed=7,
                           trajectory_steps=2, records_per_pair=1)
    with BACKEND.open_training(config) as session:
        session.step()
        full = session.checkpoint()
    with BACKEND.open_training(config, resume=full) as session:
        session.step()
        raw = session.export_inference(selection="raw")
    request = dict(prompt="city", height=16, width=16)
    with open_inference(raw, backend=INFERENCE_BACKEND, operation="response",
                        native_request=request, options={}) as restored:
        value = restored.response(**request)
    assert value.shape == (1,3,16,16) and torch.isfinite(value).all()


def test_installed_paired_backend_loads_current_full_and_raw():
    from particle_sliders.inference import open_inference
    from particle_sliders.lifecycle import SessionConfig, backend

    config = SessionConfig("iris", "iris-load", rows=load_prompts(None)[:2],
                           dummy=True, height=16, width=16, steps=2, seed=7,
                           trajectory_steps=2, records_per_pair=1)
    installed = backend("iris")
    with installed.open_training(config) as session:
        assert session.game.signature["pg_version"] == "0.18.0"
        assert session.game.recipe.effective_critic_formulation == "unified_v20"
        assert session.game.signature["formulation"]["formulation"] == "particle-joint2-r16-v1"
        expected = session.evaluate(0)
        full = session.checkpoint()
        raw = session.export_inference(selection="raw")
    with installed.open_training(config, resume=full) as session:
        assert session.game.completed_steps == 0 and torch.equal(session.evaluate(0), expected)
    request = dict(prompt="city", height=16, width=16)
    with open_inference(raw, operation="response", native_request=request, options={}) as restored:
        value = restored.response(**request)
    assert value.shape == (1, 3, 16, 16) and torch.isfinite(value).all()
