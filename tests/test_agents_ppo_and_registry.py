"""Tests for MaskedActorCritic, NeuralPolicyAgent, Masked PPO (Leduc & NLHE), CLI, and CheckpointRegistry."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import lightning as L
import numpy as np
import pytest
import torch

from pokerguac.agents import (
    CheckpointRegistry,
    CallingStationAgent,
    LeaguePool,
    LeducPassiveAgent,
    LeducRandomLegalAgent,
    MaskedActorCritic,
    NeuralPolicyAgent,
    PokerPPOLightningModule,
    RandomLegalAgent,
    VectorizedLeagueRolloutCollector,
    build_comet_logger,
    evaluate_leduc_duplicate,
    upload_checkpoint_to_comet,
)
from pokerguac.agents.cli import main as cli_main
from pokerguac.core.engine import PokerEngine
from pokerguac.envs.encoder import ACTION_DIM, CTDE_OBS_DIM, OBS_DIM, encode_obs_dict
from pokerguac.envs.gym_env import PokerGuacGymEnv


class _UnsafePickleMarker:
    """Module-level custom class to test weights_only=True enforcement."""

    def __init__(self, tag: str) -> None:
        self.tag = tag


def test_masked_actor_critic_strict_masking_all_zero_and_ctde() -> None:
    torch.manual_seed(123)
    model = MaskedActorCritic(
        obs_dim=OBS_DIM,
        action_dim=ACTION_DIM,
        hidden_dim=64,
        num_blocks=2,
        critic_obs_dim=CTDE_OBS_DIM,
    )

    obs = torch.randn(4, OBS_DIM, requires_grad=True)
    critic_obs = torch.randn(4, CTDE_OBS_DIM, requires_grad=True)
    mask = torch.tensor(
        [
            [0, 1, 1, 0, 0, 0],
            [1, 1, 0, 0, 0, 1],
            [0, 1, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0],  # edge case: all mask bits 0 -> graceful non-NaN fallback
        ],
        dtype=torch.bool,
    )

    dist, values = model(obs, mask, critic_obs=critic_obs)
    probs = dist.probs

    assert probs.shape == (4, ACTION_DIM)
    assert values.shape == (4,)
    assert torch.isfinite(probs).all()
    assert torch.isfinite(values).all()

    # Rows 0..2 have at least one legal action: illegal probabilities must be strictly 0.0.
    for row_idx in range(3):
        illegal = ~mask[row_idx]
        assert torch.all(probs[row_idx, illegal] == 0.0)
        assert float(probs[row_idx].sum().item()) == pytest.approx(1.0, abs=1e-6)

    # Row 3 has all-zero mask: fallback must stay finite and normalized without NaN.
    assert float(probs[3].sum().item()) == pytest.approx(1.0, abs=1e-6)

    chosen = torch.tensor([1, 5, 1, 0], dtype=torch.long)
    loss = -(dist.log_prob(chosen) + 0.01 * dist.entropy()).mean() + 0.5 * values.pow(2).mean()
    loss.backward()

    assert obs.grad is not None and torch.isfinite(obs.grad).all()
    assert critic_obs.grad is not None and torch.isfinite(critic_obs.grad).all()
    for p in model.parameters():
        assert p.grad is not None
        assert torch.isfinite(p.grad).all()


def test_neural_policy_agent_inference_value_float_clone_and_checkpoint(
    tmp_path: Path,
) -> None:
    torch.manual_seed(42)
    model = MaskedActorCritic(
        obs_dim=OBS_DIM,
        action_dim=ACTION_DIM,
        hidden_dim=64,
        num_blocks=2,
        critic_obs_dim=CTDE_OBS_DIM,
    )
    agent = NeuralPolicyAgent(model=model, device="cpu", name="TestUniversalPPO")

    engine = PokerEngine(max_seats=6, sb=50, bb=100)
    for s in range(6):
        engine.seat_player(s, f"p{s}", 10_000)
    engine.start_hand(seed=77, reset_stacks=10_000)
    assert engine.actor_seat is not None
    obs_dict = encode_obs_dict(engine, engine.actor_seat)
    mask = obs_dict["action_mask"]

    probs = agent.action_probs(obs_dict)
    assert probs.shape == (ACTION_DIM,)
    assert probs.dtype == np.float32
    assert np.all(probs[mask == 0] == 0.0)
    assert float(probs.sum()) == pytest.approx(1.0, abs=1e-5)

    val = agent.value_estimate(obs_dict)
    assert type(val) is float
    assert np.isfinite(val)

    act_det = agent.act(obs_dict, deterministic=True)
    act_stoch = agent.act(obs_dict, rng=np.random.default_rng(9), deterministic=False)
    assert mask[act_det] == 1
    assert mask[act_stoch] == 1

    # Verify clone_weights creates an isolated deep copy.
    cloned = agent.clone_weights(name="ClonedPPO")
    probs_before = cloned.action_probs(obs_dict).copy()
    with torch.no_grad():
        for param in agent.model.parameters():
            param.add_(1.5)
    assert np.allclose(cloned.action_probs(obs_dict), probs_before, atol=1e-7)

    # Verify checkpoint save/load round-trip preserves exact action probabilities and value.
    ckpt_path = tmp_path / "nested" / "universal_ppo.pt"
    cloned.save_checkpoint(ckpt_path, metadata={"iteration": 2, "tag": "unit-test"})
    loaded = NeuralPolicyAgent.load_checkpoint(ckpt_path, map_location="cpu")

    assert loaded.name == "ClonedPPO"
    assert loaded.checkpoint_metadata["iteration"] == 2
    assert np.allclose(loaded.action_probs(obs_dict), probs_before, atol=1e-6)
    assert loaded.value_estimate(obs_dict) == pytest.approx(
        cloned.value_estimate(obs_dict), abs=1e-6
    )

    # Verify seamless compatibility with PokerGuacGymEnv as an opponent policy.
    env = PokerGuacGymEnv(num_players=2, opponent_policies=loaded)
    gym_obs, _ = env.reset(seed=55)
    hero_act = loaded.act(gym_obs, deterministic=True)
    next_obs, reward, terminated, truncated, _ = env.step(hero_act)
    assert next_obs["observation"].shape == (OBS_DIM,)
    assert isinstance(reward, float)
    assert not truncated
    assert isinstance(terminated, bool)


def test_leduc_masked_ppo_sanity_gate_beats_random_and_passive(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("COMET_API_KEY", raising=False)

    module = PokerPPOLightningModule(
        game="leduc",
        num_envs=32,
        rollout_steps=1024,
        minibatch_size=256,
        update_epochs=4,
        hidden_dim=64,
        num_blocks=2,
        lr=1.5e-3,
        eval_interval=0,
        seed=7,
    )
    trainer = L.Trainer(
        max_epochs=18,
        accelerator="cpu",
        devices=1,
        logger=False,
        enable_checkpointing=False,
        enable_model_summary=False,
        enable_progress_bar=False,
    )
    trainer.fit(module)

    trained = module.export_policy(device="cpu")
    vs_leduc_random = evaluate_leduc_duplicate(
        trained, LeducRandomLegalAgent(), repeats=3, seed=101
    )
    vs_leduc_passive = evaluate_leduc_duplicate(
        trained, LeducPassiveAgent(), repeats=3, seed=202
    )
    # Also confirm compatibility when passed RandomLegalAgent / CallingStationAgent directly.
    vs_random_compat = evaluate_leduc_duplicate(
        trained, RandomLegalAgent(), repeats=1, seed=101
    )
    vs_calling_compat = evaluate_leduc_duplicate(
        trained, CallingStationAgent(), repeats=1, seed=202
    )

    assert vs_leduc_random > 0.35, (
        f"Expected trained Leduc PPO to beat RandomLegal decisively (> +0.35 chips/hand), "
        f"got {vs_leduc_random:+.3f}"
    )
    assert vs_leduc_passive > 0.25, (
        f"Expected trained Leduc PPO to beat Passive baseline decisively (> +0.25 chips/hand), "
        f"got {vs_leduc_passive:+.3f}"
    )
    assert vs_random_compat > 0.35
    assert vs_calling_compat > 0.25


def test_nlhe_universal_multitable_ppo_loop_and_league_pool(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("COMET_API_KEY", raising=False)

    module = PokerPPOLightningModule(
        game="nlhe",
        num_envs=12,
        rollout_steps=384,
        minibatch_size=128,
        update_epochs=4,
        hidden_dim=64,
        num_blocks=2,
        table_formats=(2, 6, 9),
        stack_range_bb=(10, 250),
        standard_stack_prob=0.5,
        league_probs=(0.70, 0.20, 0.10),
        league_max_snapshots=16,
        snapshot_interval=1,
        eval_interval=2,
        eval_deals=8,
        eval_num_players=2,
        seed=19,
    )
    trainer = L.Trainer(
        max_epochs=2,
        accelerator="cpu",
        devices=1,
        logger=False,
        enable_checkpointing=False,
        enable_model_summary=False,
        enable_progress_bar=False,
    )
    trainer.fit(module)

    assert isinstance(module.collector, VectorizedLeagueRolloutCollector)
    collector = module.collector
    assert collector.observed_table_formats == {2, 6, 9}
    assert collector.standard_stack_hands > 0
    assert collector.asymmetric_stack_hands > 0
    assert 10.0 <= collector.min_sampled_stack_bb <= 100.0
    assert 100.0 <= collector.max_sampled_stack_bb <= 250.0

    # Verify all 3 league tiers (70% self-play, 20% snapshot, 10% heuristic) were exercised.
    role_counts = collector.opponent_role_counts
    total_opp_seats = sum(role_counts.values())
    assert total_opp_seats > 50
    assert role_counts["self_play"] > role_counts["snapshot"] > 0
    assert role_counts["heuristic"] > 0

    # Initial seed snapshot + 2 epoch-end snapshots = 3 snapshots in LeaguePool (bounded at 16).
    assert len(module.league_pool) == 3
    for idx in range(20):
        module.league_pool.add_snapshot(module.export_policy("cpu", name=f"extra_{idx}"))
    assert len(module.league_pool) == 16

    # Verify all required training and periodic evaluation metrics were logged and finite.
    expected_keys = (
        "train/policy_loss",
        "train/value_loss",
        "train/entropy",
        "train/approx_kl",
        "eval/vs_random_bb100",
        "eval/vs_calling_bb100",
        "eval/vs_tag_bb100",
    )
    for key in expected_keys:
        assert key in module.last_metrics
        assert np.isfinite(module.last_metrics[key])

    # Checkpoint export + CLI eval round-trip (--no-comet).
    ckpt_file = tmp_path / "universal_ppo.pt"
    exported = module.export_policy("cpu")
    exported.save_checkpoint(ckpt_file)

    rc_eval = cli_main(
        [
            "eval",
            "--checkpoint",
            str(ckpt_file),
            "--opponents",
            "random,calling_station",
            "--num-players",
            "2",
            "--num-deals",
            "6",
            "--no-allow-remote",
        ]
    )
    assert rc_eval == 0

    cli_ckpt = tmp_path / "cli_leduc.pt"
    rc_train = cli_main(
        [
            "train",
            "--game",
            "leduc",
            "--iterations",
            "2",
            "--num-envs",
            "8",
            "--steps-per-iter",
            "128",
            "--minibatch-size",
            "64",
            "--hidden-dim",
            "32",
            "--num-blocks",
            "1",
            "--eval-interval",
            "0",
            "--device",
            "cpu",
            "--no-comet",
            "--output",
            str(cli_ckpt),
        ]
    )
    assert rc_train == 0
    assert cli_ckpt.is_file()


def test_checkpoint_registry_3tier_resolution_and_comet_helpers(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Prepare a valid source checkpoint binary for mocked remote downloads.
    src_dir = tmp_path / "source"
    src_ckpt = src_dir / "universal_ppo.pt"
    source_agent = NeuralPolicyAgent(
        model=MaskedActorCritic(hidden_dim=32, num_blocks=1),
        device="cpu",
        name="RegistryTestPPO",
    )
    source_agent.save_checkpoint(src_ckpt, metadata={"source": "test"})
    ckpt_bytes = src_ckpt.read_bytes()

    # Tier 1: Local cache hit returns immediately without touching Comet or URL.
    cache_dir_1 = tmp_path / "cache_local"
    local_target = cache_dir_1 / "universal_ppo.pt"
    source_agent.save_checkpoint(local_target)

    monkeypatch.setenv("POKERGUAC_CHECKPOINT_DIR", str(cache_dir_1))
    monkeypatch.delenv("COMET_API_KEY", raising=False)
    monkeypatch.delenv("POKERGUAC_MODEL_URL", raising=False)

    reg_local = CheckpointRegistry()
    assert reg_local.resolve_checkpoint("universal_ppo.pt", allow_remote=False) == local_target
    loaded_local = reg_local.load_policy("universal_ppo.pt", allow_remote=False)
    assert loaded_local.name == "RegistryTestPPO"

    # Tier 2: Mocked Comet API lookup in project 'poker' downloads into local cache.
    cache_dir_2 = tmp_path / "cache_comet"
    monkeypatch.setenv("POKERGUAC_CHECKPOINT_DIR", str(cache_dir_2))
    monkeypatch.setenv("POKERGUAC_COMET_PROJECT", "poker")
    monkeypatch.setenv("COMET_API_KEY", "fake-test-comet-key")

    class _FakeExperiment:
        id = "exp-123"

        def get_asset_list(self) -> list[dict[str, Any]]:
            return [
                {
                    "fileName": "universal_ppo.pt",
                    "assetId": "asset-999",
                    "createdAt": 100,
                }
            ]

    class _FakeCometAPI:
        def __init__(self, api_key: str | None = None) -> None:
            self.api_key = api_key

        def get_default_workspace(self) -> str:
            return "test-workspace"

        def get_artifact(self, workspace: str, artifact_name: str) -> Any:
            raise LookupError("No artifact yet; fall through to experiment assets")

        def get_experiments(
            self, workspace: str, project_name: str | None = None
        ) -> list[_FakeExperiment]:
            assert workspace == "test-workspace"
            assert project_name == "poker"
            return [_FakeExperiment()]

        def download_experiment_asset(
            self, exp_key: str, asset_id: str, output_path: str
        ) -> None:
            assert exp_key == "exp-123"
            assert asset_id == "asset-999"
            Path(output_path).write_bytes(ckpt_bytes)

    import comet_ml

    monkeypatch.setattr(comet_ml, "API", _FakeCometAPI)
    reg_comet = CheckpointRegistry()
    resolved_comet = reg_comet.resolve_checkpoint("universal_ppo.pt", allow_remote=True)
    assert resolved_comet == cache_dir_2 / "universal_ppo.pt"
    assert resolved_comet.is_file()
    assert reg_comet.load_policy("universal_ppo.pt", allow_remote=False).name == "RegistryTestPPO"

    # Tier 3: POKERGUAC_MODEL_URL download fallback when local and Comet are unavailable.
    cache_dir_3 = tmp_path / "cache_url"
    monkeypatch.setenv("POKERGUAC_CHECKPOINT_DIR", str(cache_dir_3))
    monkeypatch.delenv("COMET_API_KEY", raising=False)
    monkeypatch.setenv("POKERGUAC_MODEL_URL", src_ckpt.as_uri())

    reg_url = CheckpointRegistry()
    assert reg_url.resolve_checkpoint("universal_ppo.pt", allow_remote=False) is None
    resolved_url = reg_url.resolve_checkpoint("universal_ppo.pt", allow_remote=True)
    assert resolved_url == cache_dir_3 / "universal_ppo.pt"
    assert reg_url.load_policy("universal_ppo.pt", allow_remote=False).name == "RegistryTestPPO"

    # Test upload_checkpoint_to_comet logs both model asset and Comet Artifact safely.
    logged_calls: dict[str, Any] = {}

    class _MockActiveExperiment:
        def log_model(self, **kwargs: Any) -> None:
            logged_calls["log_model"] = kwargs

        def log_artifact(self, artifact: Any) -> None:
            logged_calls["artifact_name"] = artifact.name

    assert upload_checkpoint_to_comet(src_ckpt, _MockActiveExperiment()) is True
    assert logged_calls["log_model"]["file_name"] == "universal_ppo.pt"
    assert logged_calls["artifact_name"] == "pokerguac-universal-ppo"

    # Test build_comet_logger offline mode uses valid CometLogger kwargs without network access.
    offline_logger = build_comet_logger(
        project_name="poker",
        experiment_name="unit-test-offline",
        offline=True,
        offline_directory=tmp_path / "comet_offline",
    )
    assert offline_logger is not None


def test_checkpoint_registry_redacts_comet_api_key_from_logs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """COMET_API_KEY must never leak into logged warnings, even if comet_ml echoes it back."""
    secret_api_key = "super-secret-comet-key-12345"
    monkeypatch.setenv("POKERGUAC_CHECKPOINT_DIR", str(tmp_path / "cache_redact"))
    monkeypatch.setenv("COMET_API_KEY", secret_api_key)

    class _ExplodingCometAPI:
        def __init__(self, api_key: str | None = None) -> None:
            raise RuntimeError(f"unauthorized request using api_key={api_key}")

    import comet_ml

    monkeypatch.setattr(comet_ml, "API", _ExplodingCometAPI)
    reg = CheckpointRegistry()

    with caplog.at_level("WARNING"):
        result = reg.resolve_checkpoint("universal_ppo.pt", allow_remote=True)

    assert result is None
    assert secret_api_key not in caplog.text
    assert "[REDACTED]" in caplog.text


def test_upload_checkpoint_to_comet_redacts_comet_api_key_from_logs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """``upload_checkpoint_to_comet`` must scrub COMET_API_KEY from log_model/log_artifact failures."""
    secret_api_key = "super-secret-upload-key-67890"
    monkeypatch.setenv("COMET_API_KEY", secret_api_key)
    src_ckpt = tmp_path / "upload_redact.pt"
    src_ckpt.write_bytes(b"not-a-real-checkpoint")

    class _ExplodingExperiment:
        def log_model(self, **kwargs: Any) -> None:
            raise RuntimeError(f"log_model rejected api_key={secret_api_key}")

        def log_artifact(self, artifact: Any) -> None:
            raise RuntimeError(f"log_artifact rejected api_key={secret_api_key}")

    with caplog.at_level("WARNING"):
        result = upload_checkpoint_to_comet(src_ckpt, _ExplodingExperiment())

    assert result is False
    assert secret_api_key not in caplog.text
    assert caplog.text.count("[REDACTED]") == 2
    assert "log_model failed" in caplog.text and "log_artifact failed" in caplog.text


def test_checkpoint_registry_logged_artifact_non_path_return(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    src_ckpt = tmp_path / "src_artifact.pt"
    source_agent = NeuralPolicyAgent(
        model=MaskedActorCritic(hidden_dim=32, num_blocks=1),
        device="cpu",
        name="ArtifactTestPPO",
    )
    source_agent.save_checkpoint(src_ckpt)
    ckpt_bytes = src_ckpt.read_bytes()

    cache_dir = tmp_path / "cache_artifact"
    monkeypatch.setenv("POKERGUAC_CHECKPOINT_DIR", str(cache_dir))
    monkeypatch.setenv("COMET_API_KEY", "fake-test-comet-key")

    class _DummyArtifact:
        """Non-Path object mimicking comet_ml.Artifact returned by LoggedArtifact.download."""

    class _MockLoggedArtifact:
        def download(
            self, path: str | Path, overwrite_strategy: str | None = None
        ) -> _DummyArtifact:
            assert overwrite_strategy == "OVERWRITE"
            out_file = Path(path) / "nested" / "universal_ppo.pt"
            out_file.parent.mkdir(parents=True, exist_ok=True)
            out_file.write_bytes(ckpt_bytes)
            return _DummyArtifact()

    class _FakeArtifactCometAPI:
        def __init__(self, api_key: str | None = None) -> None:
            self.api_key = api_key

        def get_default_workspace(self) -> str:
            return "test-workspace"

        def get_artifact(self, workspace: str, artifact_name: str) -> _MockLoggedArtifact:
            assert workspace == "test-workspace"
            assert artifact_name == "pokerguac-universal-ppo"
            return _MockLoggedArtifact()

        def get_experiments(self, *args: Any, **kwargs: Any) -> list[Any]:
            raise AssertionError("Should resolve via LoggedArtifact without scanning experiments")

    import comet_ml

    monkeypatch.setattr(comet_ml, "API", _FakeArtifactCometAPI)
    reg = CheckpointRegistry(comet_project="poker")
    resolved = reg.resolve_checkpoint("universal_ppo.pt", allow_remote=True)
    assert resolved == cache_dir / "universal_ppo.pt"
    assert resolved.is_file()
    assert reg.load_policy("universal_ppo.pt", allow_remote=False).name == "ArtifactTestPPO"


def test_act_batch_rejects_all_zero_mask_row_and_load_checkpoint_weights_only(
    tmp_path: Path,
) -> None:
    agent = NeuralPolicyAgent(
        model=MaskedActorCritic(hidden_dim=32, num_blocks=1),
        device="cpu",
        name="SafetyCheckPPO",
    )
    obs_batch = np.zeros((2, OBS_DIM), dtype=np.float32)
    bad_mask_batch = np.array(
        [
            [0, 1, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0],
        ],
        dtype=bool,
    )
    with pytest.raises(ValueError, match="at least one legal action"):
        agent.act_batch(obs_batch, bad_mask_batch)

    unsafe_ckpt = tmp_path / "unsafe_pickle.pt"
    payload = {
        "format_version": 1,
        "agent_name": "UnsafeTestPPO",
        "model_config": agent.model.config_dict(),
        "state_dict": {k: v.detach().cpu() for k, v in agent.model.state_dict().items()},
        "metadata": {"unsafe": _UnsafePickleMarker("legacy")},
    }
    torch.save(payload, unsafe_ckpt)

    with pytest.raises(Exception):
        NeuralPolicyAgent.load_checkpoint(unsafe_ckpt, map_location="cpu")

    loaded_unsafe = NeuralPolicyAgent.load_checkpoint(
        unsafe_ckpt, map_location="cpu", allow_unsafe_pickle=True
    )
    assert loaded_unsafe.name == "UnsafeTestPPO"
    assert isinstance(loaded_unsafe.checkpoint_metadata["unsafe"], _UnsafePickleMarker)


def test_cli_eval_passes_project_to_registry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, Any] = {}
    agent = NeuralPolicyAgent(
        model=MaskedActorCritic(hidden_dim=32, num_blocks=1),
        device="cpu",
        name="ProjectArgPPO",
    )

    class _SpyRegistry:
        def __init__(self, **kwargs: Any) -> None:
            captured.update(kwargs)

        def load_policy(
            self, name: str, device: str = "cpu", allow_remote: bool = True
        ) -> NeuralPolicyAgent:
            captured["load_args"] = (name, device, allow_remote)
            return agent

    monkeypatch.setattr("pokerguac.agents.cli.CheckpointRegistry", _SpyRegistry)
    rc = cli_main(
        [
            "eval",
            "--checkpoint",
            "nonexistent_remote_ckpt.pt",
            "--project",
            "custom-poker-proj",
            "--opponents",
            "calling_station",
            "--num-players",
            "2",
            "--num-deals",
            "2",
        ]
    )
    assert rc == 0
    assert captured["comet_project"] == "custom-poker-proj"
    assert captured["load_args"] == ("nonexistent_remote_ckpt.pt", "cpu", True)
