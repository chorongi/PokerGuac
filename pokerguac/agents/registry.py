"""Three-tier checkpoint registry (local cache -> Comet API -> HTTP URL) and Comet uploader."""

from __future__ import annotations

import logging
import os
from pathlib import Path
import shutil
import tempfile
from typing import Any
import urllib.request

from pokerguac.agents.network import NeuralPolicyAgent

logger = logging.getLogger(__name__)

REPO_ROOT: Path = Path(__file__).resolve().parents[2]
DEFAULT_CHECKPOINT_NAME: str = "universal_ppo.pt"
DEFAULT_COMET_PROJECT: str = "poker"
DEFAULT_COMET_ARTIFACT: str = "pokerguac-universal-ppo"


def _redact_secret(text: str, secret: str) -> str:
    """Replace every occurrence of ``secret`` in ``text`` with ``[REDACTED]`` when long enough.

    Secrets shorter than 4 characters are not redacted to avoid mangling unrelated text.
    """
    if secret and len(secret) >= 4 and secret in text:
        return text.replace(secret, "[REDACTED]")
    return text


def _asset_matches_name(file_name: str, target_name: str) -> bool:
    """Return True when an experiment or artifact asset filename matches ``target_name``."""
    if not file_name:
        return False
    target_base = Path(target_name).name
    asset_base = Path(file_name).name
    return file_name == target_name or asset_base == target_base


class CheckpointRegistry:
    """Resolve and load trained neural policy checkpoints with 3-tier fallback."""

    def __init__(
        self,
        checkpoint_dir: str | Path | None = None,
        comet_project: str | None = None,
        comet_workspace: str | None = None,
        comet_artifact: str | None = None,
        model_url: str | None = None,
    ) -> None:
        env_ckpt_dir = os.environ.get("POKERGUAC_CHECKPOINT_DIR")
        if checkpoint_dir is not None:
            self.checkpoint_dir = Path(checkpoint_dir)
        elif env_ckpt_dir:
            self.checkpoint_dir = Path(env_ckpt_dir)
        else:
            self.checkpoint_dir = REPO_ROOT / "checkpoints"

        self.comet_project: str = (
            comet_project
            or os.environ.get("POKERGUAC_COMET_PROJECT")
            or DEFAULT_COMET_PROJECT
        )
        self.comet_workspace: str | None = (
            comet_workspace
            or os.environ.get("POKERGUAC_COMET_WORKSPACE")
            or os.environ.get("COMET_WORKSPACE")
        )
        self.comet_artifact: str = (
            comet_artifact
            or os.environ.get("POKERGUAC_COMET_ARTIFACT")
            or DEFAULT_COMET_ARTIFACT
        )
        self._model_url: str | None = model_url

    def _download_from_comet(self, name: str, target_path: Path) -> Path | None:
        api_key = os.environ.get("COMET_API_KEY", "").strip()
        if not api_key:
            return None

        try:
            import comet_ml
        except ImportError:
            logger.warning("comet_ml is not installed; skipping Comet checkpoint lookup.")
            return None

        try:
            api = comet_ml.API(api_key=api_key)
            workspace = self.comet_workspace or api.get_default_workspace()
        except Exception as exc:
            logger.warning(
                "Failed to initialize Comet API client: %s",
                _redact_secret(str(exc), api_key),
            )
            return None

        target_path.parent.mkdir(parents=True, exist_ok=True)
        target_base = Path(name).name

        # 1. Try latest logged Comet Artifact first.
        if workspace and hasattr(api, "get_artifact"):
            try:
                logged_artifact = api.get_artifact(workspace, self.comet_artifact)
                if logged_artifact is not None:
                    with tempfile.TemporaryDirectory(dir=target_path.parent) as tmp_dir:
                        logged_artifact.download(tmp_dir, overwrite_strategy="OVERWRITE")
                        candidates = [
                            p
                            for p in Path(tmp_dir).rglob("*")
                            if p.is_file() and _asset_matches_name(p.name, target_base)
                        ]
                        if candidates:
                            shutil.move(str(candidates[0]), str(target_path))
                            return target_path
            except Exception as exc:
                logger.debug(
                    "Comet artifact %r lookup did not resolve %r: %s",
                    self.comet_artifact,
                    name,
                    _redact_secret(str(exc), api_key),
                )

        # 2. Scan latest experiments in project (e.g. 'poker') for matching asset.
        try:
            experiments = list(
                api.get_experiments(workspace, project_name=self.comet_project) or []
            )
        except Exception as exc:
            logger.warning(
                "Comet project %r experiment lookup failed: %s",
                self.comet_project,
                _redact_secret(str(exc), api_key),
            )
            return None

        for exp in reversed(experiments):
            try:
                assets = exp.get_asset_list() or []
            except Exception as exc:
                logger.debug(
                    "Skipping Comet experiment asset listing error: %s",
                    _redact_secret(str(exc), api_key),
                )
                continue

            matching = [
                a
                for a in assets
                if _asset_matches_name(str(a.get("fileName", "")), name)
            ]
            if not matching:
                continue

            # Prefer most recent asset within the experiment if timestamps/steps exist.
            matching.sort(
                key=lambda a: (int(a.get("createdAt", 0) or 0), int(a.get("step", 0) or 0))
            )
            chosen = matching[-1]
            asset_id = chosen.get("assetId")
            if not asset_id:
                continue

            exp_key = getattr(exp, "id", None) or getattr(exp, "key", None)
            tmp_path = target_path.with_suffix(target_path.suffix + ".comet_tmp")
            try:
                if exp_key and hasattr(api, "download_experiment_asset"):
                    api.download_experiment_asset(str(exp_key), str(asset_id), str(tmp_path))
                else:
                    binary = exp.get_asset(str(asset_id), return_type="binary")
                    if not isinstance(binary, (bytes, bytearray)):
                        continue
                    tmp_path.write_bytes(bytes(binary))

                if tmp_path.is_file() and tmp_path.stat().st_size > 0:
                    tmp_path.replace(target_path)
                    return target_path
            except Exception as exc:
                logger.warning(
                    "Failed downloading Comet asset %s: %s",
                    asset_id,
                    _redact_secret(str(exc), api_key),
                )
            finally:
                if tmp_path.exists():
                    tmp_path.unlink(missing_ok=True)

        return None

    def _download_from_url(self, target_path: Path) -> Path | None:
        url = (self._model_url or os.environ.get("POKERGUAC_MODEL_URL", "")).strip()
        if not url:
            return None

        target_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = target_path.with_suffix(target_path.suffix + ".url_tmp")
        try:
            with urllib.request.urlopen(url, timeout=30) as resp, tmp_path.open("wb") as out_f:
                shutil.copyfileobj(resp, out_f)
            if tmp_path.is_file() and tmp_path.stat().st_size > 0:
                tmp_path.replace(target_path)
                return target_path
        except Exception as exc:
            logger.warning("Failed downloading checkpoint from %r: %s", url, exc)
        finally:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
        return None

    def resolve_checkpoint(
        self,
        name: str = DEFAULT_CHECKPOINT_NAME,
        allow_remote: bool = True,
    ) -> Path | None:
        """Resolve checkpoint via (1) local cache, (2) Comet API, (3) POKERGUAC_MODEL_URL."""
        candidate = Path(name)
        if candidate.is_absolute():
            return candidate if candidate.is_file() else None

        target_path = self.checkpoint_dir / name
        if target_path.is_file() and target_path.stat().st_size > 0:
            return target_path

        if not allow_remote:
            return None

        comet_resolved = self._download_from_comet(name=name, target_path=target_path)
        if comet_resolved is not None and comet_resolved.is_file():
            return comet_resolved

        url_resolved = self._download_from_url(target_path=target_path)
        if url_resolved is not None and url_resolved.is_file():
            return url_resolved

        return None

    def load_policy(
        self,
        name: str = DEFAULT_CHECKPOINT_NAME,
        device: str = "cpu",
        allow_remote: bool = True,
    ) -> NeuralPolicyAgent:
        """Resolve checkpoint and load a NeuralPolicyAgent onto ``device``."""
        resolved = self.resolve_checkpoint(name=name, allow_remote=allow_remote)
        if resolved is None:
            raise FileNotFoundError(
                f"Checkpoint {name!r} was not found in {self.checkpoint_dir} "
                "and could not be fetched from Comet or POKERGUAC_MODEL_URL."
            )
        return NeuralPolicyAgent.load_checkpoint(resolved, map_location=device)


def upload_checkpoint_to_comet(
    checkpoint_path: Path | str,
    experiment: Any,
    artifact_name: str = DEFAULT_COMET_ARTIFACT,
) -> bool:
    """Log ``checkpoint_path`` to an active Comet experiment as both model asset and Artifact."""
    ckpt = Path(checkpoint_path)
    if not ckpt.is_file():
        raise FileNotFoundError(f"Checkpoint file does not exist: {ckpt}")
    if experiment is None:
        return False

    logged_any = False
    api_key = os.environ.get("COMET_API_KEY", "").strip()

    if hasattr(experiment, "log_model"):
        try:
            experiment.log_model(
                name=ckpt.stem,
                file_or_folder=str(ckpt),
                file_name=ckpt.name,
                overwrite=True,
            )
            logged_any = True
        except Exception as exc:
            logger.warning(
                "Comet experiment.log_model failed for %s: %s",
                ckpt,
                _redact_secret(str(exc), api_key),
            )

    if hasattr(experiment, "log_artifact"):
        try:
            import comet_ml

            artifact = comet_ml.Artifact(name=artifact_name, artifact_type="model")
            artifact.add(str(ckpt), logical_path=ckpt.name, overwrite=True)
            experiment.log_artifact(artifact)
            logged_any = True
        except Exception as exc:
            logger.warning(
                "Comet experiment.log_artifact failed for %s (%s): %s",
                ckpt,
                artifact_name,
                _redact_secret(str(exc), api_key),
            )

    return logged_any


__all__ = [
    "REPO_ROOT",
    "DEFAULT_CHECKPOINT_NAME",
    "DEFAULT_COMET_PROJECT",
    "DEFAULT_COMET_ARTIFACT",
    "CheckpointRegistry",
    "upload_checkpoint_to_comet",
]
