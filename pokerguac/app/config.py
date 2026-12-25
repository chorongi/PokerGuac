"""12-Factor container-ready configuration for the PokerGuac FastAPI application."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
import os
from pathlib import Path
import secrets

from pokerguac import REPO_ROOT

DEFAULT_HOST: str = "127.0.0.1"
DEFAULT_PORT: int = 8000
DEFAULT_CHECKPOINT_DIR: Path = REPO_ROOT / "checkpoints"
DEFAULT_LOG_DIR: Path = REPO_ROOT / "logs"
DEFAULT_SHOT_CLOCK_SEC: int = 30


def _env_host(environ: Mapping[str, str] | None = None) -> str:
    env = os.environ if environ is None else environ
    raw = env.get("POKERGUAC_HOST", "").strip()
    return raw if raw else DEFAULT_HOST


def _env_port(environ: Mapping[str, str] | None = None) -> int:
    env = os.environ if environ is None else environ
    raw = env.get("POKERGUAC_PORT", "").strip()
    if not raw:
        return DEFAULT_PORT
    return int(raw)


def _env_checkpoint_dir(environ: Mapping[str, str] | None = None) -> Path:
    env = os.environ if environ is None else environ
    raw = env.get("POKERGUAC_CHECKPOINT_DIR", "").strip()
    return Path(raw) if raw else DEFAULT_CHECKPOINT_DIR


def _env_log_dir(environ: Mapping[str, str] | None = None) -> Path:
    env = os.environ if environ is None else environ
    raw = env.get("POKERGUAC_LOG_DIR", "").strip()
    return Path(raw) if raw else DEFAULT_LOG_DIR


def _env_admin_token(environ: Mapping[str, str] | None = None) -> str:
    env = os.environ if environ is None else environ
    raw = env.get("POKERGUAC_ADMIN_TOKEN", "").strip()
    return raw if raw else secrets.token_urlsafe(32)


def write_admin_token_file(token: str, path: Path) -> None:
    """Atomically write ``token`` to ``path`` with strict ``0o600`` owner-only permissions.

    Creates parent directories as needed. The token is written to a sibling temp file whose
    mode is forced to ``0o600`` via ``fchmod`` *before* any bytes are written (so neither the
    umask nor a pre-existing file can expose it), then fsynced and ``os.replace``-d onto
    ``path`` so readers only ever observe the old or the complete new token.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.parent / f".{path.name}.{os.getpid()}.{secrets.token_hex(8)}.tmp"
    fd = os.open(str(tmp_path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        try:
            os.fchmod(fd, 0o600)
            data = token.encode("utf-8")
            written = 0
            while written < len(data):
                written += os.write(fd, data[written:])
            os.fsync(fd)
        finally:
            os.close(fd)
        os.replace(str(tmp_path), str(path))
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def _env_default_shot_clock_sec(environ: Mapping[str, str] | None = None) -> int:
    env = os.environ if environ is None else environ
    raw = env.get("POKERGUAC_DEFAULT_SHOT_CLOCK_SEC", "").strip()
    if not raw:
        return DEFAULT_SHOT_CLOCK_SEC
    return int(raw)


@dataclass
class AppConfig:
    """Environment-driven application configuration for server host, paths, and tokens."""

    host: str = field(default_factory=_env_host)
    port: int = field(default_factory=_env_port)
    checkpoint_dir: Path = field(default_factory=_env_checkpoint_dir)
    log_dir: Path = field(default_factory=_env_log_dir)
    admin_token: str = field(default_factory=_env_admin_token)
    default_shot_clock_sec: int = field(default_factory=_env_default_shot_clock_sec)

    def __post_init__(self) -> None:
        self.host = str(self.host).strip() or DEFAULT_HOST
        if isinstance(self.port, bool):
            raise ValueError("port must be an integer")
        self.port = int(self.port)
        if not (0 <= self.port <= 65535):
            raise ValueError(f"port must be in 0..65535, got {self.port}")

        self.checkpoint_dir = Path(self.checkpoint_dir)
        self.log_dir = Path(self.log_dir)

        token_str = str(self.admin_token).strip() if self.admin_token is not None else ""
        self.admin_token = token_str if token_str else secrets.token_urlsafe(32)

        if isinstance(self.default_shot_clock_sec, bool):
            raise ValueError("default_shot_clock_sec must be an integer")
        self.default_shot_clock_sec = int(self.default_shot_clock_sec)
        if self.default_shot_clock_sec < 0:
            raise ValueError(
                f"default_shot_clock_sec must be >= 0, got {self.default_shot_clock_sec}"
            )

    @classmethod
    def from_env(cls, environ: Mapping[str, str] | None = None) -> AppConfig:
        """Load an ``AppConfig`` from ``environ`` (defaults to ``os.environ``)."""
        return cls(
            host=_env_host(environ),
            port=_env_port(environ),
            checkpoint_dir=_env_checkpoint_dir(environ),
            log_dir=_env_log_dir(environ),
            admin_token=_env_admin_token(environ),
            default_shot_clock_sec=_env_default_shot_clock_sec(environ),
        )


__all__ = [
    "DEFAULT_HOST",
    "DEFAULT_PORT",
    "DEFAULT_CHECKPOINT_DIR",
    "DEFAULT_LOG_DIR",
    "DEFAULT_SHOT_CLOCK_SEC",
    "AppConfig",
    "write_admin_token_file",
]
