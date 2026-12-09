"""Pinned, isolated CodeAF installation using only the standard library."""

from __future__ import annotations

import hashlib
import logging
import os
import platform
import shutil
import tempfile
import urllib.request
from collections.abc import Mapping
from pathlib import Path

CODEAF_VERSION = "v0.8.4"
CODEAF_BASE_URL = (
    f"https://github.com/Agent-Field/CodeAF/releases/download/{CODEAF_VERSION}"
)
CODEAF_SHA256 = {
    "codeaf-darwin-amd64": "9a8db2d6cdb01affd5eab5d0259d2a8b773d2e7939ee3c519ee46eadff2b268d",
    "codeaf-darwin-arm64": "5ba7992a61d1bcd4e222ba5de96b8221dc3e664ede78baf8524a2cbcafdacf64",
    "codeaf-linux-amd64": "0af6241aa8822be7ed97c9cf14b302393ff0dbac481a74c213cceba94f2a4315",
    "codeaf-linux-arm64": "bf4c485c77d98a40c7163e9ccdd452d3c06065491d9b045f4e83fad4df13a39e",
    "codeaf-windows-amd64.exe": "e1701579bc0d26ba60bd4c11be9181592e85ed8071ef0ba3bff785f637b75b91",
    "codeaf-windows-arm64.exe": "a54b3019e8bdd32894a3bf1ab956e592697299ed8ce10ea405cd9f74f0b6b83c",
}
MAX_DOWNLOAD_BYTES = 128 * 1024 * 1024
logger = logging.getLogger("agentfield.harness.codeaf")


def truthy(value: str | None) -> bool:
    return bool(value and value.strip().lower() in {"1", "true", "yes", "on"})


def agentfield_home(env: Mapping[str, str] | None = None) -> Path:
    environment = os.environ if env is None else env
    return Path(environment.get("AGENTFIELD_HOME") or "~/.agentfield").expanduser()


def binary_name() -> str:
    return "codeaf.exe" if platform.system() == "Windows" else "codeaf"


def managed_paths(env: Mapping[str, str] | None = None) -> tuple[Path]:
    return (agentfield_home(env) / "bin" / binary_name(),)


def is_installed(binary: Path) -> bool:
    try:
        return (
            binary.is_file()
            and os.access(binary, os.X_OK)
            and (binary.parent / ".codeaf.version").read_text().strip()
            == CODEAF_VERSION
        )
    except (OSError, UnicodeError):
        return False


def find_managed_binary(env: Mapping[str, str] | None = None) -> str | None:
    (home,) = managed_paths(env)
    return str(home) if is_installed(home) else None


def find_codeaf_binary(env: Mapping[str, str] | None = None) -> str | None:
    """Lookup without downloading, with explicit overrides before the pin."""
    environment = os.environ if env is None else env
    override = environment.get("CODEAF_BIN")
    path = environment.get("PATH")
    if override:
        return shutil.which(override, path=path)
    return find_managed_binary(environment) or shutil.which("codeaf", path=path)


def default_state_directory(env: Mapping[str, str]) -> str:
    """Create isolated state best-effort; let CodeAF report write failures."""
    home = agentfield_home(env) / "codeaf"
    try:
        home.mkdir(parents=True, exist_ok=True)
    except OSError:
        pass
    return str(home)


def release_asset() -> str | None:
    system = platform.system().lower()
    machine = platform.machine().lower()
    arch = {
        "x86_64": "amd64",
        "amd64": "amd64",
        "aarch64": "arm64",
        "arm64": "arm64",
    }.get(machine)
    suffix = ".exe" if system == "windows" else ""
    asset = f"codeaf-{system}-{arch}{suffix}"
    return asset if asset in CODEAF_SHA256 else None


def install_codeaf() -> str | None:
    """Download and verify the pin in AgentField's bin directory."""
    if any(
        truthy(os.environ.get(key))
        for key in ("AGENTFIELD_SKIP_CODEAF", "AGENTFIELD_SKIP_AFORGE")
    ):
        return None
    installed = find_managed_binary()
    if installed:
        return installed
    asset = release_asset()
    if asset is None:
        return None

    (target,) = managed_paths()
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        fd, temporary = tempfile.mkstemp(prefix=".codeaf-", dir=target.parent)
    except OSError as exc:
        raise OSError(f"cannot install CodeAF into {target.parent}: {exc}") from exc

    logger.info("downloading CodeAF %s (~70 MB) to %s", CODEAF_VERSION, target)
    base = os.environ.get("AGENTFIELD_CODEAF_BASE_URL", CODEAF_BASE_URL).rstrip("/")
    digest = hashlib.sha256()
    try:
        with os.fdopen(fd, "wb") as output:
            # Refresh proxy configuration for each attempt rather than retaining
            # urllib's process-global opener from an earlier environment.
            opener = urllib.request.build_opener()
            with opener.open(f"{base}/{asset}", timeout=60) as response:
                total = 0
                while chunk := response.read(
                    min(1024 * 1024, MAX_DOWNLOAD_BYTES - total + 1)
                ):
                    total += len(chunk)
                    if total > MAX_DOWNLOAD_BYTES:
                        raise ValueError("CodeAF download exceeds 128 MiB size limit")
                    digest.update(chunk)
                    output.write(chunk)
        if digest.hexdigest() != CODEAF_SHA256[asset]:
            raise ValueError(f"CodeAF SHA-256 mismatch for {asset}")
        os.chmod(temporary, 0o755)
        try:
            os.replace(temporary, target)
        except OSError:
            if platform.system() != "Windows" or not is_installed(target):
                raise
        # Only a verified, executable binary may receive the version marker.
        (target.parent / ".codeaf.version").write_text(f"{CODEAF_VERSION}\n")
        return str(target)
    finally:
        Path(temporary).unlink(missing_ok=True)
