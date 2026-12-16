import json
import os
import re
import sys
import urllib.error
import urllib.request
from pathlib import Path

from PySide6.QtCore import QSettings

APP_NAME = "DRW Ballooning"
APP_VERSION = "1.2.0"
APP_REPO_URL = "https://github.com/zazagiki/drw_balloon"
APP_RELEASES_URL = f"{APP_REPO_URL}/releases"
APP_RELEASES_API_URL = "https://api.github.com/repos/zazagiki/drw_balloon/releases?per_page=10"
APP_LICENSE = "GNU General Public License v3.0 (GPLv3)"

ANGLES = [0, 45, 90, 135, 180, 225, 270, 315]
DIAMETER_PRESETS = [14, 16, 18, 20, 22, 24, 26, 28, 32, 36, 48, 60, 72, 96, 120, 150, 200, 250, 300, 400]
MAX_RECENT_FILES = 10
SUPPORTED_DROP_EXTS = {".pdf", ".png", ".tif", ".tiff", ".jpg", ".jpeg", ".bmp", ".bproj"}


def get_app_dir() -> Path:
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent.parent


def get_assets_dir() -> Path:
    if getattr(sys, "frozen", False):
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass:
            return Path(meipass) / "assets"
    return get_app_dir() / "assets"


def _is_dir_writable(path: Path) -> bool:
    try:
        probe = path / ".drw_write_test"
        probe.write_bytes(b"")
        probe.unlink(missing_ok=True)
        return True
    except OSError:
        return False


def get_app_settings() -> QSettings:
    """Přenosné INI nastavení ve složce aplikace, s fallbackem do %APPDATA% při read-only instalaci."""
    app_dir = get_app_dir()
    local_ini = app_dir / "settings.ini"
    if not getattr(sys, "frozen", False) or _is_dir_writable(app_dir):
        return QSettings(str(local_ini), QSettings.Format.IniFormat)

    appdata = os.environ.get("APPDATA")
    fallback_dir = (Path(appdata) / "DRW_Ballooning") if appdata else (Path.home() / ".drw_ballooning")
    fallback_dir.mkdir(parents=True, exist_ok=True)
    fallback_ini = fallback_dir / "settings.ini"
    if not fallback_ini.exists() and local_ini.is_file():
        try:
            fallback_ini.write_bytes(local_ini.read_bytes())
        except OSError:
            pass
    return QSettings(str(fallback_ini), QSettings.Format.IniFormat)


def natural_sort_key(text: str):
    """Přirozené řazení textů značek (např. 1, 2, 10 místo 1, 10, 2)."""
    return [int(part) if part.isdigit() else part.lower() for part in re.split(r"(\d+)", text)]


def step_diameter_preset(current: float, direction: int) -> int:
    """Vrátí nejbližší vyšší (direction > 0) nebo nižší (direction < 0) standardní průměr z řady."""
    if direction > 0:
        for val in DIAMETER_PRESETS:
            if val > current + 1e-6:
                return val
        return DIAMETER_PRESETS[-1]
    for val in reversed(DIAMETER_PRESETS):
        if val < current - 1e-6:
            return val
    return DIAMETER_PRESETS[0]


_PRERELEASE_RANKS: dict[str, int] = {
    "dev": -1,
    "alpha": 0,
    "a": 0,
    "beta": 1,
    "b": 1,
    "rc": 2,
}


def parse_version_key(version_str: str) -> tuple[tuple[int, int, int], int, int, str]:
    """Převede verzi (např. 'v1.1.0-beta.3' nebo '1.0') na porovnatelný klíč."""
    cleaned = version_str.strip()
    if cleaned.lower().startswith("v"):
        cleaned = cleaned[1:]
    m = re.match(
        r"^(\d+)(?:\.(\d+))?(?:\.(\d+))?(?:[-._]?(dev|alpha|a|beta|b|rc)[._-]?(\d*))?(.*)$",
        cleaned,
        re.IGNORECASE,
    )
    if not m:
        return ((0, 0, 0), -2, 0, cleaned.lower())
    major = int(m.group(1) or 0)
    minor = int(m.group(2) or 0)
    patch = int(m.group(3) or 0)
    pre_label = (m.group(4) or "").lower()
    pre_num = int(m.group(5) or 0) if pre_label else 0
    rest = (m.group(6) or "").strip().lower()
    if pre_label:
        rank = _PRERELEASE_RANKS.get(pre_label, 0)
    else:
        rank = 3  # Finální verze má vyšší prioritu než alpha/beta/rc
    return ((major, minor, patch), rank, pre_num, rest)


def check_latest_release(timeout: float = 8.0) -> dict:
    """
    Dotáže GitHub Releases API a porovná nejnovější publikované vydání (včetně pre-release)
    s aktuální verzí APP_VERSION. Vrací slovník se statusem ('update' | 'up_to_date' | 'error').
    """
    current_tag = f"v{APP_VERSION.lstrip('vV')}"
    current_key = parse_version_key(current_tag)

    req = urllib.request.Request(
        APP_RELEASES_API_URL,
        headers={
            "Accept": "application/vnd.github+json",
            "User-Agent": f"DRW-Ballooning/{APP_VERSION}",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8", errors="replace"))
    except urllib.error.HTTPError as exc:
        return {"status": "error", "current": current_tag, "error": f"HTTP {exc.code} ({exc.reason})"}
    except urllib.error.URLError as exc:
        reason = getattr(exc, "reason", exc)
        return {"status": "error", "current": current_tag, "error": str(reason)}
    except Exception as exc:
        return {"status": "error", "current": current_tag, "error": str(exc)}

    if not isinstance(payload, list):
        return {"status": "error", "current": current_tag, "error": "Unexpected GitHub API response."}

    best_release = None
    best_key = None
    for rel in payload:
        if not isinstance(rel, dict) or rel.get("draft"):
            continue
        tag = str(rel.get("tag_name") or "").strip()
        if not tag:
            continue
        key = parse_version_key(tag)
        if best_key is None or key > best_key:
            best_key = key
            best_release = rel

    if best_release is None or best_key is None:
        return {
            "status": "up_to_date",
            "current": current_tag,
            "latest": current_tag,
            "url": APP_RELEASES_URL,
        }

    latest_tag = str(best_release.get("tag_name") or current_tag).strip()
    release_url = str(best_release.get("html_url") or APP_RELEASES_URL).strip()
    is_prerelease = bool(best_release.get("prerelease", False))

    if best_key > current_key:
        return {
            "status": "update",
            "current": current_tag,
            "latest": latest_tag,
            "url": release_url,
            "prerelease": is_prerelease,
        }
    return {
        "status": "up_to_date",
        "current": current_tag,
        "latest": latest_tag,
        "url": release_url,
        "prerelease": is_prerelease,
    }