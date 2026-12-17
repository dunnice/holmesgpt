import copy
import logging
import os
import threading
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple

import requests
from pydantic import BaseModel, Field, ValidationError

if TYPE_CHECKING:
    from holmes.config import Config
    from holmes.core.supabase_dal import SupabaseDal

logger = logging.getLogger(__name__)

# Hardcoded non-overridable security blacklist for dynamically injected configs.
# Neither admin-service nor an injected bundle may enable these toolsets.
MANDATORY_DISABLED_TOOLSETS: frozenset[str] = frozenset(
    {"bash", "internet", "kubectl-run"}
)

DEFAULT_POLL_INTERVAL_SECONDS = 30.0
DEFAULT_REQUEST_TIMEOUT_SECONDS = 10.0


class RuntimeConfigBundle(BaseModel):
    """Runtime configuration bundle injected from admin-service into memory."""

    config_version: str = Field(..., min_length=1)
    default_model: Optional[str] = None
    models: Dict[str, Dict[str, Any]] = Field(default_factory=dict)
    toolsets: Dict[str, Dict[str, Any]] = Field(default_factory=dict)
    mcp_servers: Dict[str, Dict[str, Any]] = Field(default_factory=dict)
    disabled_toolsets: List[str] = Field(default_factory=list)


def is_admin_service_config_source() -> bool:
    """Return True when HolmesGPT is configured to hydrate from admin-service."""
    return os.environ.get("HOLMES_CONFIG_SOURCE", "").strip().lower() == "admin_service"


def format_safe_validation_error(exc: ValidationError) -> str:
    """Format Pydantic validation errors without exposing input values/secrets."""
    parts = []
    for err in exc.errors():
        loc = ".".join(str(item) for item in err.get("loc", ()))
        msg = err.get("msg", "invalid value")
        parts.append(f"{loc}: {msg}" if loc else msg)
    return "; ".join(parts) or "Invalid runtime config bundle"


def _is_database_toolset(name: str, entry: Dict[str, Any]) -> bool:
    toolset_type = str(entry.get("type", "")).strip().lower()
    normalized_name = name.strip().lower()
    return (
        toolset_type == "database"
        or normalized_name == "database"
        or normalized_name.startswith("database/")
    )


def sanitize_injected_toolsets(
    toolsets: Optional[Dict[str, Dict[str, Any]]],
    mcp_servers: Optional[Dict[str, Dict[str, Any]]],
    disabled_toolsets: Optional[List[str]],
) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Dict[str, Any]], List[str]]:
    """Apply mandatory security restrictions to injected toolsets and MCP servers.

    - Merges caller-supplied disabled_toolsets with MANDATORY_DISABLED_TOOLSETS.
    - Removes any disabled entry from mcp_servers.
    - Forces every database toolset to read_only=True.
    - Forces every disabled toolset to {"enabled": False}, overriding any incoming config.
    """
    effective_disabled: set[str] = set(MANDATORY_DISABLED_TOOLSETS) | {
        s.strip() for s in (disabled_toolsets or []) if isinstance(s, str) and s.strip()
    }

    effective_toolsets: Dict[str, Dict[str, Any]] = copy.deepcopy(toolsets or {})
    effective_mcp_servers: Dict[str, Dict[str, Any]] = copy.deepcopy(mcp_servers or {})

    # Remove disabled names (including whitespace-padded variants) from mcp_servers.
    for key in list(effective_mcp_servers.keys()):
        if key in effective_disabled or key.strip() in effective_disabled:
            effective_mcp_servers.pop(key, None)

    # Remove whitespace-padded disabled variants from toolsets before normalizing.
    for key in list(effective_toolsets.keys()):
        if key in effective_disabled or key.strip() in effective_disabled:
            effective_toolsets.pop(key, None)

    # Enforce read_only=True for all injected database toolsets.
    for name, entry in effective_toolsets.items():
        if not isinstance(entry, dict):
            continue
        if _is_database_toolset(name, entry):
            config_section = entry.get("config")
            if isinstance(config_section, dict):
                config_section["read_only"] = True
            else:
                entry["config"] = {"read_only": True}
            if "read_only" in entry:
                entry["read_only"] = True

    # Force every mandatory and requested disabled toolset off.
    for name in effective_disabled:
        effective_toolsets[name] = {"enabled": False}

    return effective_toolsets, effective_mcp_servers, sorted(effective_disabled)


def _resolve_poll_interval(poll_interval_seconds: Optional[float]) -> float:
    if poll_interval_seconds is not None:
        return (
            float(poll_interval_seconds)
            if float(poll_interval_seconds) > 0
            else DEFAULT_POLL_INTERVAL_SECONDS
        )
    raw = os.environ.get("HOLMES_CONFIG_POLL_INTERVAL_SECONDS", "").strip()
    if not raw:
        return DEFAULT_POLL_INTERVAL_SECONDS
    try:
        value = float(raw)
        if value > 0:
            return value
    except ValueError:
        pass
    logger.warning(
        "Invalid HOLMES_CONFIG_POLL_INTERVAL_SECONDS=%r; falling back to %.1fs",
        raw,
        DEFAULT_POLL_INTERVAL_SECONDS,
    )
    return DEFAULT_POLL_INTERVAL_SECONDS


class AdminConfigClient:
    """Pulls and polls runtime configuration bundles from admin-service."""

    def __init__(
        self,
        admin_service_url: Optional[str] = None,
        internal_token: Optional[str] = None,
        poll_interval_seconds: Optional[float] = None,
        request_timeout_seconds: float = DEFAULT_REQUEST_TIMEOUT_SECONDS,
    ) -> None:
        raw_url = (
            admin_service_url
            if admin_service_url is not None
            else os.environ.get("ADMIN_SERVICE_URL", "")
        )
        raw_token = (
            internal_token
            if internal_token is not None
            else os.environ.get("INTERNAL_GATEWAY_TOKEN", "")
        )
        self.admin_service_url: str = raw_url.strip().rstrip("/")
        self.internal_token: str = raw_token.strip()
        self.poll_interval_seconds: float = _resolve_poll_interval(poll_interval_seconds)
        self.request_timeout_seconds: float = float(request_timeout_seconds)

        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def _build_headers(self) -> Dict[str, str]:
        if self.internal_token:
            return {"X-VAIOps-Internal-Token": self.internal_token}
        return {}

    def fetch_and_apply_once(
        self, config: "Config", dal: Optional["SupabaseDal"] = None
    ) -> Optional[dict]:
        """Fetch full runtime bundle from admin-service and atomically apply in memory."""
        if not self.admin_service_url:
            logger.warning(
                "ADMIN_SERVICE_URL is not configured; skipping runtime config bundle fetch"
            )
            return None

        url = f"{self.admin_service_url}/api/internal/holmes/runtime-bundle"
        try:
            response = requests.get(
                url,
                headers=self._build_headers(),
                timeout=self.request_timeout_seconds,
            )
            response.raise_for_status()
            payload = response.json()
            bundle = RuntimeConfigBundle.model_validate(payload)
            summary = config.apply_injected_bundle(bundle, dal=dal)
            logger.info(
                "Applied runtime config bundle version=%s models=%d toolsets_enabled=%d/%d",
                summary.get("config_version"),
                summary.get("models_loaded", 0),
                summary.get("toolsets_enabled", 0),
                summary.get("toolsets_total", 0),
            )
            return summary
        except requests.RequestException as exc:
            status_code = (
                exc.response.status_code if getattr(exc, "response", None) is not None else None
            )
            logger.warning(
                "Failed to fetch runtime config bundle from admin-service (%s, status=%s); "
                "preserving existing in-memory config",
                type(exc).__name__,
                status_code,
            )
            return None
        except ValidationError as exc:
            logger.warning(
                "Rejected invalid runtime config bundle from admin-service (%s); "
                "preserving existing in-memory config",
                format_safe_validation_error(exc),
            )
            return None
        except Exception as exc:
            logger.warning(
                "Failed to apply runtime config bundle (%s); "
                "preserving existing in-memory config",
                type(exc).__name__,
            )
            return None

    def poll_version_once(
        self, config: "Config", dal: Optional["SupabaseDal"] = None
    ) -> bool:
        """Check remote config_version and fetch+apply when changed or uninitialized."""
        if not self.admin_service_url:
            return False

        url = f"{self.admin_service_url}/api/internal/holmes/config-version"
        try:
            response = requests.get(
                url,
                headers=self._build_headers(),
                timeout=self.request_timeout_seconds,
            )
            response.raise_for_status()
            data = response.json()
            remote_version = (
                data.get("config_version") if isinstance(data, dict) else None
            )
            if not isinstance(remote_version, str) or not remote_version.strip():
                logger.warning(
                    "Admin-service config-version response missing valid config_version"
                )
                return False

            remote_version = remote_version.strip()
            if (not config.initial_injection_complete) or (
                remote_version != config.injected_config_version
            ):
                logger.info(
                    "Detected runtime config version change: local=%s remote=%s",
                    config.injected_config_version,
                    remote_version,
                )
                return self.fetch_and_apply_once(config, dal=dal) is not None
            return False
        except requests.RequestException as exc:
            status_code = (
                exc.response.status_code if getattr(exc, "response", None) is not None else None
            )
            logger.warning(
                "Failed to poll config version from admin-service (%s, status=%s)",
                type(exc).__name__,
                status_code,
            )
            return False
        except Exception as exc:
            logger.warning(
                "Unexpected error polling config version from admin-service (%s)",
                type(exc).__name__,
            )
            return False

    def _poll_loop(
        self, config: "Config", dal: Optional["SupabaseDal"] = None
    ) -> None:
        while not self._stop_event.wait(timeout=self.poll_interval_seconds):
            try:
                self.poll_version_once(config, dal=dal)
            except Exception as exc:
                logger.warning(
                    "Background config sync iteration failed (%s)",
                    type(exc).__name__,
                )

    def start_background_sync(
        self, config: "Config", dal: Optional["SupabaseDal"] = None
    ) -> None:
        """Start daemon polling thread to detect config version drift."""
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._poll_loop,
            args=(config, dal),
            daemon=True,
            name="admin-config-sync",
        )
        self._thread.start()

    def stop(self) -> None:
        """Stop the background polling thread cleanly."""
        self._stop_event.set()
        thread = self._thread
        if (
            thread is not None
            and thread.is_alive()
            and thread is not threading.current_thread()
        ):
            thread.join(timeout=5.0)
        self._thread = None
