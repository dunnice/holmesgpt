import logging
from typing import Any, Dict, Optional, Tuple

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ValidationError

from holmes.admin.remote_config import (
    RuntimeConfigBundle,
    format_safe_validation_error,
)
from holmes.config import Config
from holmes.core.supabase_dal import SupabaseDal
from holmes.core.tools_utils.tool_executor import ToolExecutor

admin_app = FastAPI()

_CONFIG: Optional[Config] = None
_DAL: Optional[SupabaseDal] = None


def _require_init() -> Tuple[Config, SupabaseDal]:
    """Return (_CONFIG, _DAL) or raise 503 if init_admin_app hasn't run."""
    if _CONFIG is None or _DAL is None:
        raise HTTPException(status_code=503, detail="Admin app not initialized")
    return _CONFIG, _DAL


class ReloadResponse(BaseModel):
    status: str
    component: str
    detail: str = ""
    counts: Dict[str, int] = {}


def init_admin_app(main_app: FastAPI, config: Config, dal: SupabaseDal) -> None:
    """Register the admin sub-app on *main_app* under ``/api/admin``."""
    global _CONFIG, _DAL
    _CONFIG = config
    _DAL = dal
    main_app.mount("/api/admin", admin_app)


def _build_toolset_counts(config: Config, executor: ToolExecutor) -> Dict[str, int]:
    """Return total and enabled toolset counts plus available skills from the skill catalog."""
    total = len(executor.toolsets)
    enabled = len(executor.enabled_toolsets)
    catalog = config.get_skill_catalog()
    skills_count = len(catalog.list_available_skills()) if catalog else 0
    return {"toolsets_total": total, "toolsets_enabled": enabled, "skills": skills_count}


def _reload_and_rebuild_toolsets() -> ToolExecutor:
    """Re-read the config file and rebuild the tool executor."""
    config, _ = _require_init()
    config.reload_toolsets()
    return config.create_server_tool_executor(_DAL)


@admin_app.post("/reload/toolsets", response_model=ReloadResponse)
def reload_toolsets() -> ReloadResponse:
    """Reload toolset configuration from disk."""
    try:
        executor = _reload_and_rebuild_toolsets()
        config, _ = _require_init()
        counts = _build_toolset_counts(config, executor)
        return ReloadResponse(
            status="ok",
            component="toolsets",
            detail=f"{counts['toolsets_total']} toolsets loaded, {counts['toolsets_enabled']} enabled, {counts['skills']} skills",
            counts=counts,
        )
    except Exception as e:
        logging.error("Failed to reload toolsets", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e)) from e


@admin_app.post("/reload/models", response_model=ReloadResponse)
def reload_models() -> ReloadResponse:
    """Reload the LLM model registry from disk."""
    try:
        config, _ = _require_init()
        result = config.reload_models()
        model_count = result.get("models_loaded", 0)
        return ReloadResponse(
            status="ok",
            component="models",
            detail=f"{model_count} models loaded",
            counts={"models_loaded": model_count},
        )
    except Exception as e:
        logging.error("Failed to reload models", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e)) from e


@admin_app.post("/reload", response_model=ReloadResponse)
def reload_all() -> ReloadResponse:
    """Reload both toolsets and models in one call."""
    try:
        config, _ = _require_init()
        executor = _reload_and_rebuild_toolsets()
        model_result = config.reload_models()

        counts = _build_toolset_counts(config, executor)
        counts["models_loaded"] = model_result.get("models_loaded", 0)
        return ReloadResponse(
            status="ok",
            component="all",
            detail=(
                f"{counts['toolsets_total']} toolsets ({counts['toolsets_enabled']} enabled), "
                f"{counts['skills']} skills, {counts['models_loaded']} models"
            ),
            counts=counts,
        )
    except Exception as e:
        logging.error("Failed to reload all config", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e)) from e


@admin_app.post("/inject")
def inject_config(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Atomically inject runtime models, toolsets, and MCP servers into memory."""
    config, dal = _require_init()
    try:
        bundle = RuntimeConfigBundle.model_validate(payload)
        return config.apply_injected_bundle(bundle, dal=dal)
    except ValidationError as e:
        safe_detail = format_safe_validation_error(e)
        logging.warning("Rejected invalid injected config bundle: %s", safe_detail)
        raise HTTPException(status_code=400, detail=safe_detail) from e
    except ValueError as e:
        logging.warning("Rejected invalid injected config bundle: %s", e)
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:
        logging.error(
            "Failed to apply injected config bundle (%s)", type(e).__name__
        )
        raise HTTPException(
            status_code=500, detail="Failed to apply runtime config bundle"
        ) from e


@admin_app.get("/config-version")
def get_config_version() -> Dict[str, Any]:
    """Return active injected config version, readiness state, and toolset statuses."""
    config, _ = _require_init()
    return {
        "config_version": config.injected_config_version,
        "initial_injection_complete": config.initial_injection_complete,
        "models_loaded": len(config.llm_model_registry.models),
        "toolsets": config.injected_toolsets_status,
    }
