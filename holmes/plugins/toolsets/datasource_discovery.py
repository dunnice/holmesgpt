"""Cross-toolset datasource discovery for VAIOps (V0.3 S6).

`datasource_list` filters control-plane connectors by `resource_type` so Skills
can pick an `instance` code without knowing endpoints or credentials.
"""

from __future__ import annotations

import logging
from typing import Any, ClassVar, Dict, List, Optional, Tuple, Type

from pydantic import ConfigDict, Field

from holmes.core.tools import (
    CallablePrerequisite,
    StructuredToolResult,
    StructuredToolResultStatus,
    Tool,
    ToolInvokeContext,
    ToolParameter,
    Toolset,
    ToolsetTag,
)
from holmes.plugins.toolsets.utils import toolset_name_for_one_liner
from holmes.utils.pydantic_utils import ToolsetConfig

logger = logging.getLogger(__name__)


class DatasourceDiscoveryConfig(ToolsetConfig):
    connectors: List[Dict[str, Any]] = Field(
        default_factory=list,
        title="Connectors",
        description=(
            "Safe connector catalog entries: name (instance code), resource_type, "
            "display_name, for_skill. No credentials or connection URLs."
        ),
    )


class DatasourceListTool(Tool):
    def __init__(self, toolset: "DatasourceDiscoveryToolset"):
        super().__init__(
            name="datasource_list",
            description=(
                "List managed datasources (connectors) available to this Holmes "
                "runtime. Pass resource_type to filter (e.g. mongodb, mysql, "
                "postgresql, doris, prometheus, elasticsearch). Omit resource_type "
                "to see available types and counts. Returns connector codes for use "
                "as the `instance` parameter on query tools."
            ),
            parameters={
                "resource_type": ToolParameter(
                    description=(
                        "Optional connector type filter (exact match, case-insensitive). "
                        "Examples: mongodb, mysql, postgresql, doris, prometheus."
                    ),
                    type="string",
                    required=False,
                ),
            },
        )
        self._toolset = toolset

    def _invoke(self, params: dict, context: ToolInvokeContext) -> StructuredToolResult:
        connectors = list(self._toolset.connectors)
        requested = str(params.get("resource_type") or "").strip().lower()

        if not requested:
            counts: Dict[str, int] = {}
            for c in connectors:
                rt = str(c.get("resource_type") or "").strip().lower() or "unknown"
                counts[rt] = counts.get(rt, 0) + 1
            types = [
                {"resource_type": rt, "count": n}
                for rt, n in sorted(counts.items(), key=lambda x: x[0])
            ]
            return StructuredToolResult(
                status=StructuredToolResultStatus.SUCCESS,
                data={
                    "mode": "types",
                    "types": types,
                    "hint": (
                        "Call datasource_list again with resource_type set to one of "
                        "the types above to list connector codes."
                    ),
                },
                params=params,
            )

        matched = []
        for c in connectors:
            if str(c.get("resource_type") or "").strip().lower() != requested:
                continue
            entry = {
                "name": c.get("name"),
                "resource_type": c.get("resource_type"),
                "display_name": c.get("display_name"),
                "for_skill": c.get("for_skill"),
                "healthy": c.get("healthy"),
                "status": c.get("status") or "unknown",
            }
            if c.get("reason"):
                entry["reason"] = c.get("reason")
            matched.append(entry)
        if not matched:
            return StructuredToolResult(
                status=StructuredToolResultStatus.SUCCESS,
                data={
                    "mode": "connectors",
                    "resource_type": requested,
                    "connectors": [],
                    "message": f"No connectors registered for resource_type={requested}",
                },
                params=params,
            )
        return StructuredToolResult(
            status=StructuredToolResultStatus.SUCCESS,
            data={
                "mode": "connectors",
                "resource_type": requested,
                "connectors": matched,
            },
            params=params,
        )

    def get_parameterized_one_liner(self, params: Dict) -> str:
        rt = str(params.get("resource_type") or "").strip() or "all-types"
        return f"{toolset_name_for_one_liner(self._toolset.name)}: list({rt})"


class DatasourceDiscoveryToolset(Toolset):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    config_classes: ClassVar[list[Type[DatasourceDiscoveryConfig]]] = [
        DatasourceDiscoveryConfig
    ]

    def __init__(self):
        super().__init__(
            name="datasource_discovery",
            description=(
                "Discover VAIOps connectors by type for Skill-driven multi-source "
                "investigations (datasource_list)."
            ),
            enabled=False,
            tools=[DatasourceListTool(self)],
            tags=[ToolsetTag.CORE],
            prerequisites=[CallablePrerequisite(callable=self.prerequisites_callable)],
            docs_url="",
            icon_url="",
        )
        self._connectors: List[Dict[str, Any]] = []
        self.llm_instructions = (
            "When the user or Skill does not name a connector, call "
            "`datasource_list` to discover candidates by `resource_type`, then "
            "call query tools with `instance` set to the connector `name`."
        )

    @property
    def connectors(self) -> List[Dict[str, Any]]:
        return self._connectors

    def prerequisites_callable(self, config: Dict[str, Any]) -> Tuple[bool, str]:
        try:
            cfg = DatasourceDiscoveryConfig(**(config or {}))
        except Exception as e:
            return False, f"Invalid datasource_discovery config: {e}"
        cleaned: List[Dict[str, Any]] = []
        for raw in cfg.connectors or []:
            if not isinstance(raw, dict):
                continue
            name = str(raw.get("name") or "").strip()
            if not name:
                continue
            entry = {
                "name": name,
                "resource_type": str(raw.get("resource_type") or "").strip().lower(),
                "display_name": str(raw.get("display_name") or "").strip(),
                "status": str(raw.get("status") or "unknown").strip().lower()
                or "unknown",
            }
            if "healthy" in raw:
                entry["healthy"] = bool(raw.get("healthy"))
            for_skill = str(raw.get("for_skill") or "").strip()
            if for_skill:
                entry["for_skill"] = for_skill
            reason = str(raw.get("reason") or "").strip()
            if reason:
                entry["reason"] = reason
            cleaned.append(entry)
        self._connectors = cleaned
        self.config = cfg
        if not cleaned:
            return True, "datasource_discovery loaded with 0 connectors"
        return True, f"datasource_discovery loaded with {len(cleaned)} connectors"

    def enrich_load_status(self, by_name: Dict[str, Dict[str, Any]]) -> None:
        """Overlay engine per-instance health onto the safe connector catalog."""
        for entry in self._connectors:
            name = str(entry.get("name") or "")
            info = by_name.get(name) if by_name else None
            if not info:
                entry.setdefault("status", "unknown")
                continue
            healthy = bool(info.get("healthy", True))
            entry["healthy"] = healthy
            entry["status"] = "healthy" if healthy else "offline"
            reason = str(info.get("reason") or "").strip()
            if reason:
                entry["reason"] = reason
            elif "reason" in entry and healthy:
                entry.pop("reason", None)
