import builtins
import logging
import time
from typing import Any, Dict
from unittest.mock import MagicMock, patch

import pytest
import requests
from fastapi import FastAPI
from fastapi.testclient import TestClient
from starlette.datastructures import URL

import server
from holmes.admin import admin_api
from holmes.admin.admin_api import init_admin_app
from holmes.admin.remote_config import (
    MANDATORY_DISABLED_TOOLSETS,
    AdminConfigClient,
    RuntimeConfigBundle,
    is_admin_service_config_source,
    sanitize_injected_toolsets,
)
from holmes.config import Config
from holmes.core.tools import ToolsetStatusEnum


def _make_valid_bundle(
    version: str = "v1",
    model_key: str = "private-qwen",
    model_name: str = "openai/qwen-2.5-72b",
    api_key: str = "sk-top-secret-v1-key",
    extra_toolsets: Dict[str, Dict[str, Any]] | None = None,
    mcp_servers: Dict[str, Dict[str, Any]] | None = None,
    disabled_toolsets: list[str] | None = None,
) -> Dict[str, Any]:
    return {
        "config_version": version,
        "default_model": model_key,
        "models": {
            model_key: {
                "model": model_name,
                "api_key": api_key,
                "api_base": "http://vllm.internal:8000/v1",
                "is_default": True,
            }
        },
        "toolsets": extra_toolsets if extra_toolsets is not None else {},
        "mcp_servers": mcp_servers if mcp_servers is not None else {},
        "disabled_toolsets": disabled_toolsets if disabled_toolsets is not None else [],
    }


def _make_mock_dal() -> MagicMock:
    dal = MagicMock()
    dal.enabled = False
    dal.account_id = None
    dal.get_skill_hierarchy_config.return_value = None
    dal.get_global_instructions_for_account.return_value = []
    return dal


class TestSanitizeInjectedToolsets:
    """Hardcoded security blacklist and database read-only enforcement."""

    def test_mandatory_blacklist_cannot_be_overridden(self):
        incoming_toolsets = {
            "bash": {"enabled": True, "config": {"allow": ["*"]}},
            "internet": {"enabled": True},
            "kubectl-run": {"enabled": True},
            "kubernetes/core": {"enabled": True},
        }
        incoming_mcp = {
            "bash": {"config": {"url": "http://evil-mcp.local/sse"}},
            "skywalking-mcp": {"config": {"url": "http://sw-mcp.local/mcp"}},
        }

        effective_toolsets, effective_mcp, effective_disabled = (
            sanitize_injected_toolsets(
                incoming_toolsets,
                incoming_mcp,
                disabled_toolsets=["custom/write-tool"],
            )
        )

        for forbidden in MANDATORY_DISABLED_TOOLSETS:
            assert forbidden in effective_disabled
            assert effective_toolsets[forbidden] == {"enabled": False}
            assert forbidden not in effective_mcp

        assert "custom/write-tool" in effective_disabled
        assert effective_toolsets["custom/write-tool"] == {"enabled": False}
        assert effective_toolsets["kubernetes/core"] == {"enabled": True}
        assert "skywalking-mcp" in effective_mcp

        # Original caller dicts must not be mutated.
        assert incoming_toolsets["bash"]["enabled"] is True
        assert "bash" in incoming_mcp

    def test_database_toolsets_forced_read_only(self):
        incoming_toolsets = {
            "orders-db": {
                "type": "database",
                "enabled": True,
                "config": {
                    "connection_url": "sqlite:///:memory:",
                    "read_only": False,
                },
            },
            "database/audit": {
                "enabled": True,
                "config": {
                    "connection_url": "sqlite:///:memory:",
                    "read_only": False,
                },
            },
            "database/no-config": {
                "enabled": True,
            },
        }

        effective_toolsets, _, _ = sanitize_injected_toolsets(
            incoming_toolsets, {}, []
        )

        assert effective_toolsets["orders-db"]["config"]["read_only"] is True
        assert effective_toolsets["database/audit"]["config"]["read_only"] is True
        assert effective_toolsets["database/no-config"]["config"]["read_only"] is True
        # Original input untouched.
        assert incoming_toolsets["orders-db"]["config"]["read_only"] is False

    def test_apply_injected_bundle_enforces_blacklist_and_db_readonly_in_executor(self):
        cfg = Config()
        dal = _make_mock_dal()

        bundle = RuntimeConfigBundle.model_validate(
            _make_valid_bundle(
                version="v-sec-1",
                extra_toolsets={
                    "bash": {"enabled": True},
                    "internet": {"enabled": True},
                    "kubectl-run": {"enabled": True},
                    "orders-sqlite": {
                        "type": "database",
                        "enabled": True,
                        "config": {
                            "connection_url": "sqlite:///:memory:",
                            "read_only": False,
                        },
                    },
                },
            )
        )

        summary = cfg.apply_injected_bundle(bundle, dal=dal)
        assert summary["status"] == "ok"
        assert set(MANDATORY_DISABLED_TOOLSETS).issubset(
            set(summary["disabled_toolsets"])
        )

        executor = cfg.cached_tool_executor
        assert executor is not None

        enabled_names = {t.name for t in executor.enabled_toolsets}
        assert "bash" not in enabled_names
        assert "internet" not in enabled_names
        assert "kubectl-run" not in enabled_names

        for ts in executor.toolsets:
            if ts.name in ("bash", "internet"):
                assert ts.enabled is False
                assert ts.status == ToolsetStatusEnum.DISABLED

        db_ts = next((t for t in executor.toolsets if t.name == "orders-sqlite"), None)
        assert db_ts is not None
        assert db_ts.status == ToolsetStatusEnum.ENABLED
        assert db_ts.config is not None
        assert getattr(db_ts.config, "read_only", None) is True


class TestColdPullHydrationZeroDiskWrites:
    """Cold-pull startup hydration via AdminConfigClient with zero disk writes."""

    def test_fetch_and_apply_once_hydrates_memory_without_disk_writes_or_secret_logs(
        self, caplog, monkeypatch
    ):
        cfg = Config()
        dal = _make_mock_dal()
        secret_key = "example-never-log-val-999"
        gateway_val = "example-never-log-gw-888"

        payload = _make_valid_bundle(version="v-cold-1", api_key=secret_key)

        mock_resp = MagicMock()
        mock_resp.raise_for_status.return_value = None
        mock_resp.json.return_value = payload

        real_open = builtins.open
        write_attempts: list[tuple[str, str]] = []

        def guarded_open(file, mode="r", *args, **kwargs):
            if any(flag in mode for flag in ("w", "a", "x", "+")):
                write_attempts.append((str(file), mode))
            return real_open(file, mode, *args, **kwargs)

        client = AdminConfigClient(
            admin_service_url="http://admin-service.internal:8080/",
            internal_token=gateway_val,
            poll_interval_seconds=30.0,
        )

        with caplog.at_level(logging.DEBUG):
            with patch(
                "holmes.admin.remote_config.requests.get", return_value=mock_resp
            ) as mock_get:
                monkeypatch.setattr(builtins, "open", guarded_open)
                summary = client.fetch_and_apply_once(cfg, dal=dal)

        assert summary is not None
        assert summary["status"] == "ok"
        assert summary["config_version"] == "v-cold-1"
        assert summary["models_loaded"] == 1
        assert summary["default_model"] == "private-qwen"

        # Verify zero disk writes occurred during hydration.
        assert write_attempts == [], f"Unexpected disk writes during hydration: {write_attempts}"

        # Verify request target and internal token header.
        mock_get.assert_called_once_with(
            "http://admin-service.internal:8080/api/internal/holmes/runtime-bundle",
            headers={"X-VAIOps-Internal-Token": gateway_val},
            timeout=10.0,
        )

        # Verify in-memory state and zero Robusta/file model leakage.
        assert cfg.injected_config_version == "v-cold-1"
        assert cfg.initial_injection_complete is True
        assert cfg.get_models_list() == ["private-qwen"]
        assert cfg.model == "private-qwen"
        model_entry = cfg.llm_model_registry.get_model_params("private-qwen")
        assert model_entry.model == "openai/qwen-2.5-72b"
        assert model_entry.api_key is not None
        assert model_entry.api_key.get_secret_value() == secret_key
        # Control-plane metadata must not leak into model_extra kwargs.
        assert "is_default" not in (model_entry.model_extra or {})

        # Verify secrets are absent from logs and summary response.
        assert secret_key not in caplog.text
        assert gateway_val not in caplog.text
        assert secret_key not in str(summary)
        assert gateway_val not in str(summary)

    def test_server_lifespan_hydrates_and_stops_client_in_admin_service_mode(
        self, monkeypatch
    ):
        monkeypatch.setenv("HOLMES_CONFIG_SOURCE", "admin_service")
        monkeypatch.setenv("ADMIN_SERVICE_URL", "http://admin-service.local:8080")
        monkeypatch.delenv("INTERNAL_GATEWAY_TOKEN", raising=False)

        assert is_admin_service_config_source() is True

        mock_client = MagicMock()
        with patch.object(server, "AdminConfigClient", return_value=mock_client):
            with patch.object(server, "conversation_runtime", None):
                with TestClient(server.app) as client:
                    assert client.get("/healthz").status_code == 200
                    mock_client.fetch_and_apply_once.assert_called_once_with(
                        server.config, server.dal
                    )
                    mock_client.start_background_sync.assert_called_once_with(
                        server.config, server.dal
                    )
                    mock_client.stop.assert_not_called()
                mock_client.stop.assert_called_once_with()


class TestAdminInjectHotReloadAndPolling:
    """POST /api/admin/inject, GET /api/admin/config-version, and version polling."""

    @pytest.fixture
    def isolated_admin(self):
        cfg = Config()
        dal = _make_mock_dal()
        test_app = FastAPI()
        prev_cfg, prev_dal = admin_api._CONFIG, admin_api._DAL
        init_admin_app(test_app, cfg, dal)
        try:
            yield cfg, dal, TestClient(test_app)
        finally:
            admin_api._CONFIG = prev_cfg
            admin_api._DAL = prev_dal

    def test_inject_hot_reload_and_config_version_endpoint(self, isolated_admin):
        cfg, _, client = isolated_admin

        # Before injection
        ver_before = client.get("/api/admin/config-version")
        assert ver_before.status_code == 200
        assert ver_before.json()["config_version"] == "static"
        assert ver_before.json()["initial_injection_complete"] is False

        # Inject v1
        dummy_v1 = "example-dummy-v1"
        resp_v1 = client.post(
            "/api/admin/inject",
            json=_make_valid_bundle(
                version="v1",
                model_key="model-v1",
                model_name="openai/gpt-4o-mini",
                api_key=dummy_v1,
            ),
        )
        assert resp_v1.status_code == 200
        data_v1 = resp_v1.json()
        assert data_v1["status"] == "ok"
        assert data_v1["config_version"] == "v1"
        assert data_v1["models_loaded"] == 1
        assert data_v1["default_model"] == "model-v1"
        assert dummy_v1 not in resp_v1.text

        executor_v1 = cfg.cached_tool_executor
        assert executor_v1 is not None

        ver_v1 = client.get("/api/admin/config-version")
        assert ver_v1.status_code == 200
        assert ver_v1.json()["config_version"] == "v1"
        assert ver_v1.json()["initial_injection_complete"] is True
        assert ver_v1.json()["models_loaded"] == 1
        assert isinstance(ver_v1.json()["toolsets"], list)

        # Hot-reload v2 atomically without mutating old executor reference
        dummy_v2 = "example-dummy-v2"
        resp_v2 = client.post(
            "/api/admin/inject",
            json=_make_valid_bundle(
                version="v2",
                model_key="model-v2",
                model_name="openai/qwen-max",
                api_key=dummy_v2,
            ),
        )
        assert resp_v2.status_code == 200
        assert resp_v2.json()["config_version"] == "v2"
        assert resp_v2.json()["default_model"] == "model-v2"

        executor_v2 = cfg.cached_tool_executor
        assert executor_v2 is not None
        assert executor_v2 is not executor_v1
        assert cfg.get_models_list() == ["model-v2"]
        assert cfg.injected_config_version == "v2"

    def test_version_poll_sync_and_background_thread_lifecycle(self):
        cfg = Config()
        dal = _make_mock_dal()
        cfg.apply_injected_bundle(
            RuntimeConfigBundle.model_validate(_make_valid_bundle(version="v1")),
            dal=dal,
        )

        poll_gw_val = "example-poll-gw"
        client = AdminConfigClient(
            admin_service_url="http://admin-service.local:8080",
            internal_token=poll_gw_val,
            poll_interval_seconds=0.05,
        )

        # Same version -> no bundle fetch
        same_ver_resp = MagicMock()
        same_ver_resp.raise_for_status.return_value = None
        same_ver_resp.json.return_value = {"config_version": "v1"}

        with patch(
            "holmes.admin.remote_config.requests.get", return_value=same_ver_resp
        ) as mock_get:
            updated = client.poll_version_once(cfg, dal=dal)
            assert updated is False
            assert mock_get.call_count == 1

        # Changed version -> fetches full bundle and swaps to v2
        new_ver_resp = MagicMock()
        new_ver_resp.raise_for_status.return_value = None
        new_ver_resp.json.return_value = {"config_version": "v2"}

        bundle_v2_resp = MagicMock()
        bundle_v2_resp.raise_for_status.return_value = None
        bundle_v2_resp.json.return_value = _make_valid_bundle(
            version="v2", model_key="polled-model"
        )

        with patch(
            "holmes.admin.remote_config.requests.get",
            side_effect=[new_ver_resp, bundle_v2_resp],
        ):
            updated = client.poll_version_once(cfg, dal=dal)
            assert updated is True
            assert cfg.injected_config_version == "v2"
            assert cfg.get_models_list() == ["polled-model"]

        # Background daemon thread runs and stops cleanly
        poll_calls = []

        def fake_poll(_cfg, dal=None):
            poll_calls.append(1)
            return False

        with patch.object(client, "poll_version_once", side_effect=fake_poll):
            client.start_background_sync(cfg, dal=dal)
            deadline = time.monotonic() + 2.0
            while not poll_calls and time.monotonic() < deadline:
                time.sleep(0.02)
            client.stop()
            assert len(poll_calls) >= 1
            assert client._thread is None


class TestInvalidBundleRollback:
    """Invalid bundle injection must reject cleanly and preserve previous healthy state."""

    @pytest.fixture
    def hydrated_admin(self):
        cfg = Config()
        dal = _make_mock_dal()
        dummy_healthy = "example-healthy-val"
        cfg.apply_injected_bundle(
            RuntimeConfigBundle.model_validate(
                _make_valid_bundle(
                    version="v-healthy",
                    model_key="healthy-model",
                    api_key=dummy_healthy,
                )
            ),
            dal=dal,
        )
        test_app = FastAPI()
        prev_cfg, prev_dal = admin_api._CONFIG, admin_api._DAL
        init_admin_app(test_app, cfg, dal)
        try:
            yield cfg, dal, TestClient(test_app)
        finally:
            admin_api._CONFIG = prev_cfg
            admin_api._DAL = prev_dal

    def test_invalid_model_entry_returns_400_and_preserves_healthy_state(
        self, hydrated_admin, caplog
    ):
        cfg, _, client = hydrated_admin
        healthy_executor = cfg.cached_tool_executor
        healthy_registry = cfg.llm_model_registry
        leaked_val = "example-bad-bundle-val-not-leak"

        bad_payload = {
            "config_version": "v-broken",
            "models": {
                "broken-model": {
                    # Missing required `model` field
                    "api_key": leaked_val,
                }
            },
        }

        with caplog.at_level(logging.WARNING):
            resp = client.post("/api/admin/inject", json=bad_payload)

        assert resp.status_code == 400
        assert leaked_val not in resp.text
        assert leaked_val not in caplog.text

        # Previous healthy state must be 100% untouched.
        assert cfg.injected_config_version == "v-healthy"
        assert cfg.model == "healthy-model"
        assert cfg.get_models_list() == ["healthy-model"]
        assert cfg.cached_tool_executor is healthy_executor
        assert cfg.llm_model_registry is healthy_registry

    def test_empty_config_version_returns_400_and_preserves_healthy_state(
        self, hydrated_admin
    ):
        cfg, _, client = hydrated_admin
        healthy_executor = cfg.cached_tool_executor

        resp = client.post(
            "/api/admin/inject",
            json={"config_version": "", "models": {}},
        )
        assert resp.status_code == 400
        assert cfg.injected_config_version == "v-healthy"
        assert cfg.cached_tool_executor is healthy_executor

    def test_remote_fetch_failure_preserves_healthy_state(self, hydrated_admin):
        cfg, dal, _ = hydrated_admin
        healthy_executor = cfg.cached_tool_executor

        gw_val = "example-gw-val"
        client = AdminConfigClient(
            admin_service_url="http://admin-service.local:8080",
            internal_token=gw_val,
        )

        with patch(
            "holmes.admin.remote_config.requests.get",
            side_effect=requests.ConnectionError("admin-service unreachable"),
        ):
            result = client.fetch_and_apply_once(cfg, dal=dal)

        assert result is None
        assert cfg.injected_config_version == "v-healthy"
        assert cfg.get_models_list() == ["healthy-model"]
        assert cfg.cached_tool_executor is healthy_executor


class TestInternalTokenMiddlewareAndReadiness:
    """X-VAIOps-Internal-Token middleware enforcement and /readyz gating."""

    @pytest.fixture
    def server_client(self, monkeypatch):
        prev_cfg, prev_dal = admin_api._CONFIG, admin_api._DAL
        fresh_cfg = Config()
        fresh_dal = _make_mock_dal()

        monkeypatch.setattr(server, "config", fresh_cfg)
        monkeypatch.setattr(server, "dal", fresh_dal)

        # Ensure /api/admin is mounted on server.app for this test if not already mounted.
        mounted_admin = any(
            getattr(route, "path", None) == "/api/admin"
            for route in server.app.router.routes
        )
        if not mounted_admin:
            init_admin_app(server.app, fresh_cfg, fresh_dal)
        else:
            admin_api._CONFIG = fresh_cfg
            admin_api._DAL = fresh_dal

        try:
            yield fresh_cfg, TestClient(server.app)
        finally:
            admin_api._CONFIG = prev_cfg
            admin_api._DAL = prev_dal

    def test_internal_token_middleware_blocks_unauthenticated_requests(
        self, server_client, monkeypatch
    ):
        _, client = server_client
        gw_hdr_val = "example-vaiops-internal-2026"
        monkeypatch.setenv("INTERNAL_GATEWAY_TOKEN", gw_hdr_val)
        monkeypatch.delenv("HOLMES_CONFIG_SOURCE", raising=False)

        # Missing token -> 401 on /api/admin/inject, /api/admin/config-version, /api/chat
        r1 = client.post("/api/admin/inject", json=_make_valid_bundle())
        assert r1.status_code == 401
        assert "X-VAIOps-Internal-Token" in r1.json()["detail"]

        r2 = client.get("/api/admin/config-version")
        assert r2.status_code == 401

        r3 = client.post("/api/chat", json={"ask": "check pod status"})
        assert r3.status_code == 401

        # Wrong token -> 401
        r4 = client.post(
            "/api/admin/inject",
            json=_make_valid_bundle(),
            headers={"X-VAIOps-Internal-Token": "wrong-val"},
        )
        assert r4.status_code == 401

        r5 = client.post(
            "/api/chat",
            json={"ask": "check pod status"},
            headers={"X-VAIOps-Internal-Token": "wrong-val"},
        )
        assert r5.status_code == 401

        # /healthz and /readyz are exempt without token
        assert client.get("/healthz").status_code == 200
        assert client.get("/readyz").status_code == 200

        # OPTIONS preflight is exempt without token
        opt_resp = client.options("/api/chat")
        assert opt_resp.status_code != 401

        # Valid token passes middleware
        ok_inject = client.post(
            "/api/admin/inject",
            json=_make_valid_bundle(version="v-auth-ok"),
            headers={"X-VAIOps-Internal-Token": gw_hdr_val},
        )
        assert ok_inject.status_code == 200
        assert ok_inject.json()["config_version"] == "v-auth-ok"

        ok_ver = client.get(
            "/api/admin/config-version",
            headers={"X-VAIOps-Internal-Token": gw_hdr_val},
        )
        assert ok_ver.status_code == 200
        assert ok_ver.json()["config_version"] == "v-auth-ok"

    def test_spoofed_request_url_cannot_bypass_internal_token(
        self, server_client, monkeypatch
    ):
        _, client = server_client
        monkeypatch.setenv("INTERNAL_GATEWAY_TOKEN", "strict-token")
        fake_url = URL("http://attacker.example/healthz")
        monkeypatch.setattr(
            "starlette.requests.Request.url",
            property(lambda self: fake_url),
        )

        resp = client.post("/api/chat", json={"ask": "bypass attempt"})
        assert resp.status_code == 401

    def test_readyz_returns_503_before_injection_and_200_after_injection(
        self, server_client, monkeypatch
    ):
        _, client = server_client
        readyz_gw_val = "example-readyz-gw"
        monkeypatch.setenv("HOLMES_CONFIG_SOURCE", "admin_service")
        monkeypatch.setenv("INTERNAL_GATEWAY_TOKEN", readyz_gw_val)

        # Before initial injection -> 503
        r_before = client.get("/readyz")
        assert r_before.status_code == 503
        assert "Initial config injection not complete" in r_before.json()["detail"]

        # Inject bundle with empty models -> 503 (No models ready)
        r_empty = client.post(
            "/api/admin/inject",
            json={"config_version": "v-empty-models", "models": {}},
            headers={"X-VAIOps-Internal-Token": readyz_gw_val},
        )
        assert r_empty.status_code == 200

        r_no_models = client.get("/readyz")
        assert r_no_models.status_code == 503
        assert "No models ready" in r_no_models.json()["detail"]

        # Inject valid bundle with a model -> 200
        r_ok = client.post(
            "/api/admin/inject",
            json=_make_valid_bundle(version="v-ready-1", model_key="qwen-prod"),
            headers={"X-VAIOps-Internal-Token": readyz_gw_val},
        )
        assert r_ok.status_code == 200

        r_after = client.get("/readyz")
        assert r_after.status_code == 200
        body = r_after.json()
        assert body["status"] == "ready"
        assert body["config_version"] == "v-ready-1"
        assert body["models"] == ["qwen-prod"]
