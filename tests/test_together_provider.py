"""Tests for the Together AI Hermes model-provider plugin."""

from __future__ import annotations

import importlib
import importlib.util
import io
import json
import os
import shutil
import sys
import tempfile
import types
import unittest
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from unittest.mock import patch

PLUGIN_DIR = Path(__file__).resolve().parent.parent
PLUGIN_INIT = PLUGIN_DIR / "__init__.py"


def _has_hermes_agent() -> bool:
    return (
        importlib.util.find_spec("providers") is not None
        and importlib.util.find_spec("agent.models_dev") is not None
        and importlib.util.find_spec("hermes_cli.urllib_security") is not None
    )


HAS_HERMES = _has_hermes_agent()

# Minimal models.dev snapshot mirroring Together AI entries under "togetherai".
_SAMPLE_MODELS_DEV = {
    "togetherai": {
        "id": "togetherai",
        "name": "Together AI",
        "env": ["TOGETHER_API_KEY"],
        "doc": "https://docs.together.ai/docs/serverless-models",
        "models": {
            "deepseek-ai/DeepSeek-V4.1-Flash": {
                "id": "deepseek-ai/DeepSeek-V4.1-Flash",
                "name": "DeepSeek-V4.1-Flash",
                "family": "deepseek",
                "reasoning": True,
                "tool_call": True,
                "attachment": True,
                "modalities": {"input": ["text", "image"], "output": ["text"]},
                "limit": {"context": 1_048_576, "output": 384_000},
                "cost": {"input": 0.3, "output": 1.2, "cache_read": 0.006},
            },
            "moonshotai/Kimi-K3": {
                "id": "moonshotai/Kimi-K3",
                "name": "Kimi-K3",
                "family": "kimi",
                "reasoning": True,
                "tool_call": True,
                "attachment": True,
                "modalities": {"input": ["text", "image"], "output": ["text"]},
                "limit": {"context": 1_048_576, "output": 1_048_576},
                "cost": {"input": 3.0, "output": 15.0, "cache_read": 0.3},
            },
            "openai/gpt-oss-120b": {
                "id": "openai/gpt-oss-120b",
                "name": "GPT-OSS 120B",
                "family": "gpt-oss",
                "reasoning": True,
                "tool_call": True,
                "attachment": False,
                "modalities": {"input": ["text"], "output": ["text"]},
                "limit": {"context": 131_072, "output": 131_072},
                "cost": {"input": 0.15, "output": 0.6},
            },
        },
    }
}


def _load_plugin_standalone() -> tuple[Any, Any, list[Any]]:
    """Load __init__.py with lightweight stubs when hermes-agent is not installed."""
    registered: list[Any] = []
    opener_calls: list[tuple[Any, Any]] = []

    @dataclass
    class _StubProviderProfile:
        name: str
        aliases: tuple[str, ...] = ()
        display_name: str = ""
        description: str = ""
        signup_url: str = ""
        env_vars: tuple[str, ...] = ()
        base_url: str = ""
        auth_type: str = "api_key"
        default_headers: dict[str, str] = field(default_factory=dict)
        default_aux_model: str = ""
        fallback_models: tuple[str, ...] = ()
        models_dev_id: str = ""
        hostnames: tuple[str, ...] = ()
        aggregator: bool = False
        catalog_aliases: bool = False

    providers_mod = types.ModuleType("providers")
    providers_mod.register_provider = registered.append  # type: ignore[attr-defined]
    providers_base_mod = types.ModuleType("providers.base")
    providers_base_mod.ProviderProfile = _StubProviderProfile  # type: ignore[attr-defined]

    hermes_cli_mod = types.ModuleType("hermes_cli")
    urllib_sec_mod = types.ModuleType("hermes_cli.urllib_security")

    def _stub_open(request: Any, *, timeout: float = 8.0) -> Any:
        opener_calls.append((request, timeout))
        raise OSError("network disabled in stub")

    urllib_sec_mod.open_credentialed_url = _stub_open  # type: ignore[attr-defined]

    stubs = {
        "providers": providers_mod,
        "providers.base": providers_base_mod,
        "hermes_cli": hermes_cli_mod,
        "hermes_cli.urllib_security": urllib_sec_mod,
    }
    saved = {k: sys.modules.get(k) for k in stubs}
    try:
        sys.modules.update(stubs)
        spec = importlib.util.spec_from_file_location("_together_standalone_test", PLUGIN_INIT)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        assert len(registered) == 1
        return module, registered[0], opener_calls
    finally:
        for k, prev in saved.items():
            if prev is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = prev


class _FakeHTTPResponse(io.BytesIO):
    def __enter__(self) -> "_FakeHTTPResponse":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()


class TogetherProfileUnitTests(unittest.TestCase):
    """Standalone unit tests that run with or without hermes-agent installed."""

    def setUp(self) -> None:
        if HAS_HERMES:
            import providers

            providers.list_providers()
            captured: list[Any] = []
            with patch.object(providers, "register_provider", side_effect=captured.append):
                spec = importlib.util.spec_from_file_location("_together_unit_test", PLUGIN_INIT)
                assert spec is not None and spec.loader is not None
                self.module = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(self.module)
            self.assertEqual(len(captured), 1)
            self.profile = captured[0]
        else:
            self.module, self.profile, _ = _load_plugin_standalone()

    def test_profile_declares_models_dev_and_host_metadata(self) -> None:
        self.assertEqual(self.profile.name, "together")
        self.assertEqual(self.profile.aliases, ("together-ai", "togetherai"))
        self.assertEqual(self.profile.base_url, "https://api.together.ai/v1")
        self.assertEqual(self.profile.models_dev_id, "togetherai")
        self.assertEqual(self.profile.hostnames, ("api.together.ai", "api.together.xyz"))
        self.assertTrue(self.profile.aggregator)
        self.assertTrue(self.profile.catalog_aliases)

    def test_fetch_models_filters_bare_list_to_chat_models(self) -> None:
        payload = [
            {"id": "deepseek-ai/DeepSeek-V4.1-Flash", "type": "chat"},
            {"id": "black-forest-labs/FLUX.1-schnell", "type": "image"},
            {"id": "BAAI/bge-large-en-v1.5", "type": "embedding"},
            {"id": "meta-llama/Meta-Llama-3-8B", "type": "language"},
            {"id": "moonshotai/Kimi-K3", "type": ""},
            {"id": "openai/gpt-oss-120b"},
            {"id": "", "type": "chat"},
            "not-a-dict",
        ]
        seen: list[tuple[Any, float]] = []

        def fake_open(req: Any, timeout: float = 8.0) -> _FakeHTTPResponse:
            seen.append((req, timeout))
            return _FakeHTTPResponse(json.dumps(payload).encode("utf-8"))

        with patch.object(self.module, "open_credentialed_url", side_effect=fake_open):
            models = self.profile.fetch_models(api_key="tok-123", timeout=4.5)

        self.assertEqual(
            models,
            [
                "deepseek-ai/DeepSeek-V4.1-Flash",
                "moonshotai/Kimi-K3",
                "openai/gpt-oss-120b",
            ],
        )
        self.assertEqual(len(seen), 1)
        req, timeout = seen[0]
        self.assertEqual(req.full_url, "https://api.together.ai/v1/models")
        self.assertEqual(timeout, 4.5)
        headers = {k.lower(): v for k, v in req.header_items()}
        self.assertEqual(headers.get("authorization"), "Bearer tok-123")
        self.assertEqual(headers.get("accept"), "application/json")
        self.assertEqual(headers.get("user-agent"), "HermesAgent (hermes-together-provider)")

    def test_fetch_models_accepts_openai_data_envelope_and_custom_base_url(self) -> None:
        payload = {
            "data": [
                {"id": "zai-org/GLM-5.3", "type": "chat"},
                {"id": "together/rerank-1", "type": "rerank"},
            ]
        }
        seen_urls: list[str] = []

        def fake_open(req: Any, timeout: float = 8.0) -> _FakeHTTPResponse:
            seen_urls.append(req.full_url)
            return _FakeHTTPResponse(json.dumps(payload).encode("utf-8"))

        with patch.object(self.module, "open_credentialed_url", side_effect=fake_open):
            models = self.profile.fetch_models(base_url="https://api.together.xyz/v1/")

        self.assertEqual(models, ["zai-org/GLM-5.3"])
        self.assertEqual(seen_urls, ["https://api.together.xyz/v1/models"])

    def test_fetch_models_returns_none_on_network_or_shape_error(self) -> None:
        with patch.object(self.module, "open_credentialed_url", side_effect=OSError("offline")):
            self.assertIsNone(self.profile.fetch_models(api_key="tok-123"))

        with patch.object(
            self.module,
            "open_credentialed_url",
            return_value=_FakeHTTPResponse(b'{"error": "unauthorized"}'),
        ):
            self.assertIsNone(self.profile.fetch_models(api_key="tok-123"))

        with patch.object(
            self.module,
            "open_credentialed_url",
            return_value=_FakeHTTPResponse(b"not-json"),
        ):
            self.assertIsNone(self.profile.fetch_models(api_key="tok-123"))


@unittest.skipUnless(HAS_HERMES, "hermes-agent not on PYTHONPATH")
class TogetherHermesIntegrationTests(unittest.TestCase):
    """End-to-end integration tests against Hermes Agent's provider & catalog layers."""

    def setUp(self) -> None:
        self._tmp_home = Path(tempfile.mkdtemp(prefix="hermes_together_test_"))
        (self._tmp_home / "models_dev_cache.json").write_text(
            json.dumps(_SAMPLE_MODELS_DEV), encoding="utf-8"
        )
        self._prev_env = {
            key: os.environ.get(key)
            for key in ("HERMES_HOME", "TOGETHER_API_KEY", "TOGETHER_BASE_URL")
        }
        os.environ["HERMES_HOME"] = str(self._tmp_home)
        os.environ["TOGETHER_API_KEY"] = "test-together-key"
        os.environ.pop("TOGETHER_BASE_URL", None)

        # Import model_metadata BEFORE registering the plugin to match realistic runtime
        # order where user plugins in $HERMES_HOME/plugins/ load after core module imports.
        import agent.model_metadata as mm
        import agent.models_dev as md
        import hermes_cli.models as hmodels
        import hermes_cli.models_catalog_static as mcs
        import providers

        self._md = md
        self._mm = mm
        self._hmodels = hmodels
        self._mcs = mcs
        self._providers = providers

        # Snapshot mutable global registries so every test leaves Hermes clean.
        self._saved_md_cache = (
            dict(md._models_dev_cache),
            md._models_dev_cache_time,
            md._MODELS_DEV_TO_PROVIDER,
        )
        md._models_dev_cache = dict(_SAMPLE_MODELS_DEV)
        md._models_dev_cache_time = 10**12
        md._MODELS_DEV_TO_PROVIDER = None

        providers.list_providers()
        self._saved_registry = dict(providers._REGISTRY)
        self._saved_aliases = dict(providers._ALIASES)
        self._saved_sources = dict(providers._SOURCES)
        self._saved_host_memo = dict(providers._HOST_PROFILE_MEMO)
        self._saved_canonical = list(mcs.CANONICAL_PROVIDERS)
        self._saved_slugs = set(mcs._canonical_slugs)
        self._saved_labels = dict(mcs._PROVIDER_LABELS)
        self._saved_aggregators = set(mcs._AGGREGATOR_PROVIDERS)

        # Remove any pre-existing "together" registration before loading the plugin under test.
        providers._REGISTRY.pop("together", None)
        for alias in ("together-ai", "togetherai"):
            providers._ALIASES.pop(alias, None)
        providers._PROVIDER_LIST_CACHE = None
        providers._HOST_PROFILE_MEMO.clear()
        mcs._canonical_slugs.discard("together")
        mcs._AGGREGATOR_PROVIDERS.discard("together")
        mcs.CANONICAL_PROVIDERS[:] = [p for p in mcs.CANONICAL_PROVIDERS if p.slug != "together"]

        spec = importlib.util.spec_from_file_location("_together_integration_test", PLUGIN_INIT)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self.profile = providers.get_provider_profile("together")
        self.assertIsNotNone(self.profile)

    def tearDown(self) -> None:
        providers = self._providers
        providers._REGISTRY.clear()
        providers._REGISTRY.update(self._saved_registry)
        providers._ALIASES.clear()
        providers._ALIASES.update(self._saved_aliases)
        providers._SOURCES.clear()
        providers._SOURCES.update(self._saved_sources)
        providers._PROVIDER_LIST_CACHE = None
        providers._HOST_PROFILE_MEMO.clear()
        providers._HOST_PROFILE_MEMO.update(self._saved_host_memo)
        providers._REGISTRY_GENERATION += 1

        mcs = self._mcs
        mcs.CANONICAL_PROVIDERS[:] = self._saved_canonical
        mcs._canonical_slugs.clear()
        mcs._canonical_slugs.update(self._saved_slugs)
        mcs._PROVIDER_LABELS.clear()
        mcs._PROVIDER_LABELS.update(self._saved_labels)
        mcs._AGGREGATOR_PROVIDERS.clear()
        mcs._AGGREGATOR_PROVIDERS.update(self._saved_aggregators)

        md = self._md
        md._models_dev_cache, md._models_dev_cache_time, md._MODELS_DEV_TO_PROVIDER = (
            self._saved_md_cache
        )

        for key, prev in self._prev_env.items():
            if prev is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = prev
        shutil.rmtree(self._tmp_home, ignore_errors=True)

    def test_models_dev_id_drives_context_vision_reasoning_and_pricing(self) -> None:
        from agent.image_routing import decide_image_input_mode
        import hermes_cli.model_cost_guard as mcg

        self.assertEqual(self._md.models_dev_id_for("together"), "togetherai")

        # Context windows resolve directly from models.dev["togetherai"].
        self.assertEqual(
            self._md.lookup_models_dev_context("together", "deepseek-ai/DeepSeek-V4.1-Flash"),
            1_048_576,
        )
        self.assertEqual(
            self._md.lookup_models_dev_context("together", "openai/gpt-oss-120b"),
            131_072,
        )

        # Capabilities drive native vision routing vs text-only fallback.
        caps = self._md.get_model_capabilities("together", "deepseek-ai/DeepSeek-V4.1-Flash")
        self.assertIsNotNone(caps)
        assert caps is not None
        self.assertTrue(caps.supports_vision)
        self.assertTrue(caps.supports_reasoning)
        self.assertTrue(caps.supports_tools)
        self.assertEqual(caps.context_window, 1_048_576)
        self.assertEqual(caps.max_output_tokens, 384_000)

        cfg = {"vision": {"image_input_mode": "auto"}}
        self.assertEqual(
            decide_image_input_mode("together", "deepseek-ai/DeepSeek-V4.1-Flash", cfg),
            "native",
        )
        self.assertEqual(
            decide_image_input_mode("together", "openai/gpt-oss-120b", cfg),
            "text",
        )

        # Pricing resolves and is trusted by the cost guard.
        info = self._md.get_model_info("together", "deepseek-ai/DeepSeek-V4.1-Flash")
        self.assertIsNotNone(info)
        assert info is not None
        self.assertEqual(info.provider_id, "togetherai")
        self.assertEqual((info.cost_input, info.cost_output), (0.3, 1.2))
        self.assertTrue(mcg._can_trust_model_info_pricing("together", info))

    def test_hostnames_drive_url_inference_context_window_and_route_ownership(self) -> None:
        from hermes_cli.route_identity import provider_owns_route

        self.assertIs(
            self._providers.profile_for_host("https://api.together.ai/v1"),
            self.profile,
        )
        self.assertIs(
            self._providers.profile_for_host("https://api.together.xyz/v1"),
            self.profile,
        )
        # Lookalike host must never match.
        self.assertIsNone(
            self._providers.profile_for_host("https://api.together.ai.attacker.invalid/v1")
        )

        self.assertEqual(self._mm._infer_provider_from_url("https://api.together.ai/v1"), "together")
        self.assertEqual(self._mm._infer_provider_from_url("https://api.together.xyz/v1"), "together")

        # Without hostnames, get_model_context_length treats api.together.ai / .xyz as unknown
        # custom endpoints when loaded post-import and falls back to 256,000 instead of 131,072.
        self.assertEqual(
            self._mm.get_model_context_length(
                "openai/gpt-oss-120b",
                base_url="https://api.together.ai/v1",
                provider="together",
            ),
            131_072,
        )
        self.assertEqual(
            self._mm.get_model_context_length(
                "openai/gpt-oss-120b",
                base_url="https://api.together.xyz/v1",
                provider="custom",
            ),
            131_072,
        )
        self.assertTrue(provider_owns_route("together", "https://api.together.ai/v1"))
        self.assertTrue(provider_owns_route("together", "https://api.together.xyz/v1"))

    def test_aggregator_and_catalog_aliases_wire_into_model_catalog(self) -> None:
        self.assertIn("together", self._mcs._AGGREGATOR_PROVIDERS)
        self.assertEqual(self._hmodels.normalize_provider("together"), "together")
        self.assertEqual(self._hmodels.normalize_provider("together-ai"), "together")
        self.assertEqual(self._hmodels.normalize_provider("togetherai"), "together")

    def test_model_switch_keeps_canonical_together_slug_and_loads_metadata(self) -> None:
        import hermes_cli.model_switch as msw

        catalog = ["deepseek-ai/DeepSeek-V4.1-Flash", "openai/gpt-oss-120b"]
        with (
            patch.object(self.profile, "fetch_models", return_value=catalog),
            patch.object(self._hmodels, "fetch_api_models", return_value=catalog),
        ):
            for requested in ("together", "together-ai", "togetherai"):
                result = msw.switch_model(
                    "deepseek-ai/DeepSeek-V4.1-Flash",
                    "openrouter",
                    "openai/gpt-5.4",
                    explicit_provider=requested,
                )
                self.assertTrue(result.success, msg=f"{requested}: {result.error_message}")
                self.assertEqual(result.target_provider, "together")
                self.assertEqual(result.base_url, "https://api.together.ai/v1")
                self.assertIsNotNone(result.capabilities)
                assert result.capabilities is not None
                self.assertTrue(result.capabilities.supports_vision)
                self.assertEqual(result.capabilities.context_window, 1_048_576)
                self.assertIsNotNone(result.model_info)
                assert result.model_info is not None
                self.assertEqual((result.model_info.cost_input, result.model_info.cost_output), (0.3, 1.2))

    def test_plugin_passes_hermes_validator_and_host_isolation(self) -> None:
        from hermes_cli.plugin_host_child import describe_profile
        from hermes_cli.plugin_host_wire import decode
        from hermes_cli.plugin_validate import validate_plugin_dir

        report = validate_plugin_dir(PLUGIN_DIR)
        failed = [(name, detail) for name, ok, detail in report.checks if not ok]
        self.assertEqual(failed, [], msg=f"Plugin validation failed: {failed}")
        self.assertTrue(report.isolation.get("host_ready"), msg=f"Isolation: {report.isolation}")

        described = describe_profile(self.profile)
        fields = {k: decode(v) for k, v in described["fields"].items()}
        self.assertEqual(fields["models_dev_id"], "togetherai")
        self.assertEqual(tuple(fields["hostnames"]), ("api.together.ai", "api.together.xyz"))
        self.assertTrue(fields["aggregator"])
        self.assertTrue(fields["catalog_aliases"])


if __name__ == "__main__":
    unittest.main()
