import json
from urllib.request import Request

from hermes_cli.urllib_security import open_credentialed_url
from providers import register_provider
from providers.base import ProviderProfile


class TogetherProfile(ProviderProfile):
    def fetch_models(self, *, api_key=None, base_url=None, timeout=8.0):
        url = (base_url or self.base_url).rstrip("/") + "/models"
        headers = {"Accept": "application/json", **self.default_headers}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        try:
            with open_credentialed_url(Request(url, headers=headers), timeout=timeout) as response:
                rows = json.load(response)
        except (OSError, ValueError):
            return None
        if isinstance(rows, dict):
            rows = rows.get("data")
        if not isinstance(rows, list):
            return None
        return [
            row["id"] for row in rows
            if isinstance(row, dict) and isinstance(row.get("id"), str) and row["id"]
            and row.get("type") in ("chat", "", None)
        ]


register_provider(TogetherProfile(
    name="together",
    aliases=("together-ai", "togetherai"),
    display_name="Together AI",
    description="Chat models on Together AI",
    signup_url="https://api.together.ai/settings/api-keys",
    env_vars=("TOGETHER_API_KEY", "TOGETHER_BASE_URL"),
    base_url="https://api.together.ai/v1",
    auth_type="api_key",
    default_headers={"User-Agent": "HermesAgent (hermes-together-provider)"},
    default_aux_model="deepseek-ai/DeepSeek-V4.1-Flash",
    fallback_models=(
        "deepseek-ai/DeepSeek-V4.1-Flash", "moonshotai/Kimi-K3", "zai-org/GLM-5.3",
        "Qwen/Qwen3-Coder-480B-A35B-Instruct-FP8", "openai/gpt-oss-120b",
    ),
    models_dev_id="togetherai",
    hostnames=("api.together.ai", "api.together.xyz"),
    aggregator=True,
    catalog_aliases=True,
))
