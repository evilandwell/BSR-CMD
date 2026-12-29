"""API routing only; does not change C1 prompts, validation or acceptance rules."""
from __future__ import annotations

import copy
import os

DEFAULT_MODELS = {
    "qwen": "qwen3.8-flash",
    "glm": "glm-4.6v-flashx",
    "deepseek": "deepseek-v4.1-flash-1017",
}
PROVIDERS = {
    "qwen": ("DASHSCOPE_API_KEY", "QWEN_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1"),
    "glm": ("ZHIPU_API_KEY", "GLM_BASE_URL", "https://open.bigmodel.cn/api/paas/v4"),
    # Alibaba Cloud hosted DeepSeek; this is not the official DeepSeek API.
    "deepseek": ("DASHSCOPE_API_KEY", "DEEPSEEK_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1"),
}


def resolve_model(provider=None, model=None):
    inferred = "qwen"
    if model:
        if model.lower().startswith("glm-"):
            inferred = "glm"
        elif model.lower().startswith("deepseek-"):
            inferred = "deepseek"
    provider = provider or inferred
    if provider not in PROVIDERS:
        raise ValueError("provider must be qwen, glm or deepseek")
    model = model or DEFAULT_MODELS[provider]
    for prefix, expected in (("glm-", "glm"), ("qwen", "qwen"), ("deepseek-", "deepseek")):
        if model.lower().startswith(prefix) and provider != expected:
            raise ValueError(f"A {expected} model requires --provider {expected}")
    return provider, model.lower() if provider in ("glm", "deepseek") else model


def configure_client(client, model=None, provider=None):
    """Called after loading the project .env, without exposing credential values."""
    client.provider, client.model = resolve_model(provider, model)
    key_env, url_env, default_url = PROVIDERS[client.provider]
    key = os.environ.get(key_env)
    if not key:
        raise ValueError(f"Set {key_env} in the environment or project-root .env")
    client.api_key = key
    if client.provider == "deepseek":
        # Reuse an already configured Bailian endpoint, with a dedicated override.
        client.base_url = os.environ.get(url_env) or os.environ.get("QWEN_BASE_URL") or default_url
    else:
        client.base_url = os.environ.get(url_env, default_url)


def request_content(provider, content):
    if provider != "glm" or not isinstance(content, list):
        return content
    adapted = copy.deepcopy(content)
    for part in adapted:
        if not isinstance(part, dict) or part.get("type") != "image_url":
            continue
        image = part.get("image_url")
        if not isinstance(image, dict):
            continue
        url = image.get("url")
        if isinstance(url, str) and url.startswith("data:image/") and ";base64," in url:
            image["url"] = url.split(",", 1)[1]
    return adapted


def thinking_options(provider):
    return {"thinking": {"type": "disabled"}} if provider == "glm" else {"enable_thinking": False}


def provider_name(client):
    provider = getattr(client, "provider", None)
    if provider is None:
        provider, _model = resolve_model(model=getattr(client, "model", None))
    return provider


def provider_label(client):
    return {"qwen": "Qwen", "glm": "GLM", "deepseek": "DeepSeek"}[provider_name(client)]
