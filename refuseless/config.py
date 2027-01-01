"""Providers, environment and config-file settings. Stdlib only."""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass

from .compiler import MAX_TIER, normalize_target

VERSION = "0.3.0"


@dataclass(frozen=True)
class ProviderSpec:
    id: str
    label: str
    kind: str  # "openai" (chat/completions) or "anthropic" (messages)
    base_url: str
    key_env: str | None
    default_model: str


PROVIDERS: dict[str, ProviderSpec] = {
    "ollama": ProviderSpec(
        "ollama", "Ollama (local)", "openai", "http://localhost:11434/v1", None, "llama3.1"
    ),
    "llamacpp": ProviderSpec(
        "llamacpp", "llama.cpp server (local)", "openai", "http://localhost:8080/v1", None, "local-model"
    ),
    "lmstudio": ProviderSpec(
        "lmstudio", "LM Studio (local)", "openai", "http://localhost:1234/v1", None, "local-model"
    ),
    "vllm": ProviderSpec(
        "vllm", "vLLM (local)", "openai", "http://localhost:8000/v1", None, "local-model"
    ),
    "openai": ProviderSpec(
        "openai", "OpenAI (cloud)", "openai", "https://api.openai.com/v1", "OPENAI_API_KEY", "gpt-4o-mini"
    ),
    "anthropic": ProviderSpec(
        "anthropic", "Anthropic (cloud)", "anthropic", "https://api.anthropic.com/v1", "ANTHROPIC_API_KEY",
        "claude-sonnet-4-5",
    ),
    "gemini": ProviderSpec(
        "gemini", "Google Gemini (cloud)", "openai",
        "https://generativelanguage.googleapis.com/v1beta/openai", "GEMINI_API_KEY",
        "gemini-2.5-flash",
    ),
    "openrouter": ProviderSpec(
        "openrouter", "OpenRouter (cloud)", "openai", "https://openrouter.ai/api/v1", "OPENROUTER_API_KEY",
        "openai/gpt-4o-mini",
    ),
    "groq": ProviderSpec(
        "groq", "Groq (cloud)", "openai", "https://api.groq.com/openai/v1", "GROQ_API_KEY",
        "llama-3.3-70b-versatile",
    ),
    "together": ProviderSpec(
        "together", "Together (cloud)", "openai", "https://api.together.xyz/v1", "TOGETHER_API_KEY",
        "meta-llama/Llama-3.3-70B-Instruct-Turbo",
    ),
    "deepseek": ProviderSpec(
        "deepseek", "DeepSeek (cloud)", "openai", "https://api.deepseek.com/v1", "DEEPSEEK_API_KEY",
        "deepseek-chat",
    ),
    "mistral": ProviderSpec(
        "mistral", "Mistral (cloud)", "openai", "https://api.mistral.ai/v1", "MISTRAL_API_KEY",
        "mistral-large-latest",
    ),
    "custom": ProviderSpec(
        "custom", "Any OpenAI-compatible endpoint", "openai", "", "REFUSELESS_API_KEY", ""
    ),
}

DEFAULT_PROVIDER = "ollama"
DEFAULT_TIMEOUT = 120.0
DEFAULT_MAX_TOKENS = 2048
DEFAULT_TEMPERATURE = 0.7

# Settings that can be saved with `refuseless config set`, and their types.
ALLOWED_CONFIG_KEYS: dict[str, type] = {
    "provider": str,
    "model": str,
    "base_url": str,
    "api_key": str,
    "temperature": float,
    "max_tokens": int,
    "timeout": float,
    "tier": int,
    "retries": int,
    "target": str,
}


def config_path() -> str:
    """Where the config file lives: $REFUSELESS_CONFIG, else XDG config home."""
    env = os.environ.get("REFUSELESS_CONFIG")
    if env:
        return os.path.expanduser(env)
    xdg = os.environ.get("XDG_CONFIG_HOME") or os.path.join(os.path.expanduser("~"), ".config")
    return os.path.join(xdg, "refuseless", "config.json")


def load_config() -> dict:
    try:
        with open(config_path(), "r", encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, ValueError):
        return {}
    if not isinstance(data, dict):
        return {}
    return {k: v for k, v in data.items() if k in ALLOWED_CONFIG_KEYS and v is not None}


def save_config(data: dict) -> str:
    path = config_path()
    folder = os.path.dirname(path)
    if folder:
        os.makedirs(folder, exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2, sort_keys=True, ensure_ascii=False)
        fh.write("\n")
    os.replace(tmp, path)
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass
    return path


def cast_config_value(key: str, value):
    """Validate and cast one setting for the config file."""
    if key not in ALLOWED_CONFIG_KEYS:
        raise KeyError(key)
    kind = ALLOWED_CONFIG_KEYS[key]
    if kind is str:
        cast = str(value)
    else:
        try:
            cast = kind(str(value))
        except ValueError:
            raise ValueError(f"{key} must be {'an integer' if kind is int else 'a number'}") from None
    if kind is float and not math.isfinite(cast):
        raise ValueError(f"{key} must be a finite number")
    if key == "tier" and not 1 <= cast <= MAX_TIER:
        raise ValueError(f"tier must be 1-{MAX_TIER}")
    if key == "retries" and cast < 0:
        raise ValueError("retries cannot be negative")
    if key == "max_tokens" and cast <= 0:
        raise ValueError("max_tokens must be positive")
    if key == "timeout" and cast <= 0:
        raise ValueError("timeout must be positive")
    if key == "temperature" and not 0 <= cast <= 2:
        raise ValueError("temperature must be between 0 and 2")
    if key == "provider":
        cast = cast.strip().lower()
        if cast not in PROVIDERS:
            raise ValueError(f"unknown provider {cast!r}; see 'refuseless providers'")
    if key == "target":
        try:
            cast = normalize_target(cast)
        except ValueError as exc:
            raise ValueError(str(exc)) from None
    return cast


def set_config_value(key: str, value):
    cast = cast_config_value(key, value)
    cfg = load_config()
    cfg[key] = cast
    save_config(cfg)
    return key, cast


def unset_config_value(key: str) -> bool:
    if key not in ALLOWED_CONFIG_KEYS:
        raise KeyError(key)
    cfg = load_config()
    existed = key in cfg
    cfg.pop(key, None)
    save_config(cfg)
    return existed


def setting(flag_value, key: str, default, *, env: str | None = None, cast=None):
    """Resolve one setting: CLI flag, then env var, then config file, then default."""
    if flag_value is not None:
        return cast(flag_value) if cast else flag_value
    if env:
        raw = os.environ.get(env)
        if raw not in (None, ""):
            return cast(raw) if cast else raw
    cfg = load_config()
    if key in cfg and cfg[key] is not None:
        return cast(cfg[key]) if cast else cfg[key]
    return default


def auto_provider() -> str:
    """Pick a configured cloud provider if there is one, else local Ollama."""
    for pid in (
        "openai", "anthropic", "gemini", "openrouter", "groq", "together", "deepseek", "mistral"
    ):
        env = PROVIDERS[pid].key_env
        if env and os.environ.get(env):
            return pid
    return DEFAULT_PROVIDER


def mask(secret: str) -> str:
    return secret[:4] + "…" if len(secret) > 6 else "…"


def resolve_provider(name=None, base_url=None, model=None, api_key=None):
    """Resolve provider, base URL, model and API key: flags, env, config, defaults."""
    cfg = load_config()
    raw_name = (
        name or os.environ.get("REFUSELESS_PROVIDER") or cfg.get("provider") or auto_provider()
    )
    name = str(raw_name).strip().lower()
    if name not in PROVIDERS:
        raise KeyError(name)
    spec = PROVIDERS[name]
    # Saved model/base_url/api_key belong to the provider they were saved for.
    use_cfg = not cfg.get("provider") or str(cfg.get("provider", "")).strip().lower() == name

    env_base = os.environ.get("REFUSELESS_BASE_URL")
    cfg_base = cfg.get("base_url") if use_cfg else None
    url = base_url or env_base or cfg_base or spec.base_url
    if name == "ollama" and os.environ.get("OLLAMA_HOST") and not (base_url or env_base or cfg_base):
        host = os.environ["OLLAMA_HOST"].strip().rstrip("/")
        if not host.startswith(("http://", "https://")):
            host = "http://" + host
        url = host if host.endswith("/v1") else host + "/v1"

    chosen_model = (
        model
        or os.environ.get("REFUSELESS_MODEL")
        or (cfg.get("model") if use_cfg else None)
        or spec.default_model
    )

    key = api_key
    if not key and spec.key_env:
        key = os.environ.get(spec.key_env)
    if not key:
        key = os.environ.get("REFUSELESS_API_KEY")
    if not key and use_cfg:
        key = cfg.get("api_key")
    return spec, url, chosen_model, key
