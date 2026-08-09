from __future__ import annotations

from dataclasses import dataclass

from .anthropic_provider import AnthropicConfig, AnthropicProvider
from .openai_compatible import OpenAICompatibleConfig, OpenAICompatibleProvider

@dataclass
class ProviderConfig:
    provider: str  # "anthropic" or "openai-compatible"
    api_key: str
    model: str | None = None
    base_url: str | None = None

def create_provider(config: ProviderConfig):
    """Create an LLM provider instance from config."""

    if config.provider == "anthropic":
        return AnthropicProvider(
            AnthropicConfig(
                api_key=config.api_key,
                model=config.model or "claude-sonnet-4-20250514",
            )
        )

    if config.provider == "openai-compatible":
        if not config.base_url:
            raise ValueError("base_url is required for openai-compatible provider")
        if not config.model:
            raise ValueError("model is required for openai-compatible provider")
        return OpenAICompatibleProvider(
            OpenAICompatibleConfig(
                api_key=config.api_key,
                base_url=config.base_url,
                model=config.model,
            )
        )

    raise ValueError(f"Unknown provider: {config.provider}")


