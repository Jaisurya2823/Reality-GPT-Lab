"""Small provider orchestration abstraction for local educational experiments."""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter
from typing import Callable, Mapping

Provider = Callable[[str], str]


@dataclass(frozen=True)
class ProviderResult:
    provider: str
    text: str
    elapsed_seconds: float


class LocalOrchestrator:
    """Select named callables without making network calls or storing secrets."""

    def __init__(self, providers: Mapping[str, Provider]) -> None:
        if not providers:
            raise ValueError("At least one provider is required")
        self.providers = dict(providers)

    def run(self, provider: str, prompt: str) -> ProviderResult:
        if provider not in self.providers:
            available = ", ".join(sorted(self.providers))
            raise KeyError(f"Unknown provider {provider!r}; available: {available}")
        if not prompt.strip():
            raise ValueError("prompt must not be blank")
        start = perf_counter()
        text = self.providers[provider](prompt)
        elapsed = perf_counter() - start
        if not isinstance(text, str):
            raise TypeError("Provider must return a string")
        return ProviderResult(provider=provider, text=text, elapsed_seconds=elapsed)

    def run_all(self, prompt: str) -> list[ProviderResult]:
        return [self.run(name, prompt) for name in sorted(self.providers)]
