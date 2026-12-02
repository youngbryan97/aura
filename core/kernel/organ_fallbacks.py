"""Boot-time fallback implementations for kernel organs.

When a real subsystem (LLM, vision, neural bridge, etc.) isn't available
yet — because the model is still loading, hardware isn't present, or a
dependency failed — the kernel uses these minimal fallbacks so the
cognitive tick can still complete.

Once the real subsystem comes online, it replaces the fallback. A fallback
gives nothing where it has nothing. Until 30 November 2026 the one for her
model answered "I'm Aura." to whatever her code asked it, and code that read
an answer for what it said read that.
"""

from typing import Any


class FallbackLLM:
    """What there is until her model has loaded: no answer to anything."""

    async def think(self, prompt: str, **kwargs: Any) -> str:
        return ""

    async def classify(self, prompt: str) -> str:
        return "CHAT"


class FallbackVision:
    """No-op vision when no camera or vision model is available."""

    async def capture(self) -> None:
        return None

    async def capture_desktop(self) -> None:
        return None

    async def load(self) -> None:
        return None


class FallbackNeural:
    """Lightweight stand-in when NeuralBridge can't initialize."""

    async def load(self) -> None:
        return None

    def get_status(self) -> dict[str, bool]:
        return {"is_running": False, "lightweight_mode": True}


class FallbackVoice:
    """Silent voice when TTS engine isn't available."""

    async def speak(self, text: str) -> None:
        return None

    async def say(self, text: str) -> None:
        return None

    async def load(self) -> None:
        return None


class FallbackOrgan:
    """Generic fallback for any organ that failed to load."""

    async def load(self) -> None:
        return None
