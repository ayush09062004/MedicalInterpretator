"""
groq_client.py — Round-robin Groq API key pool with fallback and retry logic.

Design:
  - GroqClientPool holds N keys and cycles through them on every request.
  - If a key raises a rate-limit / auth error it is temporarily disabled.
  - Disabled keys are re-tried after COOLDOWN_SECONDS so they come back
    automatically once the rate-limit window resets.
"""

import time
import logging
from typing import List, Optional
from groq import Groq

logger = logging.getLogger(__name__)

# How long (seconds) a failed key is benched before being retried
COOLDOWN_SECONDS = 60
# Maximum retries across all available keys for one request
MAX_RETRIES = 3


class _KeySlot:
    """Holds a single API key together with its health metadata."""

    def __init__(self, key: str):
        self.key: str = key
        self.failures: int = 0
        self.disabled_until: float = 0.0  # epoch seconds

    def is_available(self) -> bool:
        return time.time() >= self.disabled_until

    def mark_failed(self):
        self.failures += 1
        # Exponential back-off: 60s, 120s, 240s …
        self.disabled_until = time.time() + COOLDOWN_SECONDS * (2 ** (self.failures - 1))
        logger.warning(
            "Key ending …%s disabled until %s (failure #%d)",
            self.key[-4:],
            time.strftime("%H:%M:%S", time.localtime(self.disabled_until)),
            self.failures,
        )

    def mark_success(self):
        self.failures = 0
        self.disabled_until = 0.0


class GroqClientPool:
    """
    Manages a pool of Groq API keys.

    Usage
    -----
    pool = GroqClientPool(["key1", "key2", "key3"])
    response = pool.chat(model="llama3-70b-8192", messages=[...], max_tokens=1024)
    """

    def __init__(self, api_keys: List[str]):
        if not api_keys:
            raise ValueError("At least one Groq API key is required.")
        # Deduplicate while preserving order
        seen = set()
        self._slots: List[_KeySlot] = []
        for k in api_keys:
            k = k.strip()
            if k and k not in seen:
                seen.add(k)
                self._slots.append(_KeySlot(k))
        self._index: int = 0  # points to the next slot to use

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _advance(self):
        """Move the round-robin pointer to the next slot."""
        self._index = (self._index + 1) % len(self._slots)

    def _get_next_available(self) -> Optional[_KeySlot]:
        """
        Starting from the current index, find the next slot that is
        available (not in cooldown).  Returns None if all keys are down.
        """
        start = self._index
        for _ in range(len(self._slots)):
            slot = self._slots[self._index]
            self._advance()
            if slot.is_available():
                return slot
        # All keys are in cooldown – check if any will recover soon
        return None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def chat(
        self,
        messages: List[dict],
        model: str = "llama3-70b-8192",
        max_tokens: int = 2048,
        temperature: float = 0.3,
        system: Optional[str] = None,
    ) -> str:
        """
        Send a chat completion request using the next available key.
        Retries up to MAX_RETRIES times across different keys on failure.

        Parameters
        ----------
        messages   : list of {"role": ..., "content": ...} dicts
        model      : Groq model id
        max_tokens : response length cap
        temperature: sampling temperature
        system     : optional system prompt (prepended automatically)

        Returns
        -------
        The assistant's reply as a plain string.
        """
        if system:
            full_messages = [{"role": "system", "content": system}] + messages
        else:
            full_messages = messages

        last_error: Optional[Exception] = None

        for attempt in range(MAX_RETRIES):
            slot = self._get_next_available()
            if slot is None:
                # All keys in cooldown – wait a moment then try once more
                time.sleep(5)
                slot = self._get_next_available()
                if slot is None:
                    raise RuntimeError(
                        "All Groq API keys are currently rate-limited. "
                        "Please wait a minute and retry."
                    )

            client = Groq(api_key=slot.key)
            try:
                response = client.chat.completions.create(
                    model=model,
                    messages=full_messages,
                    max_tokens=max_tokens,
                    temperature=temperature,
                )
                slot.mark_success()
                return response.choices[0].message.content.strip()

            except Exception as exc:
                last_error = exc
                error_str = str(exc).lower()

                # Decide whether to bench this key
                if any(
                    keyword in error_str
                    for keyword in ["rate limit", "429", "quota", "unauthorized", "401", "invalid api key"]
                ):
                    slot.mark_failed()
                else:
                    # Transient network error – don't bench, just retry
                    logger.warning("Transient error on attempt %d: %s", attempt + 1, exc)
                    time.sleep(1)

        raise RuntimeError(
            f"All {MAX_RETRIES} Groq API attempts failed. Last error: {last_error}"
        )

    def status(self) -> List[dict]:
        """Return health status of every key (useful for UI display)."""
        now = time.time()
        return [
            {
                "key_suffix": f"…{s.key[-4:]}",
                "available": s.is_available(),
                "failures": s.failures,
                "cooldown_remaining": max(0, int(s.disabled_until - now)),
            }
            for s in self._slots
        ]
