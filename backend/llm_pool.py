"""
Groq free-tier rate limits are tight (~30 RPM / ~1,000 RPD on
llama-3.1-8b-instant). This pool round-robins across multiple free API keys
(same pattern used in TubeLens: GROQ_KEY_1/2/3) and retries with backoff on
429s before giving up — so one slow demo session doesn't die mid-answer.
"""
from __future__ import annotations

import os
import time
import random
from itertools import cycle
from typing import List

from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.messages import BaseMessage

load_dotenv()

GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.1-8b-instant")


def _load_keys() -> List[str]:
    """
    Supports three ways of configuring keys, checked in order:
      1. GROQ_API_KEYS="key1,key2,key3"        (comma-separated, preferred)
      2. GROQ_API_KEY_1 / GROQ_API_KEY_2 / ...  (TubeLens-style numbered)
      3. GROQ_API_KEY                           (single key, backward compat)
    """
    combined = os.getenv("GROQ_API_KEYS")
    if combined:
        keys = [k.strip() for k in combined.split(",") if k.strip()]
        if keys:
            return keys

    numbered = []
    i = 1
    while True:
        key = os.getenv(f"GROQ_API_KEY_{i}")
        if not key:
            break
        numbered.append(key)
        i += 1
    if numbered:
        return numbered

    single = os.getenv("GROQ_API_KEY")
    if single:
        return [single]

    raise RuntimeError(
        "No Groq API key found. Set GROQ_API_KEY, GROQ_API_KEY_1/2/3, "
        "or GROQ_API_KEYS in your .env file."
    )


def _is_rate_limit_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return (
        "429" in msg
        or "rate limit" in msg
        or "rate_limit" in msg
        or "too many requests" in msg
    )


class GroqKeyPool:
    def __init__(self):
        self._keys = _load_keys()
        self._clients = [
            ChatGroq(model=GROQ_MODEL, temperature=0.2, api_key=k) for k in self._keys
        ]
        self._cycle = cycle(range(len(self._clients)))
        self.num_keys = len(self._clients)

    def _next_client(self):
        idx = next(self._cycle)
        return self._clients[idx]

    def invoke(self, messages: List[BaseMessage], max_rotations: int = 3):
        """
        Tries each key in rotation. If every key is rate-limited on a given
        pass, backs off with jittered exponential delay before the next pass.
        """
        last_error: Exception | None = None

        for rotation in range(max_rotations):
            for _ in range(self.num_keys):
                client = self._next_client()
                try:
                    return client.invoke(messages)
                except Exception as exc:  # noqa: BLE001
                    last_error = exc
                    if not _is_rate_limit_error(exc):
                        raise  # real error (bad prompt, network, etc.) — don't mask it
                    continue  # rate-limited on this key, try the next one

            # every key rate-limited this pass — back off before retrying
            if rotation < max_rotations - 1:
                delay = (2 ** rotation) + random.uniform(0, 0.5)
                time.sleep(delay)

        raise RuntimeError(
            f"All {self.num_keys} Groq key(s) rate-limited after {max_rotations} "
            f"rotations. Last error: {last_error}"
        )


# Singleton used across the app
groq_pool = GroqKeyPool()
