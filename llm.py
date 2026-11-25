"""
llm.py — транспортный слой LLM (этап 1.1 + правка 3).

Ответственность:
  - вызов OpenAI-совместимого API (streaming SSE и обычный режим);
  - раздельные таймауты (connect короткий, read без лимита для потоковой генерации);
  - детектор деградации контента (повторяющийся хвост);
  - повтор при отказе сервера с экспоненциальной задержкой;
  - типизированный результат с полной диагностикой.

ПРАВКА 3: complete() принимает temperature_override и repeat_penalty_override.
Эти параметры переопределяют значения из конфига только на один вызов
(ступень degen_retry в builder). Профиль и бюджет не затрагиваются.
LLMResult содержит effective_temperature и effective_repeat_penalty —
фактические значения, с которыми прошёл вызов.
"""
from __future__ import annotations

import asyncio
import json
import re
import time
from dataclasses import dataclass
from enum import Enum
from typing import Any, Dict, List, Optional

import httpx
from rich.console import Console


class StopReason(Enum):
    DONE = "done"
    EMPTY = "empty"
    DEGENERATED = "degenerated"
    TRUNCATED = "truncated"
    ERROR = "error"
    CANCELLED = "cancelled"
    INTERRUPTED = "interrupted" 


@dataclass
class LLMResult:
    text: str
    stop_reason: StopReason
    kind: str
    chars: int
    detail: str = ""
    effective_temperature: Optional[float] = None
    effective_repeat_penalty: Optional[float] = None


@dataclass
class DegenerationConfig:
    tail_len: int = 120
    min_occurrences: int = 3
    check_interval: int = 400
    min_text_chars: int = 200


class DegenerationDetector:
    """Обнаруживает повторяющийся хвост в потоковом ответе."""

    def __init__(self, cfg: DegenerationConfig):
        self.cfg = cfg
        self._last_check_at = 0

    def check(self, text: str) -> Optional[str]:
        if len(text) < self.cfg.min_text_chars:
            return None
        if len(text) - self._last_check_at < self.cfg.check_interval:
            return None
        self._last_check_at = len(text)
        tail = text[-self.cfg.tail_len:]
        count = text.count(tail)
        if count >= self.cfg.min_occurrences:
            return f"tail={self.cfg.tail_len} occurrences>={self.cfg.min_occurrences} at {len(text)} chars"
        return None


class LLMClient:
    def __init__(self, config: Dict[str, Any], console: Optional[Console] = None,
                 stop_event: Optional[asyncio.Event] = None):
        llm = config.get("llm", {})
        self.api_url = str(llm.get("api_url", "")).rstrip("/")
        self.model = str(llm.get("model", ""))
        self.api_key = str(llm.get("api_key", "sk-no-key"))
        self.stream = bool(llm.get("stream", True))
        self.temperature = float(llm.get("temperature", 0.2))
        self.repeat_penalty = float(llm.get("repeat_penalty", 1.1))
        self.connect_timeout = float(llm.get("connect_timeout_s", 10))
        read_timeout = llm.get("read_timeout_s")
        self.read_timeout = float(read_timeout) if read_timeout is not None else None
        self.max_retries = int(llm.get("max_retries", 2))
        self.retry_backoff = float(llm.get("retry_backoff_s", 1.5))

        deg = config.get("degeneration", {})
        self.degen_cfg = DegenerationConfig(
            tail_len=int(deg.get("tail_len", 120)),
            min_occurrences=int(deg.get("min_occurrences", 3)),
            check_interval=int(deg.get("check_interval", 400)),
            min_text_chars=int(deg.get("min_text_chars", 200)),
        )

        budgets = llm.get("budgets", {})
        self.budget_tool_call = int(budgets.get("tool_call", 1024))
        self.budget_plan = int(budgets.get("plan", 1536))
        self.budget_section = int(budgets.get("section", 6144))

        self.console = console or Console()
        self.stop_event = stop_event

        headers = {"Content-Type": "application/json"}
        if self.api_key and self.api_key != "sk-no-key":
            headers["Authorization"] = f"Bearer {self.api_key}"

        timeout = httpx.Timeout(
            connect=self.connect_timeout,
            read=self.read_timeout,
            write=30.0, pool=10.0)
        self._client = httpx.AsyncClient(
            base_url=self.api_url, headers=headers, timeout=timeout)

    async def aclose(self) -> None:
        await self._client.aclose()

    def _budget_for_kind(self, kind: str) -> int:
        if kind == "tool_call":
            return self.budget_tool_call
        if kind == "plan":
            return self.budget_plan
        return self.budget_section

    # ── публичный интерфейс ───────────────────────────────────
    async def complete(self, messages: List[Dict[str, str]], *,
                       kind: str = "section",
                       max_tokens: Optional[int] = None,
                       temperature_override: Optional[float] = None,
                       repeat_penalty_override: Optional[float] = None,
                       **kwargs) -> LLMResult:
        """
        Вызов LLM с автоматическим выбором бюджета по kind.

        temperature_override, repeat_penalty_override — переопределение
        параметров сэмплирования на один вызов (ступень degen_retry).
        Если не переданы, используются значения из конфига.
        """
        if max_tokens is None:
            max_tokens = self._budget_for_kind(kind)

        # Определение фактических параметров сэмплирования
        eff_temperature = (temperature_override if temperature_override is not None
                           else self.temperature)
        eff_repeat_penalty = (repeat_penalty_override if repeat_penalty_override is not None
                              else self.repeat_penalty)

        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": eff_temperature,
            "stream": self.stream,
        }
        if eff_repeat_penalty != 1.0:
            payload["repeat_penalty"] = eff_repeat_penalty

        last_error = ""
        for attempt in range(self.max_retries + 1):
            if self.stop_event and self.stop_event.is_set():
                return LLMResult(text="", stop_reason=StopReason.CANCELLED,
                                 kind=kind, chars=0, detail="отменено пользователем",
                                 effective_temperature=eff_temperature,
                                 effective_repeat_penalty=eff_repeat_penalty)
            try:
                if self.stream:
                    result = await self._complete_stream(payload, kind, max_tokens)
                else:
                    result = await self._complete_regular(payload, kind, max_tokens)
                result.effective_temperature = eff_temperature
                result.effective_repeat_penalty = eff_repeat_penalty
                return result
            except (httpx.ConnectError, httpx.ConnectTimeout, OSError) as e:
                last_error = f"{type(e).__name__}: {e}"
                if attempt < self.max_retries:
                    delay = self.retry_backoff * (2 ** attempt)
                    self.console.print(f"[yellow]⚠ Соединение: {last_error}. "
                                       f"Повтор через {delay:.1f} с "
                                       f"({attempt + 1}/{self.max_retries})[/yellow]")
                    await asyncio.sleep(delay)
                    continue
                return LLMResult(text="", stop_reason=StopReason.ERROR,
                                 kind=kind, chars=0, detail=last_error,
                                 effective_temperature=eff_temperature,
                                 effective_repeat_penalty=eff_repeat_penalty)
            except httpx.HTTPStatusError as e:
                body = ""
                try:
                    body = e.response.text[:500]
                except Exception:
                    pass
                return LLMResult(text="", stop_reason=StopReason.ERROR,
                                 kind=kind, chars=0,
                                 detail=f"HTTP {e.response.status_code}: {body}",
                                 effective_temperature=eff_temperature,
                                 effective_repeat_penalty=eff_repeat_penalty)
            except Exception as e:
                return LLMResult(text="", stop_reason=StopReason.ERROR,
                                 kind=kind, chars=0,
                                 detail=f"{type(e).__name__}: {e}",
                                 effective_temperature=eff_temperature,
                                 effective_repeat_penalty=eff_repeat_penalty)

        return LLMResult(text="", stop_reason=StopReason.ERROR,
                         kind=kind, chars=0, detail=last_error,
                         effective_temperature=eff_temperature,
                         effective_repeat_penalty=eff_repeat_penalty)

    async def probe(self) -> Dict[str, Any]:
        """Проверка доступности сервиса."""
        try:
            resp = await self._client.get("/models")
            reachable = resp.status_code == 200
            return {"reachable": reachable, "status": resp.status_code,
                    "error": "" if reachable else resp.text[:200]}
        except Exception as e:
            return {"reachable": False, "status": 0,
                    "error": f"{type(e).__name__}: {e}"}

    # ── потоковый режим ──────────────────────────────────────

    async def _complete_stream(self, payload: Dict[str, Any],
                               kind: str, max_tokens: int) -> LLMResult:
        detector = DegenerationDetector(self.degen_cfg)
        parts: List[str] = []
        finish_reason = ""

        async with self._client.stream("POST", "/chat/completions",
                                       json=payload) as response:
            response.raise_for_status()
            async for line in response.aiter_lines():
                if self.stop_event and self.stop_event.is_set():
                    return LLMResult(text="", stop_reason=StopReason.CANCELLED,
                                     kind=kind, chars=0, detail="отменено пользователем")
                stripped = line.strip()
                if not stripped or not stripped.startswith("data:"):
                    continue
                data = stripped[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    chunk = json.loads(data)
                except json.JSONDecodeError:
                    continue
                choices = chunk.get("choices") or []
                if not choices:
                    continue
                delta = choices[0].get("delta") or {}
                piece = delta.get("content")
                if isinstance(piece, str) and piece:
                    parts.append(piece)
                    current = "".join(parts)
                    degen = detector.check(current)
                    if degen:
                        return LLMResult(text=current,
                                         stop_reason=StopReason.DEGENERATED,
                                         kind=kind, chars=len(current),
                                         detail=degen)
                fr = choices[0].get("finish_reason")
                if fr:
                    finish_reason = str(fr)

        text = "".join(parts)
        if not text.strip():
            if finish_reason == "length":
                return LLMResult(text=text, stop_reason=StopReason.TRUNCATED,
                                 kind=kind, chars=len(text),
                                 detail=f"budget={max_tokens}")
            return LLMResult(text=text, stop_reason=StopReason.EMPTY,
                             kind=kind, chars=0)
        if finish_reason == "length":
            return LLMResult(text=text, stop_reason=StopReason.TRUNCATED,
                             kind=kind, chars=len(text),
                             detail=f"budget={max_tokens}")
        return LLMResult(text=text, stop_reason=StopReason.DONE,
                         kind=kind, chars=len(text))

    # ── обычный режим ────────────────────────────────────────

    async def _complete_regular(self, payload: Dict[str, Any],
                                kind: str, max_tokens: int) -> LLMResult:
        non_stream = {**payload, "stream": False}
        response = await self._client.post("/chat/completions", json=non_stream)
        response.raise_for_status()
        data = response.json()
        choices = data.get("choices") or []
        if not choices:
            return LLMResult(text="", stop_reason=StopReason.EMPTY,
                             kind=kind, chars=0)
        message = choices[0].get("message") or {}
        text = str(message.get("content") or "")
        finish_reason = str(choices[0].get("finish_reason") or "")

        if not text.strip():
            if finish_reason == "length":
                return LLMResult(text=text, stop_reason=StopReason.TRUNCATED,
                                 kind=kind, chars=len(text),
                                 detail=f"budget={max_tokens}")
            return LLMResult(text=text, stop_reason=StopReason.EMPTY,
                             kind=kind, chars=0)
        if finish_reason == "length":
            return LLMResult(text=text, stop_reason=StopReason.TRUNCATED,
                             kind=kind, chars=len(text),
                             detail=f"budget={max_tokens}")
        return LLMResult(text=text, stop_reason=StopReason.DONE,
                         kind=kind, chars=len(text))
