"""
llm_telemetry.py — инструментация вызовов LLM (этапы L0, L0.1, P2, правки 4–5).

Наблюдение без вмешательства в генерацию: обёртка вокруг httpx-клиента внутри
LLMClient перехватывает запросы и ответы, извлекает счётчики токенов, отделяет
символы размышления от символов содержимого и пишет журнал JSONL.

Бюджеты, температура и режим размышления задаются профилем LLM (этап P2),
который применяется обёрткой llm_profiles поверх этой телеметрии. Порядок
обёрток: httpx → телеметрия → профили. Телеметрия записывает фактические
параметры после подмены профилем.

L0.1: запись создаётся ДО попытки соединения и финализируется при любом
исходе, включая отказ соединения и ошибку статуса. Для ответов с ошибкой
сохраняется фрагмент тела сервера. Хвост размышления сохраняется для
диагностики зацикливания.

P2: явные метки вида вызова (kind) и профиля через CallContext; угадывание
вида по бюджету остаётся только резервом для старых журналов.

ПРАВКА 4: флаг размышления читается из фактического payload после подмены
профилем и пишется в каждую запись. Добавлены признаки действенности профиля:
profile_active (применён ли фактически) и profile_forced (принудительный ли).
Это позволяет отличить запрошенное размышление от наблюдаемого и не принять
отключённые профили за применённые.

ПРАВКА 5: идентичность прогона. Экземпляр Telemetry создаётся один раз на
запуск продукта, поэтому run_id уникален для каждой попытки автоматически.
В каждую запись пишутся run_id, product, run_tag и seq. Порядковый номер seq
нужен потому, что метка времени имеет точность до секунды, а медиана вызова
инструмента — доли секунды: сортировка по времени ломает порядок вызовов.

ПРАВКА ОБЛАСТИ: признак принуждения читается через resolver.forced_scope(),
который различает уровни «call» (одноразовый, ступень лестницы) и «run»
(липкий, --llm-profile). Это согласует телеметрию с разделением областей
в ProfileResolver и предотвращает ложную атрибуцию одноразового принуждения
как уровня прогона.
"""
from __future__ import annotations

import json
import time
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from rich.console import Console

THINK_OPEN = "<think>"
THINK_CLOSE = "</think>"
DEFAULT_CHARS_PER_TOKEN = 3.0
ERROR_BODY_LIMIT = 300
DEFAULT_REASONING_TAIL = 300
LEGACY_RUN_ID = "legacy"

console = Console()


# ── запись журнала ───────────────────────────────────────────

@dataclass
class CallRecord:
    ts: str = ""
    model: str = ""
    kind: str = "unknown"
    profile: str = "legacy"
    stream: bool = False
    injected_usage: bool = False
    injection_retry: bool = False
    thinking: Optional[bool] = None
    budget_clamped: bool = False

    # ── правка 5: идентичность прогона ───────────────────────
    run_id: str = LEGACY_RUN_ID
    product: str = ""
    run_tag: str = ""
    seq: int = 0

    # ── правка 4: действенность профиля ──────────────────────
    profile_active: bool = False
    profile_forced: bool = False
    forced_scope: str = ""              # "call" | "run" | ""

    prompt_messages: int = 0
    prompt_chars: int = 0
    max_tokens: int = 0
    temperature: Optional[float] = None
    repeat_penalty: Optional[float] = None

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    reasoning_tokens: int = 0
    tokens_source: str = "none"

    content_chars: int = 0
    reasoning_chars: int = 0
    reasoning_tail: str = ""
    think_chars: int = 0
    think_blocks: int = 0
    think_unclosed: bool = False
    sse_lines: int = 0

    finish_reason: str = ""
    empty_truncation: bool = False
    http_ok_empty: bool = False
    connect_failed: bool = False
    saw_done: bool = False
    parse_errors: int = 0

    http_status: int = 0
    elapsed_s: float = 0.0
    error: str = ""
    error_body: str = ""

    _content: List[str] = field(default_factory=list, repr=False)
    _reasoning_parts: List[str] = field(default_factory=list, repr=False)
    _usage: Dict[str, Any] = field(default_factory=dict, repr=False)
    _timings: Dict[str, Any] = field(default_factory=dict, repr=False)
    _started: float = 0.0
    _finalized: bool = False

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        for k in ("_content", "_reasoning_parts", "_usage", "_timings",
                  "_started", "_finalized"):
            d.pop(k, None)
        return d


# ── вспомогательное ──────────────────────────────────────────

def analyze_think(text: str) -> Tuple[int, int, bool]:
    """Считает блоки <think>…</think>: (число блоков, символов, есть незакрытый)."""
    blocks = chars = 0
    unclosed = False
    i = 0
    while True:
        a = text.find(THINK_OPEN, i)
        if a < 0:
            break
        b = text.find(THINK_CLOSE, a + len(THINK_OPEN))
        blocks += 1
        if b < 0:
            chars += len(text) - a
            unclosed = True
            break
        end = b + len(THINK_CLOSE)
        chars += end - a
        i = end
    return blocks, chars, unclosed


def _merge_usage(rec: CallRecord, chunk: Dict[str, Any]) -> None:
    usage = chunk.get("usage")
    if isinstance(usage, dict) and usage:
        rec._usage.update({k: v for k, v in usage.items() if v is not None})
    timings = chunk.get("timings")
    if isinstance(timings, dict) and timings:
        rec._timings.update({k: v for k, v in timings.items() if v is not None})


def _resolve_tokens(rec: CallRecord, chars_per_token: float) -> None:
    """Приоритет: usage → timings (llama.cpp) → оценка по символам."""
    u = rec._usage
    if u.get("completion_tokens") is not None or u.get("prompt_tokens") is not None:
        rec.prompt_tokens = int(u.get("prompt_tokens") or 0)
        rec.completion_tokens = int(u.get("completion_tokens") or 0)
        rec.total_tokens = int(u.get("total_tokens") or
                               rec.prompt_tokens + rec.completion_tokens)
        details = u.get("completion_tokens_details")
        if isinstance(details, dict):
            rec.reasoning_tokens = int(details.get("reasoning_tokens") or 0)
        if not rec.reasoning_tokens:
            rec.reasoning_tokens = int(u.get("reasoning_tokens") or 0)
        rec.tokens_source = "usage"
        return

    t = rec._timings
    if t.get("predicted_n") is not None or t.get("prompt_n") is not None:
        rec.prompt_tokens = int(t.get("prompt_n") or 0)
        rec.completion_tokens = int(t.get("predicted_n") or 0)
        rec.total_tokens = rec.prompt_tokens + rec.completion_tokens
        rec.tokens_source = "timings"
        return

    if rec.prompt_chars or rec.content_chars or rec.reasoning_chars:
        rec.prompt_tokens = int(rec.prompt_chars / chars_per_token)
        rec.completion_tokens = int(
            (rec.content_chars + rec.reasoning_chars) / chars_per_token)
        rec.total_tokens = rec.prompt_tokens + rec.completion_tokens
        rec.tokens_source = "estimate"
    else:
        rec.tokens_source = "none"


# ── телеметрия ───────────────────────────────────────────────

class Telemetry:
    def __init__(self, target: Any, config: Dict[str, Any], journal_path: Path,
                 product: Optional[str] = None,
                 run_tag: Optional[str] = None,
                 run_id: Optional[str] = None):
        llm_cfg = config.get("llm", {}) or {}
        tcfg = llm_cfg.get("telemetry", {}) or {}
        self.enabled = bool(tcfg.get("enabled", True))
        self.request_usage = bool(tcfg.get("request_usage", True))
        self.verbose = bool(tcfg.get("verbose", False))
        self.chars_per_token = float(tcfg.get("chars_per_token", DEFAULT_CHARS_PER_TOKEN))
        self.reasoning_tail_chars = int(tcfg.get("reasoning_tail_chars",
                                                 DEFAULT_REASONING_TAIL))
        self.model = str(llm_cfg.get("model", ""))
        self.journal_path = Path(journal_path)
        self.injection_rejected = False
        self.injection_note = ""
        self.last: Optional[CallRecord] = None
        self.calls = 0
        self.failures = 0

        # ── правка 5: идентичность прогона ───────────────────
        self.run_id = str(run_id) if run_id else uuid.uuid4().hex[:8]
        self.product = str(product or "")
        self.run_tag = str(run_tag or "")
        self.run_started = datetime.now().isoformat(timespec="seconds")
        self._seq = 0

        # ── правка 4: действенность профилей ─────────────────
        self.profiles_enabled = bool(llm_cfg.get("profiles_enabled", True))

        # P2: явные метки вида вызова и профиля
        self.current_kind: Optional[str] = None
        self.current_profile: Optional[str] = None
        self.current_profile_forced: bool = False
        self.current_forced_scope: str = ""

        self._target = target
        self._inner = getattr(target, "_client", None)
        self._explicit_kind: Optional[str] = None
        self._pending: Optional[CallRecord] = None

        budgets = llm_cfg.get("budgets", {}) or {}
        self._kind_by_budget: Dict[int, List[str]] = {}
        for kind, value in budgets.items():
            if isinstance(value, int):
                self._kind_by_budget.setdefault(value, []).append(kind)

    # ── установка и снятие ───────────────────────────────────

    def install(self) -> "Telemetry":
        if self.enabled and self._inner is not None:
            self.journal_path.parent.mkdir(parents=True, exist_ok=True)
            self._target._client = _ClientProxy(self._inner, self)
        return self

    def restore(self) -> None:
        self._flush_pending()
        if self._inner is not None:
            self._target._client = self._inner

    # ── контекст вызова (P2 + правка 4 + правка области) ─────

    def set_context(self, kind: Optional[str] = None,
                    profile: Optional[str] = None,
                    forced: Optional[bool] = None,
                    forced_scope: Optional[str] = None) -> None:
        """
        Явные метки вызова: вид, профиль, признак и область принуждения.
        Устанавливаются оркестратором через CallContext или билдером напрямую.
        Передача None сбрасывает соответствующую метку.

        forced_scope: "call" (одноразовое, ступень лестницы),
                      "run" (липкое, --llm-profile), "" (нет принуждения).
        """
        self.current_kind = kind
        self._explicit_kind = kind
        self.current_profile = profile
        if forced is not None:
            self.current_profile_forced = bool(forced)
        if forced_scope is not None:
            self.current_forced_scope = str(forced_scope)

    def bind_resolver(self, resolver: Any) -> None:
        """
        Привязывает резолвер профилей для чтения признаков действенности.
        Вызывается оркестратором после install_profiles: телеметрия сама
        не знает, поставлена ли обёртка профилей.
        """
        self._resolver = resolver
        if resolver is not None:
            self.profiles_enabled = bool(getattr(resolver, "enabled", True))

    # ── формирование записи ──────────────────────────────────

    def begin(self, payload: Optional[Dict[str, Any]], stream: bool,
              injected: bool) -> CallRecord:
        self._flush_pending()
        self._seq += 1
        rec = CallRecord(ts=datetime.now().isoformat(timespec="seconds"),
                         model=self.model, stream=stream, injected_usage=injected)
        rec._started = time.monotonic()

        # правка 5: идентичность прогона
        rec.run_id = self.run_id
        rec.product = self.product
        rec.run_tag = self.run_tag
        rec.seq = self._seq

        if isinstance(payload, dict):
            rec.max_tokens = int(payload.get("max_tokens") or 0)
            rec.temperature = payload.get("temperature")
            rec.repeat_penalty = payload.get("repeat_penalty")
            # правка 4: фактический флаг после подмены профилем
            kwargs = payload.get("chat_template_kwargs") or {}
            if isinstance(kwargs, dict) and "enable_thinking" in kwargs:
                rec.thinking = bool(kwargs["enable_thinking"])
            messages = payload.get("messages") or []
            rec.prompt_messages = len(messages)
            rec.prompt_chars = sum(len(str(m.get("content") or "")) for m in messages)

        rec.kind = self._explicit_kind or self._infer_kind(rec.max_tokens)
        rec.profile = self.current_profile or "legacy"

        # правка 4 + правка области: действенность и область принуждения
        resolver = getattr(self, "_resolver", None)
        if resolver is not None:
            rec.profile_active = bool(getattr(resolver, "enabled", False))
            info = getattr(resolver, "last_info", {}) or {}
            rec.profile_forced = bool(info.get("forced", False))
            rec.budget_clamped = bool(info.get("clamped", False))
            scope = info.get("forced_scope", "")
            rec.forced_scope = str(scope) if scope else ""
        else:
            rec.profile_active = False
            rec.profile_forced = self.current_profile_forced
            rec.forced_scope = self.current_forced_scope

        self._pending = rec
        return rec

    def _infer_kind(self, max_tokens: int) -> str:
        kinds = self._kind_by_budget.get(max_tokens)
        if not kinds:
            return "unknown"
        return "|".join(sorted(kinds))

    def note_injection_rejected(self, status: int, body: str) -> None:
        self.injection_rejected = True
        self.request_usage = False
        self.injection_note = f"HTTP {status}: {body[:200]}"

    def _flush_pending(self) -> None:
        """Гарантия: каждая начатая запись будет записана ровно один раз."""
        rec = self._pending
        if rec is not None and not rec._finalized:
            self.finalize(rec, error=rec.error or "ответ не разобран потребителем")

    # ── разбор ответа ────────────────────────────────────────

    def feed_sse_line(self, rec: CallRecord, line: str) -> None:
        s = line.strip()
        if not s:
            return
        rec.sse_lines += 1
        if not s.startswith("data:"):
            return
        data = s[5:].strip()
        if data == "[DONE]":
            rec.saw_done = True
            return
        try:
            chunk = json.loads(data)
        except (json.JSONDecodeError, ValueError):
            rec.parse_errors += 1
            return
        if not isinstance(chunk, dict):
            return
        _merge_usage(rec, chunk)
        for choice in chunk.get("choices") or []:
            if not isinstance(choice, dict):
                continue
            delta = choice.get("delta") or {}
            piece = delta.get("content")
            if isinstance(piece, str) and piece:
                rec._content.append(piece)
            for key in ("reasoning_content", "reasoning"):
                thought = delta.get(key)
                if isinstance(thought, str) and thought:
                    rec.reasoning_chars += len(thought)
                    rec._reasoning_parts.append(thought)
                    break
            finish = choice.get("finish_reason")
            if finish:
                rec.finish_reason = str(finish)

    def feed_json(self, rec: CallRecord, data: Any) -> None:
        if not isinstance(data, dict):
            return
        _merge_usage(rec, data)
        for choice in data.get("choices") or []:
            if not isinstance(choice, dict):
                continue
            message = choice.get("message") or {}
            content = message.get("content")
            if isinstance(content, str) and content:
                rec._content.append(content)
            for key in ("reasoning_content", "reasoning"):
                thought = message.get(key)
                if isinstance(thought, str) and thought:
                    rec.reasoning_chars += len(thought)
                    rec._reasoning_parts.append(thought)
                    break
            finish = choice.get("finish_reason")
            if finish:
                rec.finish_reason = str(finish)

    def finalize(self, rec: CallRecord, status: int = 0, error: str = "") -> None:
        if rec._finalized:
            return
        rec._finalized = True
        if status:
            rec.http_status = status
        if error and not rec.error:
            rec.error = error[:ERROR_BODY_LIMIT]
        rec.elapsed_s = round(time.monotonic() - rec._started, 3)

        text = "".join(rec._content)
        rec.content_chars = len(text)
        rec.think_blocks, rec.think_chars, rec.think_unclosed = analyze_think(text)

        if rec._reasoning_parts:
            full_reasoning = "".join(rec._reasoning_parts)
            tail_len = self.reasoning_tail_chars
            rec.reasoning_tail = (full_reasoning[-tail_len:]
                                  if len(full_reasoning) > tail_len else full_reasoning)

        rec.empty_truncation = (rec.finish_reason == "length" and rec.content_chars == 0)
        rec.http_ok_empty = (200 <= rec.http_status < 300
                             and rec.content_chars == 0
                             and rec.reasoning_chars == 0
                             and not rec.error)
        _resolve_tokens(rec, self.chars_per_token)
        self.last = rec
        self.calls += 1
        if rec.error or rec.http_status >= 400 or rec.http_ok_empty:
            self.failures += 1
        self._write(rec)
        if self._pending is rec:
            self._pending = None
        self._report(rec)

    def _write(self, rec: CallRecord) -> None:
        if not self.enabled:
            return
        try:
            with open(self.journal_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec.to_dict(), ensure_ascii=False) + "\n")
        except OSError:
            pass

    def _report(self, rec: CallRecord) -> None:
        """Провал печатается сразу: вид вызова, статус, сообщение сервера, вход."""
        if not self.enabled:
            return
        bad = bool(rec.error) or rec.http_status >= 400 or rec.http_ok_empty
        if bad:
            bits = [f"kind={rec.kind}"]
            if rec.profile and rec.profile != "legacy":
                mark = "" if rec.profile_active else " (не применён)"
                bits.append(f"profile={rec.profile}{mark}")
            if rec.http_status:
                bits.append(f"HTTP {rec.http_status}")
            if rec.connect_failed:
                bits.append("соединение не установлено")
            if rec.error:
                bits.append(rec.error[:160])
            if rec.error_body:
                bits.append("ответ сервера: " + rec.error_body[:200])
            bits.append(f"вход≈{rec.prompt_tokens} ток. ({rec.prompt_chars} симв.)")
            if rec.sse_lines:
                bits.append(f"SSE-строк {rec.sse_lines}")
            console.print("⚠ LLM-вызов не выполнен: " + " | ".join(bits),
                          style="red", markup=False)
        elif self.verbose:
            think = "вкл" if rec.thinking else ("выкл" if rec.thinking is False else "?")
            scope = f", принуждение={rec.forced_scope}" if rec.forced_scope else ""
            console.print(f"· {rec.kind} [{rec.profile}] #{rec.seq}: "
                          f"{rec.prompt_tokens}→{rec.completion_tokens} ток., "
                          f"размышление={think}{scope}, {rec.elapsed_s} с",
                          style="dim", markup=False)

    # ── сводка прогона ───────────────────────────────────────

    def run_summary(self) -> Dict[str, Any]:
        """Сведения о прогоне для шапки и итога оркестратора."""
        return {"run_id": self.run_id, "product": self.product,
                "run_tag": self.run_tag, "started": self.run_started,
                "calls": self.calls, "failures": self.failures,
                "journal": str(self.journal_path)}


# ── контекст вызова (P2 + правка 4 + правка области) ─────────

class CallContext:
    """
    Область видимости меток вызова: вид, профиль, область принуждения.
    Гарантирует снятие меток даже при исключении.

    ПРАВКА ОБЛАСТИ: признак принуждения читается через resolver.forced_scope(),
    который различает уровни «call» и «run». При выходе восстанавливается
    предыдущее значение области, а не просто сбрасывается в False.

    Использование:
        with CallContext(telemetry, resolver, kind="subsystems"):
            res = await llm.complete(messages, kind="subsystems")
    """

    def __init__(self, telemetry: Any, resolver: Any = None,
                 kind: Optional[str] = None, role: Optional[str] = None):
        self._tel = telemetry
        self._res = resolver
        self._kind = kind
        self._role = role
        self._prev_kind: Optional[str] = None
        self._prev_profile: Optional[str] = None
        self._prev_forced: bool = False
        self._prev_forced_scope: str = ""

    def __enter__(self):
        self._prev_kind = getattr(self._tel, "current_kind", None)
        self._prev_profile = getattr(self._tel, "current_profile", None)
        self._prev_forced = getattr(self._tel, "current_profile_forced", False)
        self._prev_forced_scope = getattr(self._tel, "current_forced_scope", "")
        name = None
        forced = False
        scope = ""
        if self._res is not None and self._kind:
            if self._role is not None:
                self._res.set_context(role=self._role)
            profile = self._res.resolve(self._kind)
            name = profile.name
            if hasattr(self._res, "forced_scope"):
                scope = self._res.forced_scope() or ""
            else:
                override = getattr(self._res, "_override", None)
                call_override = getattr(self._res, "_call_override", None)
                scope = "call" if call_override else ("run" if override else "")
            forced = bool(scope)
        if hasattr(self._tel, "set_context"):
            self._tel.set_context(kind=self._kind, profile=name,
                                  forced=forced, forced_scope=scope)
        return self

    def __exit__(self, exc_type, exc, tb):
        if hasattr(self._tel, "set_context"):
            self._tel.set_context(kind=self._prev_kind, profile=self._prev_profile,
                                  forced=self._prev_forced,
                                  forced_scope=self._prev_forced_scope)
        if self._res is not None:
            self._res.clear_role()
        return False


# ── обёртки httpx ────────────────────────────────────────────

class _ResponseProxy:
    """Прозрачная обёртка ответа: содержимое не изменяется, только учитывается."""

    def __init__(self, inner: Any, rec: CallRecord, tel: Telemetry):
        self._inner = inner
        self._rec = rec
        self._tel = tel

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    async def aiter_lines(self):
        async for line in self._inner.aiter_lines():
            self._tel.feed_sse_line(self._rec, line)
            yield line

    async def aiter_text(self, *args, **kwargs):
        buffer = ""
        async for piece in self._inner.aiter_text(*args, **kwargs):
            buffer += piece
            while "\n" in buffer:
                line, buffer = buffer.split("\n", 1)
                self._tel.feed_sse_line(self._rec, line)
            yield piece
        if buffer:
            self._tel.feed_sse_line(self._rec, buffer)

    def json(self, *args, **kwargs):
        data = self._inner.json(*args, **kwargs)
        self._tel.feed_json(self._rec, data)
        self._tel.finalize(self._rec, status=getattr(self._inner, "status_code", 0))
        return data


class _StreamContext:
    def __init__(self, inner: Any, tel: Telemetry, method: str, url: str,
                 kwargs: Dict[str, Any]):
        self._inner = inner
        self._tel = tel
        self._method = method
        self._url = url
        self._kwargs = kwargs
        self._cm = None
        self._resp = None
        self._rec: Optional[CallRecord] = None

    async def _close_cm(self) -> None:
        if self._cm is not None:
            try:
                await self._cm.__aexit__(None, None, None)
            except Exception:
                pass
            self._cm = None

    @staticmethod
    async def _read_error_body(resp: Any) -> str:
        try:
            await resp.aread()
        except Exception:
            pass
        try:
            return (resp.text or "")[:ERROR_BODY_LIMIT]
        except Exception:
            return ""

    async def __aenter__(self):
        payload = self._kwargs.get("json")
        streaming = isinstance(payload, dict) and bool(payload.get("stream"))
        inject = self._tel.request_usage and streaming

        # Запись создаётся ДО соединения: отказ соединения тоже попадёт в журнал
        self._rec = self._tel.begin(payload, stream=True, injected=inject)
        try:
            kwargs = self._kwargs
            if inject:
                kwargs = {**self._kwargs,
                          "json": {**payload, "stream_options": {"include_usage": True}}}
            self._cm = self._inner.stream(self._method, self._url, **kwargs)
            self._resp = await self._cm.__aenter__()
            status = getattr(self._resp, "status_code", 0)

            # Сервер отверг расширенный запрос — повторяем без дополнительного поля
            if inject and 400 <= status < 500:
                body = await self._read_error_body(self._resp)
                await self._close_cm()
                self._tel.note_injection_rejected(status, body)
                inject = False
                self._rec.injected_usage = False
                self._rec.injection_retry = True
                self._resp = None
                self._cm = self._inner.stream(self._method, self._url, **self._kwargs)
                self._resp = await self._cm.__aenter__()
                status = getattr(self._resp, "status_code", 0)

            if status >= 400:
                self._rec.http_status = status
                self._rec.error_body = await self._read_error_body(self._resp)
        except Exception as e:
            self._rec.connect_failed = self._resp is None
            self._tel.finalize(self._rec,
                               status=getattr(self._resp, "status_code", 0),
                               error=f"{type(e).__name__}: {e}")
            await self._close_cm()
            raise

        return _ResponseProxy(self._resp, self._rec, self._tel)

    async def __aexit__(self, exc_type, exc, tb):
        status = getattr(self._resp, "status_code", 0)
        error = f"{type(exc).__name__}: {exc}" if exc else ""
        if self._rec is not None:
            self._tel.finalize(self._rec, status=status, error=error)
        if self._cm is not None:
            return await self._cm.__aexit__(exc_type, exc, tb)
        return False


class _ClientProxy:
    """Делегирует всё исходному клиенту, наблюдая только вызовы генерации."""

    def __init__(self, inner: Any, tel: Telemetry):
        self._inner = inner
        self._tel = tel

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    def stream(self, method: str, url: str, **kwargs):
        return _StreamContext(self._inner, self._tel, method, url, kwargs)

    async def post(self, url: str, **kwargs):
        rec = self._tel.begin(kwargs.get("json"), stream=False, injected=False)
        try:
            resp = await self._inner.post(url, **kwargs)
        except Exception as e:
            rec.connect_failed = True
            self._tel.finalize(rec, error=f"{type(e).__name__}: {e}")
            raise

        status = getattr(resp, "status_code", 0)
        rec.http_status = status
        if status >= 400:
            try:
                rec.error_body = (resp.text or "")[:ERROR_BODY_LIMIT]
            except Exception:
                pass
            # Финализируем сразу: потребитель может не дойти до .json()
            self._tel.finalize(rec, status=status, error=f"HTTP {status}")
        return _ResponseProxy(resp, rec, self._tel)

    async def get(self, url: str, **kwargs):
        return await self._inner.get(url, **kwargs)

    async def aclose(self):
        return await self._inner.aclose()


# ── публичная точка входа ────────────────────────────────────

def install_telemetry(llm_client: Any, config: Dict[str, Any],
                      journal_path: Path,
                      product: Optional[str] = None,
                      run_tag: Optional[str] = None,
                      run_id: Optional[str] = None) -> Telemetry:
    """
    Устанавливает наблюдение на LLMClient. Возвращает объект Telemetry;
    для снятия — telemetry.restore(). При llm.telemetry.enabled=false
    обёртка не ставится, журнал не пишется.

    product и run_tag попадают в каждую запись журнала (правка 5) и
    позволяют отделить один прогон от другого при накопительном журнале.
    """
    return Telemetry(llm_client, config, Path(journal_path),
                     product=product, run_tag=run_tag, run_id=run_id).install()
