"""
llm_probe.py — опрос сервера LLM: модель, настройки, пределы контекста (этап P1).

Запуск:
    python llm_probe.py                      # быстрый опрос без генерации
    python llm_probe.py --measure            # + измерение пределов зондами
    python llm_probe.py --measure --deep     # + подбор предела двоичным поиском
    python llm_probe.py --json report.json   # машинно-читаемый отчёт
    python llm_probe.py --url http://host:1337/v1 --model name

Ничего не изменяет на сервере. Зонды --measure выполняют короткие генерации.

P1: контекст извлекается из /v1/models (context_length, meta.n_ctx), тип сервера
определяется по owned_by и наличию timings, наполнитель калибруется по
фактическому prompt_tokens, /metrics опрашивается с параметром model.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import re
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import httpx
from rich.console import Console
from rich.table import Table

console = Console()

FILLER_UNIT = "data point number seven analysis sample "
THINK_RX = re.compile(r"<think>(.*?)</think>", re.DOTALL)
DEFAULT_CHARS_PER_TOKEN = 2.4


@dataclass
class ProbeReport:
    base_url: str = ""
    server_kind: str = "неизвестен"
    reachable: bool = False
    model_declared: str = ""
    model_served: List[str] = field(default_factory=list)
    model_match: Optional[bool] = None

    n_ctx: Optional[int] = None
    n_ctx_source: str = ""
    n_ctx_per_slot: Optional[int] = None
    n_batch: Optional[int] = None
    n_ubatch: Optional[int] = None
    parallel_slots: Optional[int] = None
    total_slots: Optional[int] = None

    default_sampling: Dict[str, Any] = field(default_factory=dict)
    chat_template_head: str = ""
    server_flags: Dict[str, Any] = field(default_factory=dict)
    build_info: Dict[str, Any] = field(default_factory=dict)
    endpoints: Dict[str, Any] = field(default_factory=dict)
    raw_props: Dict[str, Any] = field(default_factory=dict)
    model_cards: Dict[str, Any] = field(default_factory=dict)

    measurements: Dict[str, Any] = field(default_factory=dict)
    notes: List[str] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# ── вспомогательное ──────────────────────────────────────────

def origin_of(base_url: str) -> str:
    u = base_url.rstrip("/")
    for suffix in ("/v1", "/api/v1", "/openai/v1"):
        if u.endswith(suffix):
            return u[: -len(suffix)]
    return u


def flatten(obj: Any, prefix: str = "") -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    if isinstance(obj, dict):
        for k, v in obj.items():
            key = f"{prefix}.{k}" if prefix else str(k)
            out.update(flatten(v, key))
    elif isinstance(obj, list):
        out[prefix] = f"<список из {len(obj)}>"
    else:
        out[prefix] = obj
    return out


def find_key(flat: Dict[str, Any], *names: str) -> Tuple[Optional[Any], str]:
    for name in names:
        for key, value in flat.items():
            if key == name or key.endswith("." + name):
                return value, key
    for name in names:
        for key, value in flat.items():
            if name in key.lower() and isinstance(value, (int, float)):
                return value, key
    return None, ""


def filler_for_tokens(n: int, chars_per_token: float) -> str:
    """Текст примерно на n токенов при известном коэффициенте символов на токен."""
    target_chars = max(8, int(n * chars_per_token))
    repeats = max(1, target_chars // len(FILLER_UNIT) + 1)
    return (FILLER_UNIT * repeats)[:target_chars]


# ── опрос служебных эндпоинтов ───────────────────────────────

async def get_json(client: httpx.AsyncClient, url: str,
                   timeout: float = 10.0) -> Tuple[int, Any]:
    try:
        r = await client.get(url, timeout=timeout)
    except Exception as e:
        return 0, f"{type(e).__name__}: {e}"
    try:
        return r.status_code, r.json()
    except Exception:
        return r.status_code, (r.text or "")[:4000]


async def collect_endpoints(rep: ProbeReport, client: httpx.AsyncClient,
                            api_root: str, origin: str) -> None:
    model_q = rep.model_declared or ""
    candidates = [
        ("models", f"{api_root}/models"),
        ("props", f"{origin}/props"),
        ("health", f"{origin}/health"),
        ("slots", f"{origin}/slots"),
        ("metrics", f"{origin}/metrics?model={model_q}" if model_q else f"{origin}/metrics"),
        ("version", f"{origin}/v1/version"),
        ("api_version", f"{origin}/api/version"),
        ("api_tags", f"{origin}/api/tags"),
    ]
    for name, url in candidates:
        status, body = await get_json(client, url)
        rep.endpoints[name] = {"url": url, "status": status,
                               "kind": type(body).__name__}
        if status == 200 and isinstance(body, dict):
            rep.endpoints[name]["body"] = body
        elif status == 200 and isinstance(body, str):
            rep.endpoints[name]["text_head"] = body[:2000]
        elif status:
            rep.endpoints[name]["error"] = str(body)[:200]


def extract_models(rep: ProbeReport) -> None:
    """Основной источник контекста: карточки моделей в /v1/models."""
    body = rep.endpoints.get("models", {}).get("body")
    if not isinstance(body, dict):
        return
    for item in body.get("data") or []:
        if not isinstance(item, dict) or not item.get("id"):
            continue
        mid = str(item["id"])
        rep.model_served.append(mid)
        rep.model_cards[mid] = item
        owner = str(item.get("owned_by", ""))
        if owner:
            rep.build_info.setdefault("owners", {})[mid] = owner

        if rep.model_declared and mid != rep.model_declared:
            continue
        flat = flatten(item)
        value, key = find_key(flat, "context_length", "n_ctx", "max_context_length",
                              "context_window", "n_ctx_train")
        if isinstance(value, (int, float)) and value > 0 and rep.n_ctx is None:
            rep.n_ctx = int(value)
            rep.n_ctx_source = f"/v1/models → {mid}.{key}"

    tags = rep.endpoints.get("api_tags", {}).get("body")
    if isinstance(tags, dict):
        for item in tags.get("models") or []:
            if isinstance(item, dict) and item.get("name"):
                rep.model_served.append(str(item["name"]))

    if rep.model_declared and rep.model_served:
        rep.model_match = any(rep.model_declared == m or rep.model_declared in m
                              for m in rep.model_served)


def detect_server(rep: ProbeReport) -> None:
    ep = rep.endpoints
    owners = " ".join(str(v) for v in rep.build_info.get("owners", {}).values()).lower()
    if isinstance(ep.get("props", {}).get("body"), dict) or "llama.cpp" in owners:
        rep.server_kind = "llama.cpp server"
    elif ep.get("api_version", {}).get("status") == 200:
        rep.server_kind = "Ollama"
    elif ep.get("api_tags", {}).get("status") == 200:
        rep.server_kind = "Ollama-совместимый"
    elif ep.get("models", {}).get("status") == 200:
        rep.server_kind = "OpenAI-совместимый (тип не определён)"
    if len(rep.model_served) > 1:
        rep.notes.append(f"Сервер отдаёт несколько моделей ({len(rep.model_served)}) — "
                         f"работает как маршрутизатор; контекст может отличаться по моделям.")


def extract_props(rep: ProbeReport) -> None:
    props = rep.endpoints.get("props", {}).get("body")
    if not isinstance(props, dict):
        return
    rep.raw_props = props
    flat = flatten(props)

    value, key = find_key(flat, "n_ctx", "n_ctx_train", "context_length", "num_ctx")
    if isinstance(value, (int, float)) and value > 0:
        rep.n_ctx = int(value)
        rep.n_ctx_source = f"/props → {key}"

    for attr, names in (("n_batch", ("n_batch",)), ("n_ubatch", ("n_ubatch",)),
                        ("parallel_slots", ("n_parallel", "parallel")),
                        ("total_slots", ("total_slots",))):
        value, _ = find_key(flat, *names)
        if isinstance(value, (int, float)):
            setattr(rep, attr, int(value))

    gen = props.get("default_generation_settings")
    if isinstance(gen, dict):
        params = gen.get("params")
        if isinstance(params, dict):
            rep.default_sampling = {k: v for k, v in params.items()
                                    if not isinstance(v, (dict, list))}
        gctx, gkey = find_key(flatten(gen), "n_ctx")
        if isinstance(gctx, (int, float)) and gctx > 0:
            rep.n_ctx_per_slot = int(gctx)

    template = props.get("chat_template")
    if isinstance(template, str):
        rep.chat_template_head = template[:600]
    for flag in ("webui", "api_keys", "endpoint_slots", "endpoint_props",
                 "endpoint_metrics", "post_sampling_probs"):
        if flag in props:
            rep.server_flags[flag] = props[flag]
    for key in ("build_info", "version", "model_alias", "model_path", "n_gpu_layers"):
        if key in props:
            rep.build_info[key] = props[key]

    if rep.n_ctx and rep.n_ctx_per_slot and rep.n_ctx_per_slot < rep.n_ctx:
        rep.notes.append(
            f"Контекст делится между слотами: общий {rep.n_ctx}, "
            f"на слот {rep.n_ctx_per_slot}. Бюджет планировать по значению на слот.")


def extract_metrics(rep: ProbeReport) -> None:
    text = rep.endpoints.get("metrics", {}).get("text_head", "")
    if not isinstance(text, str) or not text:
        return
    for line in text.splitlines():
        if line.startswith("#"):
            continue
        m = re.match(r"(?:llamacpp:)?(\w+)(?:\{[^}]*\})?\s+([0-9.eE+-]+)", line)
        if not m:
            continue
        name, raw = m.group(1), m.group(2)
        try:
            value = float(raw)
        except ValueError:
            continue
        if "n_ctx" in name and rep.n_ctx is None:
            rep.n_ctx = int(value)
            rep.n_ctx_source = f"/metrics → {name}"
        rep.build_info.setdefault("metrics", {})[name] = value


def extract_health(rep: ProbeReport) -> None:
    body = rep.endpoints.get("health", {}).get("body")
    if isinstance(body, dict):
        rep.build_info["health"] = body


# ── зонды ────────────────────────────────────────────────────

async def one_shot(client: httpx.AsyncClient, url: str, payload: Dict[str, Any],
                   timeout: float) -> Dict[str, Any]:
    started = time.monotonic()
    out: Dict[str, Any] = {"ok": False, "status": 0, "elapsed_s": 0.0}
    try:
        r = await client.post(url, json=payload, timeout=timeout)
    except Exception as e:
        out["error"] = f"{type(e).__name__}: {e}"
        out["elapsed_s"] = round(time.monotonic() - started, 2)
        return out
    out["status"] = r.status_code
    out["elapsed_s"] = round(time.monotonic() - started, 2)
    try:
        data = r.json()
    except Exception:
        out["error"] = (r.text or "")[:400]
        return out
    if r.status_code >= 400:
        out["error"] = json.dumps(data, ensure_ascii=False)[:500]
        return out

    choice = (data.get("choices") or [{}])[0]
    message = choice.get("message") or {}
    content = message.get("content") or ""
    reasoning = message.get("reasoning_content") or message.get("reasoning") or ""
    think_blocks = len(THINK_RX.findall(content))
    think_chars = sum(len(m.group(0)) for m in THINK_RX.finditer(content))
    usage = data.get("usage") or {}
    timings = data.get("timings") or {}
    out.update(ok=True, content_chars=len(content), content_head=content[:160],
               reasoning_chars=len(reasoning),
               reasoning_tail=reasoning[-300:] if reasoning else "",
               think_blocks=think_blocks, think_chars=think_chars,
               finish_reason=choice.get("finish_reason") or "",
               prompt_tokens=usage.get("prompt_tokens") or timings.get("prompt_n"),
               completion_tokens=usage.get("completion_tokens") or timings.get("predicted_n"),
               usage=usage, timings=timings, served_model=data.get("model", ""))
    return out


def base_payload(model: str, max_tokens: int) -> Dict[str, Any]:
    return {"model": model, "max_tokens": max_tokens, "temperature": 0.0,
            "stream": False,
            "messages": [{"role": "user", "content": "Ответь одним словом: готов"}]}


async def probe_baseline(rep: ProbeReport, client: httpx.AsyncClient,
                         url: str, model: str, timeout: float) -> Dict[str, Any]:
    res = await one_shot(client, url, base_payload(model, 64), timeout)
    rep.measurements["baseline"] = res
    if res.get("ok"):
        if res.get("served_model") and res["served_model"] not in rep.model_served:
            rep.model_served.append(res["served_model"])
        if res.get("timings"):
            rep.build_info["timings_sample"] = res["timings"]
            if "llama.cpp" not in rep.server_kind:
                rep.server_kind += " (признаки llama.cpp: timings в ответе)"
    else:
        rep.errors.append(f"Базовый зонд не прошёл: {res.get('error', '?')}")
    return res


async def calibrate_filler(rep: ProbeReport, client: httpx.AsyncClient, url: str,
                           model: str, timeout: float) -> float:
    """Определяет фактический коэффициент символов на токен для наполнителя."""
    target = 1000
    text = filler_for_tokens(target, DEFAULT_CHARS_PER_TOKEN)
    payload = base_payload(model, 8)
    payload["messages"] = [{"role": "user", "content": text}]
    res = await one_shot(client, url, payload, timeout)
    actual = res.get("prompt_tokens") or 0
    if actual > 100:
        cpt = round(len(text) / actual, 3)
        rep.measurements["filler_calibration"] = {
            "chars": len(text), "prompt_tokens": actual, "chars_per_token": cpt}
        rep.notes.append(f"Наполнитель откалиброван: {cpt} символа на токен "
                         f"(проверено на {actual} токенах).")
        return cpt
    rep.measurements["filler_calibration"] = {"error": res.get("error", "нет счётчика")}
    return DEFAULT_CHARS_PER_TOKEN


async def probe_thinking(rep: ProbeReport, client: httpx.AsyncClient, url: str,
                         model: str, timeout: float) -> None:
    results: Dict[str, Any] = {}
    for label, flag in (("thinking_on", True), ("thinking_off", False)):
        payload = base_payload(model, 512)
        payload["chat_template_kwargs"] = {"enable_thinking": flag}
        payload["messages"] = [{"role": "user",
                                "content": "Сколько будет 17 умножить на 23? Ответь числом."}]
        res = await one_shot(client, url, payload, timeout)
        results[label] = {k: res.get(k) for k in
                          ("ok", "status", "content_chars", "reasoning_chars",
                           "think_blocks", "think_chars", "finish_reason",
                           "completion_tokens", "reasoning_tail", "error")}
    rep.measurements["thinking"] = results
    on, off = results["thinking_on"], results["thinking_off"]
    if on.get("ok") and off.get("ok"):
        on_r = (on.get("reasoning_chars") or 0) + (on.get("think_chars") or 0)
        off_r = (off.get("reasoning_chars") or 0) + (off.get("think_chars") or 0)
        if on_r > 0 and off_r == 0:
            rep.notes.append("Флаг enable_thinking управляет размышлением.")
        elif on_r == 0 and off_r == 0:
            rep.notes.append("Размышление не наблюдается ни при true, ни при false.")
        elif on_r > 0 and off_r > 0:
            rep.notes.append("Размышление присутствует при обоих значениях флага — "
                             "управление через chat_template_kwargs не работает.")
        if (on.get("think_blocks") or 0) > 0:
            rep.notes.append("Размышление приходит ВНУТРИ содержимого блоками <think>.")
        c_on = on.get("completion_tokens") or 0
        c_off = off.get("completion_tokens") or 0
        if c_off and c_on > c_off * 3:
            rep.notes.append(f"На простой задаче размышление увеличило расход выхода "
                             f"в {c_on / c_off:.0f} раз ({c_off} → {c_on} токенов) "
                             f"при том же ответе.")


async def probe_output_budget(rep: ProbeReport, client: httpx.AsyncClient, url: str,
                              model: str, timeout: float, caps: List[int]) -> None:
    results = []
    for cap in caps:
        payload = base_payload(model, cap)
        payload["messages"] = [{"role": "user", "content":
                                "Перечисли числа от 1 до 500 через пробел, без пояснений."}]
        res = await one_shot(client, url, payload, timeout)
        results.append({"cap": cap, "ok": res.get("ok"), "status": res.get("status"),
                        "completion_tokens": res.get("completion_tokens"),
                        "finish_reason": res.get("finish_reason"),
                        "content_chars": res.get("content_chars"),
                        "error": (res.get("error") or "")[:200]})
        if not res.get("ok") and res.get("status") in (400, 422):
            break
    rep.measurements["output_budget"] = results
    accepted = [r["cap"] for r in results if r.get("ok")]
    if accepted:
        rep.notes.append(f"Сервер принимает max_tokens до {max(accepted)}.")
    stopped = [r for r in results if r.get("finish_reason") == "stop"]
    if len(stopped) >= 2:
        counts = {r["completion_tokens"] for r in stopped}
        if len(counts) == 1:
            rep.notes.append("При разных бюджетах выше порога модель выдаёт одинаковый "
                             "объём и завершается сама — большой бюджет не растягивает генерацию.")


async def probe_context(rep: ProbeReport, client: httpx.AsyncClient, url: str,
                        model: str, timeout: float, sizes: List[int],
                        deep: bool, cpt: float) -> None:
    results = []
    last_ok = 0
    first_fail = None
    for size in sizes:
        payload = base_payload(model, 16)
        payload["messages"] = [{"role": "user", "content": filler_for_tokens(size, cpt)}]
        res = await one_shot(client, url, payload, timeout)
        results.append({"requested_tokens": size, "ok": res.get("ok"),
                        "status": res.get("status"),
                        "prompt_tokens": res.get("prompt_tokens"),
                        "error": (res.get("error") or "")[:220]})
        if res.get("ok"):
            last_ok = res.get("prompt_tokens") or size
        else:
            first_fail = size
            break

    if deep and first_fail and last_ok:
        lo, hi = last_ok, first_fail
        while hi - lo > max(256, lo // 20):
            mid = (lo + hi) // 2
            payload = base_payload(model, 16)
            payload["messages"] = [{"role": "user",
                                    "content": filler_for_tokens(mid, cpt)}]
            res = await one_shot(client, url, payload, timeout)
            actual = res.get("prompt_tokens") or mid
            results.append({"requested_tokens": mid, "ok": res.get("ok"),
                            "status": res.get("status"), "prompt_tokens": actual,
                            "error": (res.get("error") or "")[:220], "bisect": True})
            if res.get("ok"):
                lo = actual
            else:
                hi = mid
        rep.measurements["context_limit_measured"] = lo

    rep.measurements["context"] = results
    if last_ok:
        rep.notes.append(f"Подтверждённый приём входа: не менее {last_ok} токенов.")
    truncated = [r for r in results
                 if r.get("ok") and r.get("prompt_tokens")
                 and r["prompt_tokens"] < r["requested_tokens"] * 0.8]
    if truncated:
        rep.notes.append("Часть запрошенного входа не была принята — возможно молчаливое "
                         "усечение; сравнивайте «запрошено» и «принято».")


# ── отображение ──────────────────────────────────────────────

def kv_table(title: str, rows: List[Tuple[str, Any]]) -> None:
    if not rows:
        return
    t = Table(title=title, show_header=False, pad_edge=False)
    t.add_column("Параметр", overflow="fold")
    t.add_column("Значение", overflow="fold")
    for k, v in rows:
        t.add_row(str(k), "—" if v is None or v == "" else str(v))
    console.print(t)


def render(rep: ProbeReport) -> None:
    console.print(f"\n[bold]Сервер:[/bold] {rep.base_url}")
    console.print(f"[bold]Тип:[/bold] {rep.server_kind}   "
                  f"[bold]доступен:[/bold] {'да' if rep.reachable else 'нет'}")
    kv_table("Модель", [
        ("Заявлена в конфиге", rep.model_declared),
        ("Отдаётся сервером", ", ".join(rep.model_served) or "—"),
        ("Совпадение", {True: "да", False: "НЕТ", None: "—"}[rep.model_match]),
    ])
    kv_table("Контекст и batching", [
        ("n_ctx", rep.n_ctx), ("Источник n_ctx", rep.n_ctx_source),
        ("n_ctx на слот", rep.n_ctx_per_slot),
        ("Параллельных слотов", rep.parallel_slots),
        ("Всего слотов", rep.total_slots),
        ("n_batch", rep.n_batch), ("n_ubatch", rep.n_ubatch),
    ])
    if rep.default_sampling:
        kv_table("Параметры генерации по умолчанию", sorted(rep.default_sampling.items()))
    if rep.build_info:
        kv_table("Сборка и состояние",
                 [(k, v) for k, v in rep.build_info.items()
                  if k not in ("metrics", "timings_sample")])
    if rep.server_flags:
        kv_table("Флаги сервера", sorted(rep.server_flags.items()))

    t = Table(title="Эндпоинты", show_header=True, header_style="bold")
    for col in ("имя", "HTTP", "ответ", "адрес"):
        t.add_column(col, overflow="fold")
    for name, info in rep.endpoints.items():
        t.add_row(name, str(info.get("status") or "—"),
                  str(info.get("kind", "")), str(info.get("url", "")))
    console.print(t)

    m = rep.measurements
    if m.get("baseline"):
        b = m["baseline"]
        kv_table("Базовый зонд", [
            ("Успех", b.get("ok")), ("HTTP", b.get("status")),
            ("Вход, токенов", b.get("prompt_tokens")),
            ("Выход, токенов", b.get("completion_tokens")),
            ("Символов ответа", b.get("content_chars")),
            ("Символов размышления", b.get("reasoning_chars")),
            ("Время, с", b.get("elapsed_s")), ("Ошибка", b.get("error", "")),
        ])
    if m.get("thinking"):
        t = Table(title="Размышление", show_header=True, header_style="bold")
        for col in ("режим", "HTTP", "ответ, симв.", "размышл., симв.",
                    "think блоков", "выход, ток.", "завершение"):
            t.add_column(col, overflow="fold")
        for label, r in m["thinking"].items():
            t.add_row(label, str(r.get("status") or "—"),
                      str(r.get("content_chars") or 0), str(r.get("reasoning_chars") or 0),
                      str(r.get("think_blocks") or 0), str(r.get("completion_tokens") or 0),
                      str(r.get("finish_reason") or "—"))
        console.print(t)
        for label, r in m["thinking"].items():
            if r.get("reasoning_tail"):
                console.print(f"[dim]Хвост размышления ({label}): {r['reasoning_tail']}[/dim]")
    if m.get("output_budget"):
        t = Table(title="Бюджет выхода", show_header=True, header_style="bold")
        for col in ("запрошено", "HTTP", "выдано токенов", "завершение", "ошибка"):
            t.add_column(col, overflow="fold")
        for r in m["output_budget"]:
            t.add_row(str(r["cap"]), str(r.get("status") or "—"),
                      str(r.get("completion_tokens") or 0),
                      str(r.get("finish_reason") or "—"), str(r.get("error") or "")[:80])
        console.print(t)
    if m.get("context"):
        t = Table(title="Предел входа", show_header=True, header_style="bold")
        for col in ("запрошено токенов", "HTTP", "принято токенов", "ошибка"):
            t.add_column(col, overflow="fold")
        for r in m["context"]:
            t.add_row(str(r["requested_tokens"]), str(r.get("status") or "—"),
                      str(r.get("prompt_tokens") or "—"), str(r.get("error") or "")[:100])
        console.print(t)
        if m.get("context_limit_measured"):
            console.print(f"[green]Измеренный предел входа: "
                          f"{m['context_limit_measured']} токенов[/green]")
    if rep.chat_template_head:
        console.print("\n[bold]Начало шаблона чата:[/bold]")
        console.print(rep.chat_template_head, markup=False)
    if rep.notes:
        console.print("\n[bold]Выводы:[/bold]")
        for n in rep.notes:
            console.print(f"  • {n}")
    if rep.errors:
        console.print("\n[bold]Проблемы опроса:[/bold]")
        for e in rep.errors:
            console.print(f"  • {e}", style="yellow")
    if rep.n_ctx:
        console.print(f"\n[bold]Для config.yaml:[/bold] llm.n_ctx: {rep.n_ctx}")


# ── главный сценарий ─────────────────────────────────────────

async def run(args: argparse.Namespace) -> ProbeReport:
    cfg: Dict[str, Any] = {}
    cfg_path = Path(args.config)
    if cfg_path.is_file():
        try:
            import yaml
            cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
        except Exception as e:
            console.print(f"[yellow]Конфиг не разобран: {e}[/yellow]")
    llm_cfg = cfg.get("llm", {}) or {}

    base_url = (args.url or llm_cfg.get("api_url") or "").rstrip("/")
    model = args.model or llm_cfg.get("model") or ""
    rep = ProbeReport(base_url=base_url, model_declared=model)
    if not base_url:
        rep.errors.append("Адрес не задан: укажите --url или llm.api_url")
        return rep

    origin = origin_of(base_url)
    headers: Dict[str, str] = {}
    token = args.token or llm_cfg.get("api_key") or ""
    if token and token not in ("sk-no-key", "none"):
        headers["Authorization"] = f"Bearer {token}"

    async with httpx.AsyncClient(headers=headers, follow_redirects=True,
                                 limits=httpx.Limits(max_connections=4)) as client:
        await collect_endpoints(rep, client, base_url, origin)
        rep.reachable = any(i.get("status") == 200 for i in rep.endpoints.values())
        extract_models(rep)
        detect_server(rep)
        extract_props(rep)
        extract_metrics(rep)
        extract_health(rep)

        if not rep.reachable:
            rep.errors.append("Ни один эндпоинт не ответил 200")
            return rep
        if rep.n_ctx is None:
            rep.notes.append("Контекст из настроек получить не удалось — "
                             "запустите с --measure для измерения.")

        if args.measure:
            served = model or (rep.model_served[0] if rep.model_served else "")
            if not served:
                rep.errors.append("Имя модели неизвестно — зонды пропущены")
                return rep
            url = f"{base_url}/chat/completions"
            await probe_baseline(rep, client, url, served, args.timeout)
            if rep.measurements.get("baseline", {}).get("ok"):
                await probe_thinking(rep, client, url, served, args.timeout)
                await probe_output_budget(rep, client, url, served, args.timeout,
                                          [512, 2048, 6144, 12000, 16384])
                cpt = await calibrate_filler(rep, client, url, served, args.timeout)
                sizes = [2000, 8000, 16000, 24000, 32000, 48000]
                if rep.n_ctx:
                    sizes = sorted({int(rep.n_ctx * f) for f in (0.1, 0.3, 0.6, 0.9)}
                                   | {2000})
                await probe_context(rep, client, url, served, args.timeout,
                                    sizes, args.deep, cpt)
    return rep


def main() -> int:
    p = argparse.ArgumentParser(description="Опрос сервера LLM: модель и настройки")
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--url", default=None)
    p.add_argument("--model", default=None)
    p.add_argument("--token", default=None)
    p.add_argument("--measure", action="store_true")
    p.add_argument("--deep", action="store_true")
    p.add_argument("--timeout", type=float, default=180.0)
    p.add_argument("--json", default=None, metavar="PATH")
    args = p.parse_args()

    rep = asyncio.run(run(args))
    if args.json:
        Path(args.json).write_text(json.dumps(rep.to_dict(), ensure_ascii=False, indent=2),
                                   encoding="utf-8")
        console.print(f"[green]Отчёт сохранён: {args.json}[/green]")
    render(rep)
    return 0 if rep.reachable else 1


if __name__ == "__main__":
    sys.exit(main())
