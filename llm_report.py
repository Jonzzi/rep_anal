"""
llm_report.py — сводка по журналу вызовов LLM (этапы L0–L1, правки 4–5, правка 3).

Запуск:
    python llm_report.py .                        # последний прогон
    python llm_report.py . --all                  # весь журнал (прежнее поведение)
    python llm_report.py . --list-runs            # перечень прогонов
    python llm_report.py . --run a1b2c3d4         # конкретный прогон
    python llm_report.py . --tag baseline         # прогоны с меткой
    python llm_report.py . --product review       # все прогоны продукта
    python llm_report.py . --compare A B          # два прогона рядом (для A/B)
    python llm_report.py . --by profile           # разбивка по профилям
    python llm_report.py . --by kind-profile      # вид × профиль
    python llm_report.py . --steps 5              # динамика контекста
    python llm_report.py . --csv report.csv --json

ПРАВКА 4: режим размышления выводится из ЖУРНАЛА (поле thinking каждой записи),
а не из config.yaml — глобальный флаг удалён на P2, его задаёт профиль в каждом
запросе. Различаются запрошенное размышление (thinking) и наблюдаемое
(reasoning_chars / think_chars); расхождение между ними — признак того, что
шаблон игнорирует флаг. Чтение конфигурации сохранено только как резерв для
старых журналов без поля thinking.

ПРАВКА 5: журнал накопительный, поэтому по умолчанию показывается ПОСЛЕДНИЙ
прогон, а не смесь всех. Прекращённые попытки и A/B-прогоны разделяются по
run_id. Порядок вызовов внутри прогона определяется полем seq, а не меткой
времени: точность времени — секунда, а вызовы инструмента занимают доли секунды.
Записи без run_id собираются в синтетический прогон 'legacy'.

ПРАВКА 3: диагностика дегенераций потока. В агрегации подсчитывается число
вызовов с finish_reason=degenerated; в диагнозе выводится отдельная строка
с рекомендацией проверить параметры сэмплирования и промпт.
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from rich.console import Console
from rich.table import Table

console = Console()

LEGACY_RUN_ID = "legacy"

METRIC_ROWS: List[Tuple[str, str]] = [
    ("calls", "Вызовов"),
    ("budget", "Бюджет max_tokens"),
    ("temperature_median", "Температура"),
    ("thinking_on_share", "Размышление запрошено"),
    ("profile_active_share", "Профиль применён"),
    ("prompt_median", "Prompt медиана"),
    ("prompt_p95", "Prompt p95"),
    ("prompt_sum", "Prompt всего"),
    ("prompt_share", "Доля общего входа"),
    ("completion_median", "Ответ медиана"),
    ("completion_p95", "Ответ p95"),
    ("completion_max", "Ответ максимум"),
    ("completion_sum", "Ответ всего"),
    ("budget_use_median", "Использование бюджета"),
    ("budget_use_max", "Использование макс."),
    ("reasoning_share", "Размышление наблюдалось"),
    ("think_share", "Размышление в тексте"),
    ("reasoning_tokens_sum", "Токенов размышления"),
    ("empty_truncation_share", "Пустые обрезки"),
    ("degeneration_count", "Дегенераций"),
    ("failures", "Провалов"),
    ("elapsed_median_s", "Время медиана, с"),
    ("elapsed_sum_s", "Время всего, с"),
    ("time_share", "Доля общего времени"),
]

PERCENT_KEYS = {"prompt_share", "budget_use_median", "budget_use_max",
                "reasoning_share", "think_share", "empty_truncation_share",
                "time_share", "thinking_on_share", "profile_active_share"}

INT_KEYS = {"calls", "budget", "prompt_sum", "completion_sum", "completion_max",
            "reasoning_tokens_sum", "failures", "degeneration_count"}


# ── загрузка и арифметика ────────────────────────────────────

def percentile(values: List[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    k = (len(s) - 1) * p / 100.0
    f = int(k)
    c = min(f + 1, len(s) - 1)
    return s[f] + (s[c] - s[f]) * (k - f)


def load_records(path: Path) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    if not Path(path).is_file():
        return records
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                data = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(data, dict):
                records.append(data)
    return records


def _num(rec: Dict[str, Any], key: str) -> float:
    try:
        return float(rec.get(key) or 0)
    except (TypeError, ValueError):
        return 0.0


def _thinking_of(rec: Dict[str, Any]) -> Optional[bool]:
    """None означает «сведений нет» (старая запись), а не «выключено»."""
    value = rec.get("thinking")
    if value is None:
        return None
    return bool(value)


def _is_degenerated(rec: Dict[str, Any]) -> bool:
    """Определяет дегенерацию по finish_reason или тексту ошибки."""
    finish = str(rec.get("finish_reason") or "")
    if finish == "degenerated":
        return True
    error = str(rec.get("error") or "").lower()
    return "degenerated" in error


# ── разделение прогонов (правка 5) ───────────────────────────

def group_runs(records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Прогоны в порядке появления в файле. Записи без run_id попадают в
    синтетический прогон 'legacy'. Порядок внутри прогона — по seq,
    при его отсутствии — по порядку в файле.
    """
    buckets: Dict[str, List[Dict[str, Any]]] = {}
    order: List[str] = []
    for idx, rec in enumerate(records):
        rid = str(rec.get("run_id") or LEGACY_RUN_ID)
        if rid not in buckets:
            buckets[rid] = []
            order.append(rid)
        buckets[rid].append({**rec, "_file_index": idx})

    runs: List[Dict[str, Any]] = []
    for rid in order:
        items = buckets[rid]
        has_seq = any(r.get("seq") for r in items)
        if has_seq:
            items = sorted(items, key=lambda r: (_num(r, "seq"), r["_file_index"]))
        products = sorted({str(r.get("product") or "") for r in items} - {""})
        tags = sorted({str(r.get("run_tag") or "") for r in items} - {""})
        profiles = sorted({str(r.get("profile") or "") for r in items} - {"", "legacy"})
        think = thinking_summary(items)
        runs.append({
            "run_id": rid,
            "legacy": rid == LEGACY_RUN_ID and not any(r.get("run_id") for r in items),
            "products": products,
            "tags": tags,
            "profiles": profiles,
            "started": str(items[0].get("ts") or ""),
            "finished": str(items[-1].get("ts") or ""),
            "calls": len(items),
            "failures": sum(1 for r in items if _is_failure(r)),
            "degenerations": sum(1 for r in items if _is_degenerated(r)),
            "prompt_tokens": int(sum(_num(r, "prompt_tokens") for r in items)),
            "completion_tokens": int(sum(_num(r, "completion_tokens") for r in items)),
            "elapsed_s": round(sum(_num(r, "elapsed_s") for r in items), 1),
            "thinking": think,
            "records": items,
        })
    return runs


def _is_failure(rec: Dict[str, Any]) -> bool:
    return bool(rec.get("error")) or _num(rec, "http_status") >= 400 \
        or bool(rec.get("http_ok_empty"))


def select_runs(runs: List[Dict[str, Any]], args: argparse.Namespace
                ) -> Tuple[List[Dict[str, Any]], str]:
    """Возвращает выбранные прогоны и пояснение к выбору."""
    if args.all:
        return runs, "весь журнал"
    if args.run:
        picked = [r for r in runs if r["run_id"] == args.run]
        if not picked:
            known = ", ".join(r["run_id"] for r in runs)
            raise SystemExit(f"Прогон '{args.run}' не найден. Доступны: {known}")
        return picked, f"прогон {args.run}"
    if args.tag:
        picked = [r for r in runs if args.tag in r["tags"]]
        if not picked:
            raise SystemExit(f"Прогонов с меткой '{args.tag}' нет")
        return picked, f"метка «{args.tag}»"
    if args.product:
        picked = [r for r in runs if args.product in r["products"]]
        if not picked:
            raise SystemExit(f"Прогонов продукта '{args.product}' нет")
        return picked, f"продукт {args.product}"
    if not runs:
        return [], "нет данных"
    last = runs[-1]
    return [last], f"последний прогон {last['run_id']}"


# ── режим размышления из журнала (правка 4) ──────────────────

def thinking_summary(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    on = off = unknown = 0
    observed = 0
    for r in records:
        flag = _thinking_of(r)
        if flag is None:
            unknown += 1
        elif flag:
            on += 1
        else:
            off += 1
        if _num(r, "reasoning_chars") > 0 or _num(r, "think_chars") > 0:
            observed += 1
    total = len(records)
    if total == 0:
        state = "unknown"
    elif unknown == total:
        state = "unknown"
    elif on == total:
        state = "on"
    elif off == total:
        state = "off"
    elif on and off:
        state = "mixed"
    else:
        state = "partial"
    return {"state": state, "on": on, "off": off, "unknown": unknown,
            "observed": observed, "total": total, "source": "journal"}


def read_thinking_state(config_path: Optional[Path]) -> Tuple[str, str]:
    """
    Резерв для старых журналов: читает глобальный флаг из конфигурации.
    На P2 этот ключ удалён — источник истины теперь журнал.
    """
    if config_path is None or not config_path.is_file():
        return "unknown", "конфигурация не прочитана"
    try:
        import yaml
        cfg = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    except Exception as e:
        return "unknown", f"не удалось разобрать {config_path.name}: {e}"
    llm = cfg.get("llm", {}) or {}
    kwargs = llm.get("chat_template_kwargs") or {}
    if isinstance(kwargs, dict) and "enable_thinking" in kwargs:
        flag = bool(kwargs["enable_thinking"])
        return ("on" if flag else "off"), f"chat_template_kwargs.enable_thinking={flag}"
    if "reasoning" in llm:
        flag = bool(llm["reasoning"])
        return ("on" if flag else "off"), f"llm.reasoning={flag}"
    return "unknown", "флаг в конфигурации не задан (профили задают его в каждом запросе)"


def describe_thinking(summary: Dict[str, Any],
                      fallback: Optional[Tuple[str, str]] = None) -> str:
    total = summary["total"] or 1
    parts = [f"включено {summary['on']}", f"выключено {summary['off']}"]
    if summary["unknown"]:
        parts.append(f"неизвестно {summary['unknown']}")
    dist = ", ".join(parts) + f" из {summary['total']}"
    label = {"off": "выключено во всех вызовах",
             "on": "включено во всех вызовах",
             "mixed": "СМЕШАНО — сравнение загрязнено",
             "partial": "частично известно",
             "unknown": "сведений нет"}[summary["state"]]
    text = f"{label} ({dist}); наблюдалось в {summary['observed']} вызовах"
    if summary["state"] == "unknown" and fallback:
        text += f" | резерв из конфигурации: {fallback[0]} ({fallback[1]})"
    return text


# ── агрегация ────────────────────────────────────────────────

def _group_key(rec: Dict[str, Any], by: str) -> str:
    kind = str(rec.get("kind") or "unknown")
    profile = str(rec.get("profile") or "legacy")
    if by == "profile":
        return profile
    if by == "kind-profile":
        return f"{kind}/{profile}"
    return kind


def aggregate(records: List[Dict[str, Any]], by: str = "kind") -> Dict[str, Any]:
    groups: Dict[str, List[Dict[str, Any]]] = {}
    for r in records:
        groups.setdefault(_group_key(r, by), []).append(r)

    total_prompt = sum(_num(r, "prompt_tokens") for r in records)
    total_completion = sum(_num(r, "completion_tokens") for r in records)
    total_time = sum(_num(r, "elapsed_s") for r in records)
    total_degenerations = sum(1 for r in records if _is_degenerated(r))

    out: Dict[str, Any] = {
        "total_calls": len(records),
        "by": by,
        "thinking": thinking_summary(records),
        "total_degenerations": total_degenerations,
        "totals": {
            "prompt_tokens": int(total_prompt),
            "completion_tokens": int(total_completion),
            "elapsed_s": round(total_time, 1),
            "prompt_to_completion": (round(total_prompt / total_completion, 1)
                                     if total_completion else 0.0),
            "failures": sum(1 for r in records if _is_failure(r)),
            "degenerations": total_degenerations,
        },
        "kinds": {},
        "context_dynamics": {},
    }

    for name, items in sorted(groups.items()):
        n = len(items)
        prompt = [_num(i, "prompt_tokens") for i in items]
        compl = [_num(i, "completion_tokens") for i in items]
        budgets = [_num(i, "max_tokens") for i in items]
        temps = [_num(i, "temperature") for i in items if i.get("temperature") is not None]
        elapsed = [_num(i, "elapsed_s") for i in items]
        budget = statistics.median(budgets) if budgets else 0
        p_sum, c_sum, t_sum = sum(prompt), sum(compl), sum(elapsed)
        uses = [(c / b) for c, b in zip(compl, budgets) if b > 0]

        sources: Dict[str, int] = {}
        for i in items:
            key = str(i.get("tokens_source") or "none")
            sources[key] = sources.get(key, 0) + 1

        think_flags = [_thinking_of(i) for i in items]
        think_known = [f for f in think_flags if f is not None]
        degen_count = sum(1 for i in items if _is_degenerated(i))

        out["kinds"][name] = {
            "calls": n,
            "budget": int(budget),
            "temperature_median": (round(statistics.median(temps), 3) if temps else 0),
            "thinking_on_share": (round(sum(1 for f in think_known if f) / len(think_known), 4)
                                  if think_known else 0),
            "thinking_unknown": sum(1 for f in think_flags if f is None),
            "profile_active_share": round(
                sum(1 for i in items if i.get("profile_active")) / n, 4),
            "prompt_median": round(statistics.median(prompt), 1) if prompt else 0,
            "prompt_p95": round(percentile(prompt, 95), 1),
            "prompt_sum": int(p_sum),
            "prompt_share": round(p_sum / total_prompt, 4) if total_prompt else 0,
            "completion_median": round(statistics.median(compl), 1) if compl else 0,
            "completion_p95": round(percentile(compl, 95), 1),
            "completion_max": int(max(compl)) if compl else 0,
            "completion_sum": int(c_sum),
            "budget_use_median": round(statistics.median(uses), 4) if uses else 0,
            "budget_use_max": round(max(uses), 4) if uses else 0,
            "reasoning_share": round(
                sum(1 for i in items if _num(i, "reasoning_chars") > 0) / n, 4),
            "think_share": round(
                sum(1 for i in items if _num(i, "think_chars") > 0) / n, 4),
            "reasoning_tokens_sum": int(sum(_num(i, "reasoning_tokens") for i in items)),
            "empty_truncation_share": round(
                sum(1 for i in items if i.get("empty_truncation")) / n, 4),
            "degeneration_count": degen_count,
            "failures": sum(1 for i in items if _is_failure(i)),
            "elapsed_median_s": round(statistics.median(elapsed), 2) if elapsed else 0,
            "elapsed_sum_s": round(t_sum, 1),
            "time_share": round(t_sum / total_time, 4) if total_time else 0,
            "tokens_source": sources,
        }

        if n >= 2:
            out["context_dynamics"][name] = {
                "first_prompt": int(prompt[0]),
                "last_prompt": int(prompt[-1]),
                "max_prompt": int(max(prompt)),
                "growth": round(prompt[-1] / prompt[0], 2) if prompt[0] else 0,
                "steps": [{"n": int(_num(r, "seq")) or (i + 1),
                           "prompt": int(_num(r, "prompt_tokens")),
                           "completion": int(_num(r, "completion_tokens")),
                           "elapsed_s": round(_num(r, "elapsed_s"), 1)}
                          for i, r in enumerate(items)],
            }
    return out


# ── диагноз ──────────────────────────────────────────────────

def diagnose(agg: Dict[str, Any], thinking: Any = "unknown") -> List[str]:
    """
    Принимает либо строку состояния (совместимость с прежними тестами),
    либо словарь из thinking_summary().
    """
    notes: List[str] = []
    kinds = agg.get("kinds", {})
    if not kinds:
        return ["Нет данных для анализа."]

    if isinstance(thinking, dict):
        state = thinking.get("state", "unknown")
        summary = thinking
    else:
        state = str(thinking)
        summary = agg.get("thinking") or thinking_summary([])

    any_reasoning = any(k["reasoning_share"] > 0 or k["think_share"] > 0
                        for k in kinds.values())
    any_empty = any(k["empty_truncation_share"] > 0 for k in kinds.values())
    estimated = sum(k["tokens_source"].get("estimate", 0) for k in kinds.values())
    real = sum(k["tokens_source"].get("usage", 0) + k["tokens_source"].get("timings", 0)
               for k in kinds.values())

    # Счётчики
    if real == 0 and estimated:
        notes.append("Сервер не отдаёт счётчики токенов — все значения оценочные. "
                     "Настройка профилей по таким данным приблизительна.")
    elif estimated:
        notes.append(f"Без счётчиков {estimated} из {real + estimated} вызовов — "
                     f"эта часть оценочная. Прерванные и ошибочные вызовы "
                     f"не доходят до финального чанка со статистикой.")

    # Размышление: запрошенное против наблюдаемого
    if state == "off":
        notes.append("Размышление выключено во всех вызовах (по журналу). Нулевые "
                     "показатели размышления ожидаемы и НЕ проверяют гипотезу о "
                     "причине пустых обрезок. Для проверки нужен прогон с "
                     "включённым размышлением на тех же разделах.")
        if any_reasoning:
            notes.append("ПРОТИВОРЕЧИЕ: размышление запрошено выключенным, но "
                         "наблюдается в ответах. Шаблон игнорирует флаг "
                         "enable_thinking либо сервер включает его по умолчанию.")
    elif state == "on":
        if not any_reasoning:
            notes.append("ПРОТИВОРЕЧИЕ: размышление запрошено включённым, но в "
                         "ответах не наблюдается. Шаблон не поддерживает режим "
                         "либо флаг не доходит до модели.")
        elif any_empty:
            notes.append("Пустые обрезки при наличии размышления. Гипотеза "
                         "подтверждается: размышление расходует общий бюджет.")
        else:
            notes.append("Размышление включено и наблюдается, пустых обрезок нет — "
                         "бюджета хватает на размышление и ответ.")
    elif state == "mixed":
        notes.append("Смешанный режим размышления в одном наборе: часть вызовов с "
                     "включённым, часть с выключенным. Сравнение загрязнено — "
                     "используйте --by profile или разделите прогоны через --run.")
    else:
        notes.append("Режим размышления по журналу не определён (старые записи без "
                     "поля thinking). Вывод о размышлении делать нельзя.")
        if any_empty and any_reasoning:
            notes.append("Пустые обрезки при наличии размышления. Гипотеза "
                         "подтверждается: размышление расходует общий бюджет.")
        elif any_empty:
            notes.append("Пустые обрезки есть, размышление не наблюдается. Причина "
                         "иная — разбирать поток SSE или шаблон.")

    if not any_empty and state != "on":
        notes.append("Пустых обрезок на этом наборе вызовов нет.")

    if any(k["think_share"] > 0 for k in kinds.values()):
        notes.append("Размышление приходит ВНУТРИ содержимого блоками <think>: "
                     "попадает и в текст документа, и в детектор деградации.")

    # Дегенерации (правка 3)
    total_degen = agg.get("total_degenerations", 0)
    if total_degen:
        by_kind = {name: k["degeneration_count"] for name, k in kinds.items()
                   if k["degeneration_count"] > 0}
        detail = ", ".join(f"{name}: {n}" for name, n in sorted(by_kind.items()))
        notes.append(f"Дегенераций потока: {total_degen} ({detail}). Ступень "
                     f"degen_retry поднимает температуру и repeat_penalty на один "
                     f"вызов. Если повторяется — проверить промпт и объём контекста.")

    # Действенность профилей
    inactive = [(name, k) for name, k in kinds.items()
                if k["profile_active_share"] == 0 and k["calls"] > 0]
    if inactive and agg.get("by") != "kind":
        notes.append("Есть группы, где профиль не применялся фактически "
                     "(--no-llm-profiles либо обёртка не установлена): "
                     + ", ".join(name for name, _ in inactive)
                     + ". Имена профилей в этих записях — объявленные, не действующие.")

    # Бюджеты
    wasteful = [(name, k) for name, k in kinds.items()
                if k["budget"] > 0 and k["budget_use_max"] < 0.25]
    if wasteful:
        parts = ", ".join(f"{name} ({k['budget_use_max']:.0%} макс.)"
                          for name, k in wasteful)
        notes.append(f"Потолок бюджета используется менее чем на четверть: {parts}. "
                     f"Снижение max_tokens не сэкономит токены — модель "
                     f"останавливается раньше. Рычаг экономии другой.")

    tight = [(name, k) for name, k in kinds.items()
             if k["budget"] > 0 and k["budget_use_max"] > 0.9]
    if tight:
        parts = ", ".join(f"{name} ({k['budget_use_max']:.0%})" for name, k in tight)
        notes.append(f"Бюджет почти исчерпан: {parts}. Есть риск обрезки — "
                     f"проверить с учётом свободного контекста.")

    # Вход против выхода
    ratio = agg.get("totals", {}).get("prompt_to_completion", 0)
    if ratio >= 10:
        top = max(kinds.items(), key=lambda kv: kv[1]["prompt_sum"])
        notes.append(f"Вход превышает выход в {ratio:.0f} раз. Конвейер ограничен "
                     f"обработкой входа; наибольший вклад — {top[0]} "
                     f"({top[1]['prompt_share']:.0%} всего входа). Рычаг — размер "
                     f"контекста, а не бюджеты ответа.")

    if agg.get("totals", {}).get("elapsed_s"):
        top_t = max(kinds.items(), key=lambda kv: kv[1]["elapsed_sum_s"])
        if top_t[1]["time_share"] > 0.5:
            notes.append(f"Основное время — {top_t[0]} ({top_t[1]['time_share']:.0%}). "
                         f"Определяется скоростью генерации, а не размером бюджета.")

    failures = agg.get("totals", {}).get("failures", 0)
    if failures:
        notes.append(f"Провальных вызовов: {failures}. Разбор: python llm_errors.py . "
                     f"с тем же фильтром прогона.")

    if agg.get("by") == "kind":
        plan = kinds.get("plan")
        subsystems = kinds.get("subsystems")
        if plan and not subsystems and plan["calls"] >= 2:
            notes.append("Вид 'plan' может объединять планировщик и карту подсистем "
                         "(старые записи без явного вида). В новых прогонах они "
                         "разделяются: kind='subsystems'.")
    if "unknown" in kinds:
        notes.append(f"Есть вызовы с неопознанным видом ({kinds['unknown']['calls']}): "
                     f"вид не передан явно и бюджет не совпал с llm.budgets.")
    return notes


# ── отображение ──────────────────────────────────────────────

def _fmt(key: str, value: Any) -> str:
    if key in PERCENT_KEYS:
        return f"{float(value):.1%}"
    if key in INT_KEYS:
        return f"{int(value):,}".replace(",", " ")
    if isinstance(value, float):
        return f"{value:,.1f}".replace(",", " ")
    if isinstance(value, int):
        return f"{value:,}".replace(",", " ")
    return str(value)


def render_vertical(agg: Dict[str, Any]) -> None:
    names = list(agg["kinds"])
    table = Table(show_header=True, header_style="bold", pad_edge=False)
    table.add_column("Метрика", overflow="fold")
    for name in names:
        table.add_column(name, justify="right", overflow="fold")
    for key, label in METRIC_ROWS:
        table.add_row(label, *[_fmt(key, agg["kinds"][n].get(key, 0)) for n in names])
    console.print(table)


def render_wide(agg: Dict[str, Any]) -> None:
    table = Table(show_header=True, header_style="bold")
    columns = [("name", "группа"), ("calls", "вызовов"), ("budget", "бюджет"),
               ("temperature_median", "t°"),
               ("thinking_on_share", "разм. запр."),
               ("prompt_median", "prompt мед."), ("prompt_p95", "prompt p95"),
               ("completion_median", "ответ мед."), ("completion_max", "ответ макс."),
               ("budget_use_median", "исп. бюджета"),
               ("reasoning_share", "разм. набл."),
               ("empty_truncation_share", "пустые обрезки"),
               ("degeneration_count", "дегенераций"),
               ("failures", "провалов"),
               ("elapsed_median_s", "время мед., с")]
    for _, title in columns:
        table.add_column(title, overflow="fold")
    for name, k in agg["kinds"].items():
        table.add_row(*[name if key == "name" else _fmt(key, k.get(key, 0))
                        for key, _ in columns])
    console.print(table)


def render_totals(agg: Dict[str, Any]) -> None:
    t = agg["totals"]
    console.print(f"\n[bold]Вызовов в выборке:[/bold] {agg['total_calls']}   "
                  f"[bold]провалов:[/bold] {t['failures']}")
    degen = t.get("degenerations", 0)
    if degen:
        console.print(f"[bold]Дегенераций:[/bold] {degen}")
    console.print(f"[bold]Токенов входа:[/bold] {_fmt('prompt_sum', t['prompt_tokens'])}   "
                  f"[bold]выхода:[/bold] {_fmt('completion_sum', t['completion_tokens'])}   "
                  f"[bold]отношение:[/bold] {t['prompt_to_completion']:.0f} : 1")
    console.print(f"[bold]Суммарное время:[/bold] {t['elapsed_s']:.0f} с "
                  f"({t['elapsed_s'] / 60:.1f} мин)")


def render_dynamics(agg: Dict[str, Any], steps: int) -> None:
    dyn = agg.get("context_dynamics", {})
    if not dyn:
        return
    console.print("\n[bold]Динамика контекста (по порядку вызовов, не по времени):[/bold]")
    for name, d in dyn.items():
        growth = f"×{d['growth']:.1f}" if d["growth"] else "—"
        console.print(f"  {name}: {_fmt('prompt_sum', d['first_prompt'])} → "
                      f"{_fmt('prompt_sum', d['last_prompt'])} ({growth}), "
                      f"максимум {_fmt('prompt_sum', d['max_prompt'])}")
    if steps <= 0:
        return
    for name, d in dyn.items():
        rows = d["steps"]
        selected = rows if len(rows) <= steps * 2 else rows[:steps] + rows[-steps:]
        table = Table(show_header=True, header_style="bold",
                      title=f"{name}: первые и последние {steps}")
        for col in ("№", "prompt", "ответ", "время, с"):
            table.add_column(col, justify="right")
        prev = 0
        for r in selected:
            if prev and r["n"] > prev + 1:
                table.add_row("…", "…", "…", "…")
            table.add_row(str(r["n"]), _fmt("prompt_sum", r["prompt"]),
                          _fmt("completion_sum", r["completion"]),
                          f"{r['elapsed_s']:.1f}")
            prev = r["n"]
        console.print(table)


def render_sources(agg: Dict[str, Any]) -> None:
    console.print("\n[bold]Источник счётчиков:[/bold]")
    for name, k in agg["kinds"].items():
        parts = ", ".join(f"{s}: {n}" for s, n in sorted(k["tokens_source"].items()))
        console.print(f"  {name}: {parts}")


def render_runs(runs: List[Dict[str, Any]]) -> None:
    table = Table(title="Прогоны в журнале", show_header=True, header_style="bold")
    for col in ("прогон", "продукт", "метка", "начало", "вызовов", "провалов",
                "дегенераций", "профили", "размышление", "вход, ток.", "выход, ток.",
                "время, с"):
        table.add_column(col, overflow="fold")
    for r in runs:
        label = r["run_id"] + (" (legacy)" if r["legacy"] else "")
        table.add_row(
            label, ", ".join(r["products"]) or "—", ", ".join(r["tags"]) or "—",
            r["started"], str(r["calls"]), str(r["failures"]),
            str(r.get("degenerations", 0)),
            ", ".join(r["profiles"]) or "—", r["thinking"]["state"],
            _fmt("prompt_sum", r["prompt_tokens"]),
            _fmt("completion_sum", r["completion_tokens"]),
            f"{r['elapsed_s']:.0f}")
    console.print(table)
    console.print("[dim]Выбор: --run ID | --tag NAME | --product KEY | --all[/dim]")


def render_compare(a: Dict[str, Any], b: Dict[str, Any],
                   id_a: str, id_b: str) -> None:
    console.print(f"\n[bold]Сравнение прогонов:[/bold] A={id_a}  B={id_b}")
    ta, tb = a["totals"], b["totals"]
    head = Table(show_header=True, header_style="bold")
    for col in ("Показатель", f"A ({id_a})", f"B ({id_b})", "Δ B−A"):
        head.add_column(col, justify="right", overflow="fold")

    def row(label: str, va: float, vb: float, pct: bool = False) -> None:
        delta = vb - va
        fmt = (lambda x: f"{x:.1%}") if pct else (lambda x: f"{x:,.1f}".replace(",", " "))
        head.add_row(label, fmt(va), fmt(vb), ("+" if delta >= 0 else "") + fmt(delta))

    row("Вызовов", a["total_calls"], b["total_calls"])
    row("Провалов", ta["failures"], tb["failures"])
    row("Дегенераций", ta.get("degenerations", 0), tb.get("degenerations", 0))
    row("Токенов входа", ta["prompt_tokens"], tb["prompt_tokens"])
    row("Токенов выхода", ta["completion_tokens"], tb["completion_tokens"])
    row("Время, с", ta["elapsed_s"], tb["elapsed_s"])
    row("Размышление запрошено", a["thinking"]["on"] / max(1, a["thinking"]["total"]),
        b["thinking"]["on"] / max(1, b["thinking"]["total"]), pct=True)
    row("Размышление наблюдалось",
        a["thinking"]["observed"] / max(1, a["thinking"]["total"]),
        b["thinking"]["observed"] / max(1, b["thinking"]["total"]), pct=True)
    console.print(head)

    names = sorted(set(a["kinds"]) | set(b["kinds"]))
    detail = Table(title="По группам", show_header=True, header_style="bold")
    for col in ("группа", "вызовов A/B", "ответ мед. A/B", "симв. размышл. A/B",
                "дегенераций A/B", "пустые обрезки A/B", "время, с A/B"):
        detail.add_column(col, overflow="fold")
    for name in names:
        ka = a["kinds"].get(name, {})
        kb = b["kinds"].get(name, {})
        detail.add_row(
            name,
            f"{ka.get('calls', 0)} / {kb.get('calls', 0)}",
            f"{ka.get('completion_median', 0)} / {kb.get('completion_median', 0)}",
            f"{ka.get('reasoning_tokens_sum', 0)} / {kb.get('reasoning_tokens_sum', 0)}",
            f"{ka.get('degeneration_count', 0)} / {kb.get('degeneration_count', 0)}",
            f"{ka.get('empty_truncation_share', 0):.0%} / "
            f"{kb.get('empty_truncation_share', 0):.0%}",
            f"{ka.get('elapsed_sum_s', 0):.0f} / {kb.get('elapsed_sum_s', 0):.0f}")
    console.print(detail)
    console.print("[dim]Число подтверждённых и ложных утверждений требует ручного "
                  "аудита — автоматически не измеряется.[/dim]")


# ── выгрузка ─────────────────────────────────────────────────

def write_csv(path: Path, agg: Dict[str, Any], selection: str) -> None:
    fields = [key for key, _ in METRIC_ROWS]
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["selection", selection, "by", agg.get("by", "kind")])
        writer.writerow(["group"] + fields)
        for name, k in agg["kinds"].items():
            writer.writerow([name] + [k.get(key, 0) for key in fields])
        t = agg["totals"]
        writer.writerow([])
        writer.writerow(["total_calls", agg["total_calls"]])
        writer.writerow(["failures", t["failures"]])
        writer.writerow(["degenerations", t.get("degenerations", 0)])
        writer.writerow(["prompt_tokens", t["prompt_tokens"]])
        writer.writerow(["completion_tokens", t["completion_tokens"]])
        writer.writerow(["prompt_to_completion", t["prompt_to_completion"]])
        writer.writerow(["elapsed_s", t["elapsed_s"]])
        th = agg["thinking"]
        writer.writerow(["thinking_state", th["state"]])
        writer.writerow(["thinking_on", th["on"]])
        writer.writerow(["thinking_off", th["off"]])
        writer.writerow(["thinking_unknown", th["unknown"]])
        writer.writerow(["reasoning_observed", th["observed"]])


# ── CLI ──────────────────────────────────────────────────────

def resolve_path(arg: str) -> Path:
    p = Path(arg)
    if p.is_file():
        return p
    if p.is_dir():
        try:
            from workspace import DEFAULT_VAR_DIR, repo_slug
            candidate = Path(DEFAULT_VAR_DIR) / repo_slug(p) / "llm_calls.jsonl"
            if candidate.is_file():
                return candidate
        except ImportError:
            pass
    raise SystemExit(f"Журнал не найден: {arg}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Сводка по журналу вызовов LLM")
    parser.add_argument("path", help="Путь к llm_calls.jsonl или к репозиторию")
    parser.add_argument("--run", default=None, metavar="ID", help="Конкретный прогон")
    parser.add_argument("--last", action="store_true", help="Последний прогон (умолчание)")
    parser.add_argument("--all", action="store_true", help="Весь журнал")
    parser.add_argument("--product", default=None, metavar="KEY", help="Прогоны продукта")
    parser.add_argument("--tag", default=None, metavar="NAME", help="Прогоны с меткой")
    parser.add_argument("--list-runs", action="store_true", help="Перечень прогонов и выход")
    parser.add_argument("--compare", nargs=2, metavar=("A", "B"),
                        help="Сравнить два прогона по идентификаторам")
    parser.add_argument("--by", choices=("kind", "profile", "kind-profile"),
                        default="kind", help="Разбивка групп (умолчание: kind)")
    parser.add_argument("--wide", action="store_true", help="Горизонтальная таблица")
    parser.add_argument("--steps", type=int, default=0, metavar="N",
                        help="Показать N первых и N последних вызовов группы")
    parser.add_argument("--config", default="config.yaml",
                        help="Резерв для старых журналов без поля thinking")
    parser.add_argument("--csv", default=None, metavar="PATH")
    parser.add_argument("--json", action="store_true")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    path = resolve_path(args.path)
    records = load_records(path)
    if not records:
        console.print(f"[yellow]Журнал пуст: {path}[/yellow]")
        return 1

    runs = group_runs(records)

    if args.list_runs:
        console.print(f"[bold]Журнал:[/bold] {path}")
        render_runs(runs)
        return 0

    if args.compare:
        by_id = {r["run_id"]: r for r in runs}
        for rid in args.compare:
            if rid not in by_id:
                raise SystemExit(f"Прогон '{rid}' не найден. "
                                 f"Доступны: {', '.join(by_id)}")
        ra, rb = by_id[args.compare[0]], by_id[args.compare[1]]
        aa = aggregate(ra["records"], args.by)
        ab = aggregate(rb["records"], args.by)
        if args.json:
            print(json.dumps({"a": {"run_id": ra["run_id"], **aa},
                              "b": {"run_id": rb["run_id"], **ab}},
                             ensure_ascii=False, indent=2))
            return 0
        console.print(f"[bold]Журнал:[/bold] {path}")
        render_compare(aa, ab, ra["run_id"], rb["run_id"])
        return 0

    picked, selection = select_runs(runs, args)
    subset = [r for run in picked for r in run["records"]]
    agg = aggregate(subset, args.by)
    agg["selection"] = selection
    agg["runs"] = [{"run_id": r["run_id"], "products": r["products"],
                    "tags": r["tags"], "calls": r["calls"],
                    "failures": r["failures"]} for r in picked]

    fallback = None
    if agg["thinking"]["state"] == "unknown":
        fallback = read_thinking_state(Path(args.config))

    if args.csv:
        write_csv(Path(args.csv), agg, selection)
        console.print(f"[green]CSV сохранён: {args.csv}[/green]")

    if args.json:
        payload = {k: v for k, v in agg.items() if k != "context_dynamics"}
        payload["context_dynamics"] = {
            name: {k: v for k, v in d.items() if k != "steps"}
            for name, d in agg["context_dynamics"].items()}
        if fallback:
            payload["thinking_fallback"] = {"state": fallback[0], "detail": fallback[1]}
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0

    console.print(f"[bold]Журнал:[/bold] {path}")
    console.print(f"[bold]Выборка:[/bold] {selection} "
                  f"({len(subset)} из {len(records)} записей, "
                  f"прогонов {len(picked)} из {len(runs)})", markup=False)
    if len(picked) == 1:
        r = picked[0]
        meta = []
        if r["products"]:
            meta.append("продукт " + ", ".join(r["products"]))
        if r["tags"]:
            meta.append("метка «" + ", ".join(r["tags"]) + "»")
        if r["profiles"]:
            meta.append("профили " + ", ".join(r["profiles"]))
        if meta:
            console.print(f"[dim]{' | '.join(meta)}[/dim]")
        if r["legacy"]:
            console.print("[yellow]Старые записи без идентичности прогона — "
                          "разделение недоступно[/yellow]")
    console.print(f"[bold]Размышление:[/bold] "
                  f"{describe_thinking(agg['thinking'], fallback)}", markup=False)
    console.print(f"[bold]Разбивка:[/bold] {args.by}")

    render_totals(agg)
    console.print()
    if args.wide or args.by == "kind-profile":
        render_wide(agg)
    else:
        render_vertical(agg)
    render_sources(agg)
    render_dynamics(agg, args.steps)

    console.print("\n[bold]Диагноз:[/bold]")
    for note in diagnose(agg, agg["thinking"]):
        console.print(f"  • {note}")

    if not args.all and len(runs) > 1:
        console.print(f"\n[dim]В журнале {len(runs)} прогонов. "
                      f"Перечень: --list-runs; весь журнал: --all[/dim]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
    