"""
llm_errors.py — разбор неуспешных вызовов LLM по журналу (этапы L0.1, правки 4–5, правка 3).

Запуск:
    python llm_errors.py .                        # последний прогон
    python llm_errors.py . --all                  # весь журнал
    python llm_errors.py . --run a1b2c3d4         # конкретный прогон
    python llm_errors.py . --tag baseline         # прогоны с меткой
    python llm_errors.py . --product review       # все прогоны продукта
    python llm_errors.py . --limit 30 --json

ПРАВКА 4: в таблицу добавлены профиль и режим размышления — отказ можно отнести
к конкретному профилю. Признак «профиль применён» отличает действующий профиль
от объявленного (--no-llm-profiles). Тело ответа сервера показывается раньше
обёртки httpx: сообщение HTTPStatusError со ссылкой на MDN съедало весь лимит,
и код ошибки службы обрезался ровно там, где начиналась содержательная часть.

ПРАВКА 5: фильтры прогонов переиспользуют group_runs/select_runs из llm_report.
Прекращённые попытки больше не смешиваются с успешными прогонами: без этого
три отказа 503 от незапущенной службы попадали в статистику успешного прогона.

ПРАВКА 3: дегенерация потока выделена в отдельный класс «дегенерация».
В направлениях проверки даётся рекомендация по ступени degen_retry и
проверке промпта при повторных случаях.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from rich.console import Console
from rich.table import Table

from llm_report import (group_runs, load_records, resolve_path, select_runs)

console = Console()

HTTPX_BOILERPLATE_RX = re.compile(
    r"\s*For more information check:.*$", re.DOTALL)
DETAIL_LIMIT = 260


# ── классификация ────────────────────────────────────────────

def classify(rec: Dict[str, Any]) -> str:
    if rec.get("connect_failed"):
        return "соединение"
    status = int(rec.get("http_status") or 0)
    if status == 429:
        return "перегрузка"
    if status >= 500:
        return "сервер"
    if 400 <= status < 500:
        return "запрос"
    if rec.get("error"):
        return "транспорт"
    if rec.get("http_ok_empty"):
        return "пустой ответ"
    if rec.get("empty_truncation"):
        return "обрезка"
    finish = str(rec.get("finish_reason") or "")
    error = str(rec.get("error") or "").lower()
    if finish == "degenerated" or "degenerated" in error:
        return "дегенерация"
    return ""


def collect(records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out = []
    for r in records:
        kind = classify(r)
        if kind:
            out.append({**r, "_class": kind})
    return out


# ── представление деталей ────────────────────────────────────

def clean_error(text: str) -> str:
    """Убирает хвост httpx со ссылкой на MDN — он не несёт сведений об отказе."""
    if not text:
        return ""
    return HTTPX_BOILERPLATE_RX.sub("", str(text)).strip()


def detail_text(rec: Dict[str, Any], limit: int = DETAIL_LIMIT) -> str:
    """
    Тело ответа сервера важнее обёртки httpx: именно в нём код ошибки службы.
    Порядок: сначала тело, затем очищенное сообщение исключения.
    """
    body = str(rec.get("error_body") or "").strip()
    err = clean_error(str(rec.get("error") or ""))
    parts: List[str] = []
    if body:
        parts.append(body)
    if err and err not in body:
        parts.append(err)
    text = " | ".join(parts)
    if not text:
        if rec.get("connect_failed"):
            text = "соединение не установлено"
        elif rec.get("http_ok_empty"):
            text = "HTTP 200 без содержимого и без размышления"
        elif rec.get("empty_truncation"):
            text = f"бюджет исчерпан, содержимого нет (finish={rec.get('finish_reason')})"
        elif classify(rec) == "дегенерация":
            text = f"повторяющийся хвост ({rec.get('detail', '')})"
    return text[:limit] or "—"


def thinking_label(rec: Dict[str, Any]) -> str:
    value = rec.get("thinking")
    if value is None:
        return "?"
    return "вкл" if value else "выкл"


def profile_label(rec: Dict[str, Any]) -> str:
    name = str(rec.get("profile") or "legacy")
    if name == "legacy":
        return name
    if rec.get("profile_active") is False:
        return f"{name}*"          # объявлен, но не применён
    if rec.get("profile_forced"):
        return f"{name}!"          # принудительный
    return name


# ── направления проверки ─────────────────────────────────────

def hints(failed: List[Dict[str, Any]]) -> List[str]:
    notes: List[str] = []
    classes: Dict[str, int] = {}
    for r in failed:
        classes[r["_class"]] = classes.get(r["_class"], 0) + 1

    prompts = [int(r.get("prompt_tokens") or 0) for r in failed]
    max_prompt = max(prompts) if prompts else 0

    if classes.get("запрос"):
        notes.append(
            f"Отказов по запросу (4xx): {classes['запрос']}. Наибольший вход среди "
            f"провалов — {max_prompt} токенов. Если это близко к n_ctx сервера, "
            f"причина — превышение контекста; сообщение службы в колонке «детали» "
            f"должно содержать его явное указание.")
    if classes.get("соединение") or classes.get("сервер"):
        n = classes.get("соединение", 0) + classes.get("сервер", 0)
        notes.append(
            f"Отказов соединения/сервера: {n}. Проверить доступность службы и "
            f"готовность модели: python llm_probe.py. Ответ 503 при поднятой "
            f"службе означает, что модель не загружена — список моделей при этом "
            f"отдаётся, а генерация недоступна.")
    if classes.get("перегрузка"):
        notes.append(f"Ответов 429 (перегрузка): {classes['перегрузка']}. "
                     f"Нужна задержка между вызовами, а не изменение бюджета.")
    if classes.get("пустой ответ"):
        notes.append(
            f"HTTP 200 без содержимого и без размышления: {classes['пустой ответ']}. "
            f"Причина на стороне разбора потока или шаблона, не бюджета.")
    if classes.get("обрезка"):
        n = classes["обрезка"]
        notes.append(f"Обрезок по бюджету: {n}. Смотреть использование бюджета: "
                     f"python llm_report.py . с тем же фильтром прогона.")
        thinking_on = sum(1 for r in failed
                          if r["_class"] == "обрезка" and r.get("thinking") is True)
        if thinking_on:
            notes.append(
                f"Из них {thinking_on} с включённым размышлением: размышление "
                f"расходует общий бюджет. Лестница повторов должна повторять "
                f"запрос с выключенным размышлением, а не требовать сокращения.")
        thinking_off = sum(1 for r in failed
                           if r["_class"] == "обрезка" and r.get("thinking") is False)
        if thinking_off:
            notes.append(
                f"Из них {thinking_off} с ВЫКЛЮЧЕННЫМ размышлением: причина не в "
                f"размышлении. Проверить размер бюджета профиля и объём запроса.")

    # Дегенерации (правка 3)
    if classes.get("дегенерация"):
        n = classes["дегенерация"]
        notes.append(f"Дегенераций потока: {n}. Ступень degen_retry поднимает "
                     f"температуру и repeat_penalty на один вызов. Если повторяется "
                     f"на одних и тех же секциях — проверить промпт и объём контекста.")

    # Атрибуция профилям (правка 4)
    by_profile: Dict[str, int] = {}
    for r in failed:
        by_profile[profile_label(r)] = by_profile.get(profile_label(r), 0) + 1
    if len(by_profile) > 1:
        parts = ", ".join(f"{k}: {v}" for k, v in sorted(by_profile.items()))
        notes.append(f"Распределение отказов по профилям — {parts}. "
                     f"Звёздочка (*) означает объявленный, но не применённый профиль, "
                     f"восклицание (!) — принудительный.")
    elif by_profile:
        name = next(iter(by_profile))
        notes.append(f"Все отказы относятся к профилю {name}.")

    inactive = sum(1 for r in failed if r.get("profile_active") is False)
    if inactive:
        notes.append(f"В {inactive} отказах профиль не применялся фактически "
                     f"(--no-llm-profiles либо обёртка не установлена) — параметры "
                     f"запроса были исходными.")

    if not notes:
        notes.append("Классифицированных причин нет — проверить журнал вручную.")
    return notes


# ── CLI ──────────────────────────────────────────────────────

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Разбор неуспешных вызовов LLM")
    parser.add_argument("path", help="Путь к llm_calls.jsonl или к репозиторию")
    parser.add_argument("--run", default=None, metavar="ID", help="Конкретный прогон")
    parser.add_argument("--last", action="store_true", help="Последний прогон (умолчание)")
    parser.add_argument("--all", action="store_true", help="Весь журнал")
    parser.add_argument("--product", default=None, metavar="KEY", help="Прогоны продукта")
    parser.add_argument("--tag", default=None, metavar="NAME", help="Прогоны с меткой")
    parser.add_argument("--list-runs", action="store_true",
                        help="Перечень прогонов с числом провалов и выход")
    parser.add_argument("--limit", type=int, default=20, metavar="N",
                        help="Сколько последних провалов показать (по умолчанию 20)")
    parser.add_argument("--full", action="store_true",
                        help="Не обрезать детали ошибки")
    parser.add_argument("--json", action="store_true")
    return parser


def render_runs(runs: List[Dict[str, Any]]) -> None:
    table = Table(title="Прогоны в журнале", show_header=True, header_style="bold")
    for col in ("прогон", "продукт", "метка", "начало", "вызовов", "провалов"):
        table.add_column(col, overflow="fold")
    for r in runs:
        label = r["run_id"] + (" (legacy)" if r.get("legacy") else "")
        table.add_row(label, ", ".join(r["products"]) or "—",
                      ", ".join(r["tags"]) or "—", r["started"],
                      str(r["calls"]), str(r["failures"]))
    console.print(table)
    console.print("[dim]Выбор: --run ID | --tag NAME | --product KEY | --all[/dim]")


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

    picked, selection = select_runs(runs, args)
    subset = [r for run in picked for r in run["records"]]
    failed = collect(subset)
    multi_run = len(picked) > 1
    limit = 10000 if args.full else DETAIL_LIMIT

    if args.json:
        payload = {
            "journal": str(path),
            "selection": selection,
            "runs": [{"run_id": r["run_id"], "calls": r["calls"],
                      "failures": r["failures"]} for r in picked],
            "total": len(subset),
            "failed": len(failed),
            "calls": [{k: v for k, v in r.items() if not k.startswith("_file")}
                      for r in failed[-args.limit:]],
            "hints": hints(failed) if failed else [],
        }
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0

    console.print(f"[bold]Журнал:[/bold] {path}")
    console.print(f"[bold]Выборка:[/bold] {selection} "
                  f"({len(subset)} из {len(records)} записей, "
                  f"прогонов {len(picked)} из {len(runs)})", markup=False)
    console.print(f"[bold]Провальных:[/bold] {len(failed)} из {len(subset)}")

    if not failed:
        console.print("[green]Провальных вызовов в выборке не зафиксировано.[/green]")
        if not args.all and len(runs) > 1:
            others = sum(r["failures"] for r in runs if r not in picked)
            if others:
                console.print(f"[dim]В других прогонах журнала провалов: {others}. "
                              f"Показать все: --all[/dim]")
        return 0

    table = Table(show_header=True, header_style="bold")
    columns = ["время"]
    if multi_run:
        columns.append("прогон")
    columns += ["kind", "профиль", "разм.", "класс", "HTTP",
                "вход, ток.", "ответ, симв.", "SSE", "детали"]
    for col in columns:
        table.add_column(col, overflow="fold")

    for r in failed[-args.limit:]:
        row = [str(r.get("ts") or "")]
        if multi_run:
            row.append(str(r.get("run_id") or "legacy"))
        row += [
            str(r.get("kind") or ""),
            profile_label(r),
            thinking_label(r),
            r["_class"],
            str(r.get("http_status") or "—"),
            str(r.get("prompt_tokens") or 0),
            str(r.get("content_chars") or 0),
            str(r.get("sse_lines") or 0),
            detail_text(r, limit),
        ]
        table.add_row(*row)
    console.print(table)

    if len(failed) > args.limit:
        console.print(f"[dim]Показаны последние {args.limit} из {len(failed)}. "
                      f"Все: --limit {len(failed)}[/dim]")

    console.print("\n[bold]Направления проверки:[/bold]")
    for note in hints(failed):
        console.print(f"  • {note}")

    if not args.all and len(runs) > 1:
        console.print(f"\n[dim]В журнале {len(runs)} прогонов. "
                      f"Перечень: --list-runs; весь журнал: --all[/dim]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
