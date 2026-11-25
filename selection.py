"""
selection.py — выбор режима работы (этап 8).

Перечень строится из профилей, поэтому расширяется автоматически.
Режим 'all' удалён: без --product выводится нумерованный перечень и ожидается
ввод оператора. В неинтерактивной среде без --product — понятная ошибка.
"""
from __future__ import annotations

from typing import Callable, Dict, List, Optional


class SelectionError(Exception):
    """Ошибка выбора режима (сообщение пригодно для показа оператору)."""


def format_menu(profiles: Dict[str, object]) -> str:
    keys = list(profiles)
    width = max((len(k) for k in keys), default=0)
    lines = ["Доступные режимы:"]
    for i, key in enumerate(keys, 1):
        title = getattr(profiles[key], "title", key)
        lines.append(f"  {i}. {key.ljust(width)}  — {title}")
    return "\n".join(lines)


def _parse_choice(raw: str, profiles: Dict[str, object]) -> List[str]:
    keys = list(profiles)
    tokens = [t for t in raw.replace(",", " ").split() if t]
    if not tokens:
        raise SelectionError("пустой ввод")
    chosen: List[str] = []
    for token in tokens:
        if token.isdigit():
            idx = int(token)
            if not 1 <= idx <= len(keys):
                raise SelectionError(f"номер {idx} вне диапазона 1..{len(keys)}")
            key = keys[idx - 1]
        else:
            match = next((k for k in keys if k.lower() == token.lower()), None)
            if match is None:
                raise SelectionError(f"неизвестный режим '{token}'")
            key = match
        if key not in chosen:
            chosen.append(key)
    return chosen


def resolve_products(profiles: Dict[str, object],
                     requested: Optional[List[str]] = None,
                     interactive: bool = False,
                     ask: Optional[Callable[[str], str]] = None,
                     max_attempts: int = 3) -> List[str]:
    """
    Определяет, какие продукты запускать.
    requested — значения --product; при их отсутствии нужен интерактивный ввод.
    ask — функция запроса строки (для тестов подменяется).
    """
    if not profiles:
        raise SelectionError("не определён ни один продукт в profiles.yaml")

    keys = list(profiles)

    if requested:
        if any(r.lower() == "all" for r in requested):
            raise SelectionError(
                "режим 'all' удалён. Укажите конкретные режимы через пробел "
                "или запустите без --product для интерактивного выбора.\n"
                + format_menu(profiles))
        chosen: List[str] = []
        for r in requested:
            match = next((k for k in keys if k.lower() == r.lower()), None)
            if match is None:
                raise SelectionError(f"неизвестный режим '{r}'.\n" + format_menu(profiles))
            if match not in chosen:
                chosen.append(match)
        return chosen

    if not interactive:
        raise SelectionError(
            "режим не задан, а ввод недоступен (неинтерактивная среда). "
            "Укажите --product.\n" + format_menu(profiles))

    prompt_fn = ask or input
    last = ""
    for _ in range(max_attempts):
        try:
            raw = prompt_fn("\nВведите номер режима (несколько — через запятую): ")
        except (EOFError, KeyboardInterrupt):
            raise SelectionError("выбор режима отменён")
        try:
            return _parse_choice(raw, profiles)
        except SelectionError as e:
            last = str(e)
            print(f"  ⚠ {last}")
    raise SelectionError(f"не удалось выбрать режим за {max_attempts} попыток: {last}")
