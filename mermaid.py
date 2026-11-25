"""
mermaid.py — детерминированная генерация classDiagram из AST-фактов (этап 5 + уровень 1).

Никакой магии: диаграмма строится исключительно из dossier.all_classes().
Модель не пишет mermaid; сборщик вставляет блок в нужную секцию.

ПРАВКИ УРОВНЯ 1 — качество свидетельств:
  1.1 Методы классов берутся из ClassFact.methods и показываются в теле узла.
      Классы dataclass/enum помечаются стереотипом: отсутствие методов у них —
      назначение, а не дефект. Для структур данных вместо методов выводятся поля.
      Приоритет узлов учитывает ЧИСЛО МЕТОДОВ, а не число функций модуля:
      прежняя сортировка по len(methods) при пустом списке методов выталкивала
      наверх именно dataclass-ы и оставляла рабочие классы за пределами диаграммы.
  1.2 Пустой источник объявляется как «раздел НЕ СОБИРАЛСЯ», а не молчаливой
      пустой строкой — по несобранным данным нельзя утверждать об отсутствии.
  1.4 Значения полей структуры данных показываются как есть (имена полей),
      без сокрытия по подстроке имени.

ИСПРАВЛЕНО ПОПУТНО (дефекты рендеринга, уровень 3.1):
  - `_sanitize` вызывался, но определён был `sanitize` → NameError при любом
    непустом наборе классов. Оставлено одно имя `sanitize` и алиас `_sanitize`.
  - Строка «+... (N more)» не является валидным членом classDiagram и ломала
    разбор блока. Заменена на комментарий Mermaid (%% …) вне тела класса.
  - Коллизии имён после очистки (Foo_Bar и FooBar → FooBar) сливали два разных
    класса в один узел. Добавлено разрешение коллизий суффиксом.
  - Имена, совпадающие со служебными словами Mermaid (class, note, direction),
    экранируются префиксом.
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Set, Tuple

# Служебные слова Mermaid, которые нельзя использовать как идентификатор узла.
MERMAID_RESERVED = {
    "class", "classDiagram", "note", "direction", "link", "callback",
    "click", "cssClass", "style", "namespace", "end", "state",
}

NOT_COLLECTED_NOTE = ("Раздел НЕ СОБИРАЛСЯ: сведений о классах нет, "
                      "а не «проверено — классов нет». Инструмент: analyze_python.")


def sanitize(name: str) -> str:
    """Mermaid не допускает пробелы, точки и спецсимволы в идентификаторах."""
    cleaned = re.sub(r"[^A-Za-z0-9_]", "", str(name or "").strip())
    if not cleaned:
        return "Unknown"
    if cleaned[0].isdigit():
        cleaned = "C" + cleaned
    if cleaned in MERMAID_RESERVED:
        cleaned = "Cls_" + cleaned
    return cleaned


# Совместимость с прежним внутренним именем
_sanitize = sanitize


def _methods_of(c: Dict[str, Any]) -> List[str]:
    """
    Правка 1.1: методы могут приходить как список имён (старый формат)
    или как список словарей с признаками (новый). Поддержаны оба.
    """
    raw = c.get("methods") or []
    out: List[str] = []
    for m in raw:
        if isinstance(m, dict):
            nm = str(m.get("name", "")).strip()
            if nm:
                out.append(nm)
        elif m:
            out.append(str(m).strip())
    declared = c.get("method_names")
    if declared and not out:
        out = [str(x).strip() for x in declared if str(x).strip()]
    return out


def _methods_count(c: Dict[str, Any]) -> int:
    declared = c.get("methods_count")
    if isinstance(declared, int) and declared > 0:
        return declared
    return len(_methods_of(c))


def _stereotype(c: Dict[str, Any]) -> Optional[str]:
    """dataclass / enum — объясняет отсутствие методов, а не выглядит дефектом."""
    marks = []
    if c.get("is_dataclass"):
        marks.append("dataclass")
    if c.get("is_enum"):
        marks.append("enumeration")
    return ", ".join(marks) if marks else None


def generate_class_diagram(
    classes: List[Dict[str, Any]],
    max_nodes: int = 25,
    max_methods_per_class: int = 8,
    max_fields_per_class: int = 6,
    show_private: bool = False,
    empty_note: str = "",
) -> str:
    """
    Строит валидный блок ```mermaid classDiagram``` из плоского списка классов.

      - Узлы: классы; приоритет — по числу методов, затем по наличию базовых
        классов, затем по имени. Классы dataclass/enum идут после рабочих:
        они не добавляют сведений о поведении системы.
      - Тело узла: публичные методы; для структур данных — имена полей.
      - Рёбра: наследование Base <|-- Child, только если оба конца в диаграмме.
      - Потолок узлов защищает от раздувания на больших репозиториях.
      - Возвращает пустую строку, если классов нет (или пояснение, если задано
        empty_note).

    Аргументы:
      max_nodes               — максимум узлов;
      max_methods_per_class   — сколько методов показывать в теле узла;
      max_fields_per_class    — сколько полей показывать у dataclass/enum;
      show_private            — включать ли методы, начинающиеся с '_';
      empty_note              — текст вместо пустой строки при отсутствии классов.
    """
    if not classes:
        return empty_note or ""

    # ── Дедупликация по (module, name) ───────────────────────
    seen: Set[Tuple[str, str]] = set()
    unique: List[Dict[str, Any]] = []
    for c in classes:
        key = (str(c.get("module", "")), str(c.get("name", "")))
        if key in seen or not key[1]:
            continue
        seen.add(key)
        unique.append(c)
    if not unique:
        return empty_note or ""

    # ── Приоритет узлов (правка 1.1) ─────────────────────────
    # Поведение важнее структуры: сначала классы с методами.
    def rank(c: Dict[str, Any]) -> tuple:
        structural = bool(c.get("is_dataclass") or c.get("is_enum"))
        return (
            1 if structural else 0,          # структуры данных — после рабочих
            -_methods_count(c),              # больше методов — выше
            -len(c.get("bases") or []),      # участие в иерархии — выше
            str(c.get("name", "")),
        )

    ranked = sorted(unique, key=rank)
    selected = ranked[:max_nodes]

    # ── Разрешение коллизий имён после очистки ───────────────
    used: Dict[str, int] = {}
    safe_names: List[str] = []
    for c in selected:
        base = sanitize(c.get("name", ""))
        if base in used:
            used[base] += 1
            candidate = f"{base}_{used[base]}"
            while candidate in used:
                used[base] += 1
                candidate = f"{base}_{used[base]}"
            used[candidate] = 1
            safe_names.append(candidate)
        else:
            used[base] = 1
            safe_names.append(base)

    names_in_diagram = set(safe_names)
    lines: List[str] = ["classDiagram"]
    omitted_notes: List[str] = []

    # ── Узлы ─────────────────────────────────────────────────
    for c, safe_name in zip(selected, safe_names):
        methods = _methods_of(c)
        if not show_private:
            public = [m for m in methods if not m.startswith("_")]
        else:
            public = list(methods)

        stereotype = _stereotype(c)
        fields = [str(f) for f in (c.get("fields") or []) if str(f).strip()]

        lines.append(f"    class {safe_name} {{")
        if stereotype:
            lines.append(f"        <<{stereotype}>>")

        if public:
            for m in public[:max_methods_per_class]:
                lines.append(f"        +{sanitize(m)}()")
        elif fields and stereotype:
            # Структура данных: поля вместо методов — это её содержание
            for f in fields[:max_fields_per_class]:
                lines.append(f"        +{sanitize(f)}")

        lines.append("    }")

        # Усечение объявляется комментарием ВНЕ тела класса:
        # строка вида «+... (N more)» ломает разбор classDiagram.
        hidden_methods = len(public) - min(len(public), max_methods_per_class)
        if hidden_methods > 0:
            omitted_notes.append(
                f"%% {safe_name}: показано {max_methods_per_class} "
                f"из {len(public)} методов")
        hidden_fields = len(fields) - min(len(fields), max_fields_per_class)
        if stereotype and not public and hidden_fields > 0:
            omitted_notes.append(
                f"%% {safe_name}: показано {max_fields_per_class} "
                f"из {len(fields)} полей")

    # ── Рёбра наследования ───────────────────────────────────
    name_by_original: Dict[str, str] = {}
    for c, safe in zip(selected, safe_names):
        name_by_original.setdefault(str(c.get("name", "")), safe)

    edges: Set[str] = set()
    for c, child in zip(selected, safe_names):
        for base in (c.get("bases") or []):
            parent = name_by_original.get(str(base)) or sanitize(base)
            if parent in names_in_diagram and parent != child:
                edge = f"    {parent} <|-- {child}"
                if edge not in edges:
                    edges.add(edge)
                    lines.append(edge)

    if len(lines) == 1:
        return empty_note or ""

    # Комментарии об усечении — в конце блока, вне тел классов
    lines.extend("    " + note for note in omitted_notes)

    hidden_nodes = len(unique) - len(selected)
    if hidden_nodes > 0:
        lines.append(f"    %% всего классов {len(unique)}, "
                     f"показано {len(selected)}")

    return "```mermaid\n" + "\n".join(lines) + "\n```"


def diagram_from_dossier(dossier: Any, max_nodes: int = 25,
                         max_methods_per_class: int = 8,
                         **kwargs: Any) -> str:
    """
    Удобная точка входа для сборщика: берёт классы из досье.

    Правка 1.2: при несобранном разделе возвращается явное пояснение,
    а не пустая строка — иначе отсутствие диаграммы читается как
    «классов в программе нет».
    """
    modules = getattr(dossier, "modules", None)
    if not modules:
        return NOT_COLLECTED_NOTE
    getter = getattr(dossier, "all_classes", None)
    classes = getter() if callable(getter) else []
    if not classes:
        return NOT_COLLECTED_NOTE
    return generate_class_diagram(
        classes, max_nodes=max_nodes,
        max_methods_per_class=max_methods_per_class, **kwargs)
