"""
tables.py — детерминированные Markdown-таблицы из фактов досье.

Таблицы строятся системой, а не языковой моделью: полнота и достоверность
гарантированы источником фактов. Ранг точки входа (primary/utility) и связи
подсистем тоже детерминированы — их вычисляют dossier и subsystems по графу
импортов, таблицы лишь отображают готовые признаки.

Различие «не собиралось» и «собрано, но пусто» соблюдается во всех таблицах:
пометка НЕ СОБИРАЛСЯ ставится только когда раздел досье действительно пуст.
Если раздел собран, но конкретный срез пуст (нет манифестов зависимостей,
не определены форматы, не разрешились файловые цели), формулировка описывает
результат, а не отсутствие сбора.

Конфигурация показывается указателем всех файлов и подробностями в пределах
лимита: сплошной дамп параметров вытеснял из документа содержательные разделы.

Справочники SECTION_LABELS / SECTION_TOOLS импортируются из dossier.py —
единый источник истины для именования разделов и инструментов.
"""
from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional, Sequence

from dossier import SECTION_LABELS, SECTION_TOOLS

# Категории требований из документации → человекочитаемые названия
DOC_CATEGORY_LABELS = {
    "cpu": "Процессор",
    "memory": "Оперативная память",
    "disk": "Дисковая подсистема",
    "os": "Операционная система",
    "security": "Защита информации",
    "container": "Контейнеризация",
    "network": "Сеть и адреса",
    "python": "Версия Python",
    "integration": "Интеграции",
}

NOT_COLLECTED_NOTE = ("Раздел НЕ СОБИРАЛСЯ: сведений нет, а не «проверено — отсутствует». "
                      "Утверждения об отсутствии по этому разделу недостоверны.")

# Лимиты подробностей конфигурации: указатель всех файлов идёт первым,
# параметры раскрываются в пределах этих границ.
CONFIG_MAX_ROWS_PER_FILE = 40
CONFIG_MAX_FILES = 12


def _escape(text: Any) -> str:
    s = "" if text is None else str(text)
    return s.replace("|", "\\|").replace("\n", " ").strip()


def md_table(headers: Sequence[str], rows: Iterable[Sequence[Any]],
             empty_note: str = "Сведения отсутствуют.") -> str:
    """Markdown-таблица; при отсутствии строк — пояснительная строка."""
    material = [[_escape(c) for c in row] for row in rows]
    if not material:
        return empty_note
    head = "| " + " | ".join(_escape(h) for h in headers) + " |"
    sep = "| " + " | ".join("---" for _ in headers) + " |"
    body = ["| " + " | ".join(row) + " |" for row in material]
    return "\n".join([head, sep] + body)


def _not_collected(tool: str) -> str:
    """Единая формулировка для несобранного раздела."""
    return f"{NOT_COLLECTED_NOTE} Инструмент: `{tool}`."


def _dataflow_collected(dossier) -> bool:
    """
    Собран ли раздел данных вообще. Пустой срез (форматы, кодировки, цели)
    при собранном разделе не означает «не собиралось».
    """
    f = getattr(dossier, "dataflow", None)
    return bool(f and (f.reads or f.writes or f.data_files
                       or f.formats or f.encodings))


# ── состав программы ─────────────────────────────────────────

def modules_table(dossier, limit: int = 60) -> str:
    """
    Метрика называется однозначно. Колонки «Функций модуля» и «Методов в классах»
    разделены: прежняя единая «функций» вводила в заблуждение. Классы dataclass/enum
    помечаются явно: отсутствие методов у них — назначение, а не дефект.
    """
    mods = sorted(getattr(dossier, "modules", {}).values(), key=lambda m: -m.loc)
    if not mods:
        return _not_collected("analyze_python")
    rows = []
    for m in mods[:limit]:
        methods = getattr(m, "methods_total", None)
        if methods is None:
            methods = sum(getattr(c, "methods_count", None) or len(c.methods)
                          for c in m.classes)
        purpose = (m.doc or "").strip()
        if len(purpose) > 140:
            purpose = purpose[:139] + "…"
        rows.append([m.path, m.loc, len(m.classes), len(m.functions),
                     methods, purpose or "—"])
    table = md_table(
        ["Модуль", "Строк", "Классов", "Функций модуля", "Методов в классах", "Назначение"],
        rows, empty_note=_not_collected("analyze_python"))
    tail = ("\n\nПримечание: «Функций модуля» — функции верхнего уровня; "
            "методы классов учитываются отдельно. Нулевое число функций модуля "
            "не означает отсутствие реализации.")
    if len(mods) > limit:
        tail += f"\n\nПоказано {limit} из {len(mods)} модулей."
    return table + tail


def classes_table(dossier, limit: int = 80) -> str:
    """
    Методы перечисляются, классы dataclass/enum помечаются. Отсутствие методов
    у структуры данных объясняется, а не выглядит дефектом.
    """
    classes = []
    for mod in getattr(dossier, "modules", {}).values():
        for c in mod.classes:
            classes.append((mod.path, c))
    if not classes:
        return _not_collected("analyze_python")
    classes.sort(key=lambda pair: (pair[0], getattr(pair[1], "line", 0)))
    rows = []
    for path, c in classes[:limit]:
        marks = []
        if getattr(c, "is_dataclass", False):
            marks.append("dataclass")
        if getattr(c, "is_enum", False):
            marks.append("enum")
        kind = ", ".join(marks) if marks else "обычный"
        names = list(getattr(c, "methods", []) or [])
        count = getattr(c, "methods_count", None) or len(names)
        if names:
            shown = ", ".join(names[:10])
            if len(names) > 10:
                shown += f", … ещё {len(names) - 10}"
        elif marks:
            fields = list(getattr(c, "fields", []) or [])
            reason = "структура данных" if "dataclass" in marks else "перечисление"
            shown = f"методов нет по назначению ({reason})"
            if fields:
                shown += "; поля: " + ", ".join(fields[:8])
        else:
            shown = "—"
        bases = ", ".join(getattr(c, "bases", []) or []) or "—"
        rows.append([f"{path}:{getattr(c, 'line', 0)}", c.name, bases, kind, count, shown])
    table = md_table(
        ["Расположение", "Класс", "Базовые классы", "Вид", "Методов", "Состав методов"],
        rows, empty_note=_not_collected("analyze_python"))
    if len(classes) > limit:
        table += f"\n\nПоказано {limit} из {len(classes)} классов."
    return table


# ── параметры конфигурации ───────────────────────────────────

def _config_file_rank(info: Dict[str, Any]) -> tuple:
    """
    Порядок раскрытия файлов: сначала файлы настроек, затем малая вложенность.
    Без этого порядка лимит файлов отсекал .env и cfg/*, оставляя в документе
    только примеры конфигураций из каталогов образцов.
    """
    path = str(info.get("path", ""))
    low = path.lower()
    named = 0 if any(k in low for k in ("config", "cfg", "settings", ".env")) else 1
    return (named, path.count("/"), path)


def configuration_tables(dossier,
                         max_rows_per_file: int = CONFIG_MAX_ROWS_PER_FILE,
                         group_by_section: bool = True,
                         max_files: int = CONFIG_MAX_FILES) -> str:
    """
    Конфигурация показывается в два слоя: указатель ВСЕХ файлов (путь, формат,
    число параметров), затем подробности по файлам в пределах лимита.

    Прежний сплошной дамп на 52 файла × 200 строк давал порядка 120 тысяч
    символов и вытеснял из документа содержательные разделы. Значения
    показываются полностью; усечение объявляет реальный объём.
    """
    files = getattr(getattr(dossier, "datafiles", None), "files", []) or []
    if not files:
        return _not_collected("inspect_data_files")

    ordered = sorted(files, key=_config_file_rank)

    def count_of(info: Dict[str, Any]) -> int:
        return info.get("total_rows") or len(info.get("rows", []) or [])

    total_params = sum(count_of(i) for i in files)
    blocks: List[str] = [
        f"Файлов данных: {len(files)}; параметров: {total_params}.",
        md_table(["Файл", "Формат", "Параметров"],
                 [[i["path"], i.get("format", "—"), count_of(i)] for i in ordered]),
    ]

    detailed = ordered[:max_files] if max_files and max_files > 0 else ordered
    for info in detailed:
        rows = info.get("rows", []) or []
        total = info.get("total_rows", len(rows))
        title = f"{info['path']} — формат {info['format']}, параметров {total}"
        masked_keys = [r["key"] for r in rows if r.get("masked")]
        if masked_keys:
            title += (f" (скрыты по явному перечню: {', '.join(masked_keys[:5])}"
                      + (f" и ещё {len(masked_keys) - 5}" if len(masked_keys) > 5 else "")
                      + ")")
        shown = rows[:max_rows_per_file]
        if group_by_section:
            body = _grouped_parameter_tables(shown)
        else:
            body = md_table(
                ["Параметр", "Тип", "Значение", "Назначение"],
                [[r["key"], r["type"], r.get("value", ""), r.get("desc", "")]
                 for r in shown],
                empty_note="Разбираемые параметры не обнаружены.")
        tail = ""
        if total > len(shown):
            tail = (f"\n\nПоказано {len(shown)} из {total} параметров. "
                    f"Полный перечень сохранён в досье.")
        if info.get("error"):
            tail += f"\n\nПримечание: {info['error']}"
        blocks.append(f"{title}\n\n{body}{tail}")

    if len(detailed) < len(files):
        blocks.append(f"Подробно показаны {len(detailed)} из {len(files)} файлов "
                      f"(приоритет — файлы настроек и малая вложенность). "
                      f"Параметры остальных файлов сохранены в досье.")
    return "\n\n".join(blocks)


def _grouped_parameter_tables(rows: List[Dict[str, Any]]) -> str:
    """
    Группировка по разделу верхнего уровня: вместо сплошного дампа —
    несколько компактных таблиц с заголовками разделов.
    """
    groups: Dict[str, List[Dict[str, Any]]] = {}
    for r in rows:
        key = str(r.get("key", ""))
        section = key.split(".", 1)[0] if "." in key else "(корень)"
        groups.setdefault(section, []).append(r)
    blocks: List[str] = []
    for section, items in groups.items():
        meaningful = [r for r in items
                      if r.get("type") != "раздел" or r.get("desc")]
        if not meaningful:
            continue
        head = f"**Раздел `{section}`** ({len(items)} параметров)"
        table = md_table(
            ["Параметр", "Тип", "Значение", "Назначение"],
            [[r["key"], r["type"], r.get("value", ""), r.get("desc", "")]
             for r in meaningful],
            empty_note="")
        if table:
            blocks.append(f"{head}\n\n{table}")
    return "\n\n".join(blocks) if blocks else "Разбираемые параметры не обнаружены."


def parameters_table(dossier, only_masked: bool = False,
                     only_sensitive: bool = False) -> str:
    """
    Сводная таблица параметров всех файлов (плоский вид).
    only_sensitive сохранён для совместимости и означает то же, что only_masked.
    """
    flag = only_masked or only_sensitive
    rows = []
    for info in getattr(getattr(dossier, "datafiles", None), "files", []) or []:
        for r in info.get("rows", []) or []:
            if flag and not r.get("masked"):
                continue
            rows.append([info["path"], r["key"], r["type"],
                         r.get("value", ""), r.get("desc", "")])
    return md_table(["Файл", "Параметр", "Тип", "Значение", "Назначение"], rows,
                    empty_note=_not_collected("inspect_data_files"))


# ── вызов программы ──────────────────────────────────────────

def entry_points_table(dossier) -> str:
    """
    Главная точка входа — первой, утилиты помечены. Признаки primary/utility
    проставляет dossier по графу импортов при ингесте наблюдения inspect_interfaces.
    """
    f = getattr(dossier, "interfaces", None)
    if f is None or not (f.entries or f.manifests or f.containers):
        return _not_collected("inspect_interfaces")

    def rank(e):
        return (0 if e.get("primary") else (2 if e.get("utility") else 1),
                e.get("path", ""), e.get("line", 0))

    def role(e):
        if e.get("primary"):
            return "главная точка входа"
        if e.get("utility"):
            return "вспомогательная утилита"
        return "—"

    rows = []
    for e in sorted(f.entries, key=rank):
        if e.get("kind") == "guard":
            purpose = "Блок запуска: " + (", ".join(e.get("calls", [])) or "—")
        else:
            pref = "асинхронная " if e.get("async") else ""
            purpose = f"{pref}функция {e.get('name')}()"
        rows.append([f"{e['path']}:{e['line']}", purpose, role(e)])
    for m in f.manifests:
        rows.append([m["file"], f"Объявление команды {m['name']} → {m['target']}", "—"])
    for c in f.containers:
        rows.append([c["file"], f"{c['directive']} {' '.join(c['value'])}", "—"])
    return md_table(["Расположение", "Способ вызова", "Роль"], rows)


def cli_arguments_table(dossier) -> str:
    """
    Владелец аргумента показан явно, аргументы главной точки — первыми.
    Без колонки владельца флаги --json/--config/--product разных парсеров
    выглядели неразличимыми дублями.
    """
    f = getattr(dossier, "interfaces", None)
    if f is None:
        return _not_collected("inspect_interfaces")
    if not f.cli:
        # Раздел интерфейсов может быть собран (точки входа, контейнеры,
        # манифесты), но без аргументов argparse — так бывает у проектов
        # на FastAPI/Flask/Django и у сервисов с конфигурацией через файлы.
        collected = bool(f.entries or f.manifests or f.containers)
        if not collected:
            return _not_collected("inspect_interfaces")
        return ("Аргументы командной строки: точки входа в репозитории есть, "
                "но вызовы `add_argument` среди изученных модулей не выявлены. "
                "Возможно, параметры задаются через конфигурационные файлы "
                "или переменные окружения, а не через argparse.")

    def rank(a):
        return (0 if a.get("primary") else (2 if a.get("utility") else 1),
                a.get("path", ""), a.get("line", 0))

    rows = []
    for a in sorted(f.cli, key=rank):
        rows.append([", ".join(a["flags"]),
                     a.get("path", "—"),
                     a.get("default") if a.get("default") is not None else "—",
                     "да" if a.get("required") else "нет",
                     a.get("help", "")])
    return md_table(["Аргумент", "Владелец (модуль)", "Значение по умолчанию",
                     "Обязательный", "Назначение"], rows)


# ── данные ───────────────────────────────────────────────────

def data_formats_table(dossier) -> str:
    f = getattr(dossier, "dataflow", None)
    if f is None:
        return _not_collected("inspect_data_io")
    if not f.formats:
        if not _dataflow_collected(dossier):
            return _not_collected("inspect_data_io")
        return "Форматы файловых операций по изученным модулям не определены."
    rows = [[fmt, count] for fmt, count in
            sorted(f.formats.items(), key=lambda x: -x[1])]
    return md_table(["Формат", "Число обращений"], rows)


def encodings_table(dossier) -> str:
    f = getattr(dossier, "dataflow", None)
    if f is None:
        return _not_collected("inspect_data_io")
    if not f.encodings:
        if not _dataflow_collected(dossier):
            return _not_collected("inspect_data_io")
        return ("Кодировки в файловых операциях явно не заданы: "
                "чтение и запись выполняются с кодировкой по умолчанию.")
    rows = [[enc, count] for enc, count in
            sorted(f.encodings.items(), key=lambda x: -x[1])]
    return md_table(["Кодировка", "Число обращений"], rows)


def io_operations_table(dossier, direction: str = "read", limit: int = 40) -> str:
    f = getattr(dossier, "dataflow", None)
    if f is None:
        return _not_collected("inspect_data_io")
    ops = f.reads if direction == "read" else f.writes
    label = "Чтение" if direction == "read" else "Запись"
    if not ops:
        if not _dataflow_collected(dossier):
            return f"{label}: {_not_collected('inspect_data_io')}"
        return (f"{label}: операции с определимыми файловыми целями "
                f"среди изученных модулей не выявлены.")
    # Строки с разрешённым именем файла — первыми: они несут конкретику.
    ordered = sorted(ops, key=lambda o: (not o.get("target"),
                                         o.get("path", ""), o.get("line", 0)))
    rows = []
    for o in ordered[:limit]:
        rows.append([o.get("target") or "—", o.get("format") or "—",
                     o.get("encoding") or "—", f"{o['path']}:{o['line']}"])
    table = md_table(["Данные", "Формат", "Кодировка", "Расположение в коде"], rows)
    if len(ops) > limit:
        table += f"\n\nПоказано {limit} из {len(ops)} операций."
    return table


def data_files_table(dossier) -> str:
    f = getattr(dossier, "dataflow", None)
    if f is None:
        return _not_collected("inspect_data_io")
    if not f.data_files:
        if not _dataflow_collected(dossier):
            return _not_collected("inspect_data_io")
        return "Файлы данных среди изученных путей не выявлены."
    known = {i["path"]: i for i in
             getattr(getattr(dossier, "datafiles", None), "files", []) or []}
    rows = []
    for p in sorted(f.data_files):
        info = known.get(p)
        count = (info.get("total_rows") or len(info.get("rows", []))) if info else "—"
        rows.append([p, info["format"] if info else "—", count])
    return md_table(["Файл", "Формат", "Параметров"], rows)


# ── требования из документации ───────────────────────────────

def doc_requirements_table(dossier) -> str:
    """
    Требования, извлечённые из проектной документации. Это единственный источник
    сведений о технических средствах и условиях применения: из кода они
    невыводимы в принципе.
    """
    docs = getattr(dossier, "documentation", None)
    if docs is None or not getattr(docs, "files", None):
        return _not_collected("read_docs")
    reqs = getattr(docs, "requirements", []) or []
    if not reqs:
        return ("Проектная документация собрана; явные формулировки требований "
                "к техническим средствам и условиям применения в ней не выделены.")
    rows = []
    for r in reqs:
        cat = DOC_CATEGORY_LABELS.get(str(r.get("category", "")),
                                      str(r.get("category", "прочее")))
        rows.append([cat, r.get("text", ""), f"{r['path']}:{r['line']}"])
    order = {k: i for i, k in enumerate(DOC_CATEGORY_LABELS.values())}
    rows.sort(key=lambda row: order.get(row[0], len(order)))
    return md_table(["Категория требования", "Формулировка из документации",
                     "Источник"], rows)


def documentation_table(dossier) -> str:
    """Перечень собранных документов с разделами — оглавление источников."""
    docs = getattr(dossier, "documentation", None)
    if docs is None or not getattr(docs, "files", None):
        return _not_collected("read_docs")
    rows = []
    for info in docs.files:
        heads = info.get("headings", []) or []
        titles = "; ".join(h.get("title", "") for h in heads[:6])
        if len(heads) > 6:
            titles += f"; … ещё {len(heads) - 6}"
        rows.append([info["path"], info.get("lines", 0), len(heads), titles or "—"])
    total = getattr(docs, "total_candidates", 0) or len(docs.files)
    table = md_table(["Документ", "Строк", "Разделов", "Заголовки"], rows)
    if total > len(docs.files):
        table += (f"\n\nПоказано {len(docs.files)} из {total} найденных документов "
                  f"(приоритет — осмысленные имена и малая вложенность).")
    return table


# ── среда и связи ────────────────────────────────────────────

def environment_table(dossier) -> str:
    """
    Требования к среде исполнения. Три источника:
    1) манифесты и код (версия Python, ОС, контейнеры);
    2) переменные окружения — прочитанные в коде и объявленные в .env;
    3) требования из проектной документации (ядра, память, МРД).
    Без третьего источника проект с требованиями только в документации
    показал бы пустую таблицу.
    """
    f = getattr(dossier, "environment", None)
    rows = []
    if f is not None:
        for r in f.python:
            rows.append(["Версия языка Python", r, "манифест"])
        for p in f.platforms:
            rows.append(["Операционная система", p, "манифест"])
        for c in f.containers:
            rows.append(["Базовый образ контейнера", c, "Dockerfile"])
        if f.env_vars:
            rows.append(["Переменные окружения (используются в коде)",
                         ", ".join(dict.fromkeys(f.env_vars)), "код"])
    for info in getattr(getattr(dossier, "datafiles", None), "files", []) or []:
        if info.get("format") == "переменные окружения":
            names = [r["key"] for r in info.get("rows", []) or []]
            if names:
                rows.append([f"Переменные окружения (объявлены в {info['path']})",
                             ", ".join(dict.fromkeys(names)), info["path"]])
    docs = getattr(dossier, "documentation", None)
    for r in (getattr(docs, "requirements", []) or [] if docs else []):
        cat = DOC_CATEGORY_LABELS.get(str(r.get("category", "")),
                                      str(r.get("category", "прочее")))
        rows.append([cat, r.get("text", ""), f"{r['path']}:{r['line']}"])
    if not rows:
        return _not_collected("inspect_environment / read_docs")
    return md_table(["Требование", "Значение", "Источник"], rows)


def external_links_table(dossier) -> str:
    f = getattr(dossier, "environment", None)
    rows = []
    seen = set()
    if f is not None:
        for n in f.network:
            key = (n["call"], n.get("url", ""))
            if key in seen:
                continue
            seen.add(key)
            rows.append(["Сетевая служба", n["call"], n.get("url") or "—",
                         f"{n['path']}:{n['line']}"])
        for p in f.processes:
            rows.append(["Сторонняя программа", p["call"], p.get("cmd") or "—",
                         f"{p['path']}:{p['line']}"])
    docs = getattr(dossier, "documentation", None)
    for r in (getattr(docs, "requirements", []) or [] if docs else []):
        if str(r.get("category")) == "integration":
            rows.append(["Интеграция (по документации)", r.get("text", ""), "—",
                         f"{r['path']}:{r['line']}"])
    if not rows:
        return _not_collected("inspect_environment / read_docs")
    return md_table(["Вид связи", "Средство обращения", "Адрес или команда",
                     "Источник"], rows)


def dependencies_table(dossier) -> str:
    """
    Отсутствие манифеста — результат сбора, а не отсутствие сбора.
    Прежняя пометка «Раздел НЕ СОБИРАЛСЯ» попадала в документ и утверждала,
    что сведения не собирались, хотя инструмент отработал и манифестов нет.
    """
    deps = getattr(dossier, "deps", {}) or {}
    if not deps:
        return ("Манифест зависимостей (requirements.txt, pyproject.toml, "
                "setup.py, setup.cfg, Pipfile) в корне репозитория не обнаружен. "
                "Состав внешних библиотек определяется по импортам исходных текстов.")
    rows = []
    for fname, items in deps.items():
        for d in items:
            rows.append([d, fname])
    return md_table(["Компонент", "Источник объявления"], rows,
                    empty_note="Манифест зависимостей найден, но объявления "
                               "зависимостей не разобраны.")


def subsystems_table(dossier) -> str:
    """
    Состав подсистем и их соответствие исходным текстам (приложение к документу).
    Связи между подсистемами построены системой из графа импортов исходных
    модулей (в обоих направлениях), а не заданы языковой моделью.
    """
    subs = getattr(getattr(dossier, "subsystems", None), "subsystems", []) or []
    if not subs:
        return "Карта подсистем не построена."
    names = {s.id: s.name for s in subs}
    rows = []
    for s in subs:
        links = ", ".join(names.get(x, x) for x in s.links) or "—"
        rows.append([s.name, s.purpose, ", ".join(s.modules), links])
    table = md_table(["Подсистема", "Назначение", "Состав", "Взаимодействует с"], rows)
    return table + ("\n\nПримечание: связи между подсистемами построены системой "
                    "из графа импортов исходных модулей (в обоих направлениях), "
                    "а не заданы языковой моделью.")


# ── граф связей модулей ──────────────────────────────────────

def module_graph_table(dossier) -> str:
    """
    Граф связей модулей — детерминированный, из импортов предскана.
    Даёт проверяемое основание для колонки «Взаимодействует с» и для
    ранга точки входа. Подключается через profiles.yaml: tables: [module_graph].
    """
    gf = getattr(dossier, "graph", None)
    if gf is None or not getattr(gf, "edges", None):
        return "Граф связей модулей не построен."
    rows = []
    utilities = set(getattr(gf, "utilities", []))
    orchestrator = getattr(gf, "orchestrator", "")
    for m in sorted(gf.edges, key=lambda x: (x in utilities, x)):
        if m == orchestrator:
            role = "главный модуль"
        elif m in utilities:
            role = "утилита вне ядра"
        else:
            role = "ядро"
        rows.append([m, role,
                     ", ".join(gf.edges.get(m, [])) or "—",
                     ", ".join(gf.reverse.get(m, [])) or "—",
                     ", ".join(gf.external.get(m, [])[:8]) or "—"])
    return md_table(["Модуль", "Роль", "Использует", "Используется в",
                     "Внешние библиотеки"], rows)


# ── полнота свидетельств ─────────────────────────────────────

def evidence_coverage_table(dossier, required: Optional[Iterable[str]] = None) -> str:
    """
    Сводка полноты: какие разделы собраны, какие нет. Пустой раздел помечается
    как «не собирался» — это запрещает утверждения об отсутствии по нему.
    """
    has_facts = getattr(dossier, "has_facts", None)
    kinds = list(required) if required else list(SECTION_LABELS)
    rows = []
    for kind in kinds:
        label = SECTION_LABELS.get(kind, kind)
        tool = SECTION_TOOLS.get(kind, "—")
        if callable(has_facts):
            filled = bool(has_facts(kind))
        else:
            filled = _fallback_has_facts(dossier, kind)
        rows.append([label, tool, "собран" if filled else "НЕ СОБИРАЛСЯ"])
    table = md_table(["Раздел свидетельств", "Инструмент", "Состояние"], rows)
    gaps = [r[0] for r in rows if r[2] != "собран"]
    if gaps:
        table += ("\n\n" + NOT_COLLECTED_NOTE
                  + " Не собраны: " + ", ".join(gaps) + ".")
    return table


def _fallback_has_facts(dossier, kind: str) -> bool:
    """Для старых версий dossier.py без метода has_facts."""
    if kind == "tree":
        return bool(getattr(dossier, "tree", None))
    if kind == "modules":
        return bool(getattr(dossier, "modules", None))
    if kind == "deps":
        return bool(getattr(dossier, "deps", None))
    if kind == "excerpts":
        return bool(getattr(dossier, "excerpts", None))
    if kind == "search":
        return bool(getattr(dossier, "search_hits", None))
    if kind == "interfaces":
        f = getattr(dossier, "interfaces", None)
        return bool(f and (f.entries or f.cli or f.manifests or f.containers))
    if kind == "dataflow":
        return _dataflow_collected(dossier)
    if kind == "environment":
        f = getattr(dossier, "environment", None)
        return bool(f and (f.python or f.platforms or f.containers
                           or f.network or f.processes or f.env_vars))
    if kind == "datafiles":
        f = getattr(dossier, "datafiles", None)
        return bool(f and f.files)
    if kind == "documentation":
        f = getattr(dossier, "documentation", None)
        return bool(f and getattr(f, "files", None))
    if kind == "subsystems":
        f = getattr(dossier, "subsystems", None)
        return bool(f and f.subsystems)
    if kind == "product_outputs":
        f = getattr(dossier, "product_outputs", None)
        return bool(f and getattr(f, "artifacts", None))
    if kind == "graph":
        f = getattr(dossier, "graph", None)
        return bool(f and getattr(f, "edges", None))
    return False


# ── реестр таблиц ────────────────────────────────────────────

TABLE_BUILDERS = {
    "configuration": configuration_tables,
    "parameters": parameters_table,
    "entry_points": entry_points_table,
    "cli_arguments": cli_arguments_table,
    "data_formats": data_formats_table,
    "encodings": encodings_table,
    "data_files": data_files_table,
    "environment": environment_table,
    "external_links": external_links_table,
    "dependencies": dependencies_table,
    "inputs": lambda d: io_operations_table(d, "read"),
    "outputs": lambda d: io_operations_table(d, "write"),
    "subsystems": subsystems_table,
    "modules": modules_table,
    "classes": classes_table,
    "doc_requirements": doc_requirements_table,
    "documentation": documentation_table,
    "evidence_coverage": evidence_coverage_table,
    "module_graph": module_graph_table,
}


def build_tables(names: Iterable[str], dossier) -> str:
    """Собирает указанные таблицы в единый блок для внедрения в документ."""
    blocks: List[str] = []
    for name in names:
        fn = TABLE_BUILDERS.get(name)
        if fn is None:
            continue
        text = fn(dossier)
        if text:
            blocks.append(text)
    return "\n\n".join(blocks)
