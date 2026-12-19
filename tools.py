"""
tools.py — read-only инструменты репозитория.

Каждый инструмент возвращает человекочитаемый текст для агента
и машиночитаемый хвост "@@JSON@@{...}" для детерминированного досье.
WriteFileTool отсутствует: запись файлов — ответственность Python-конвейера.

Слой инструментов — нижний: dossier импортирует tools, обратно нельзя.
Поэтому инструменты НЕ строят граф связей и НЕ выбирают главную точку входа.
Ранг (primary/utility) проставляет dossier при ингесте наблюдения по графу
импортов; якорный CORE_MODULES здесь — резерв на случай пустого графа.

Разбор кода:
  analyze_source() вынесена из инструмента, чтобы предскан репозитория
  использовал ту же логику без вызова LLM. Методы классов считаются отдельно
  от функций уровня модуля; признаки dataclass/enum объясняют отсутствие
  методов и снимают ложный вывод «незавершённая реализация».

Поиск:
  grep принимает и каталог, и конкретный файл. Обход rglob("*.py") по файлу
  не даёт ничего — поэтому поиск с path='main.py' раньше всегда возвращал
  «не найден», и агент перебирал паттерны вслепую, сжигая шаги.

Исключения:
  применяются ПО ОТНОСИТЕЛЬНОМУ ПУТИ, а не по базовому имени. EXCLUDE_PATHS
  пуст по умолчанию и заполняется через register_exclude_path() из main.py
  фактическими путями собственных выводов. Корневой README.md анализируемого
  репозитория остаётся видимым; каталог docs не исключён целиком — там лежит
  проектная документация. Каталог .docs исключён оператором намеренно:
  это рабочие материалы, а не документация анализируемого изделия.
  Из фактов исключены инструкции модели (prompts/), служебные заметки,
  отладочные отчёты и файлы блокировок.

Качество свидетельств:
  - требования из документации категорируются по ключевым словам, границы
    предложения определяются отдельно: точки в версиях (22.04) и именах
    файлов (config.yaml) не рвут формулировку;
  - одно требование — одна категория, disk приоритетнее memory;
  - markdown-акценты и маркеры списков чистятся из текста требований;
  - сетевой детектор исключает regex-методы и настройки (Timeout/Limits);
  - операции ввода-вывода отбираются по имени файловой функции; цель
    очищается от переменных, разметки и шаблонов, но сама операция
    сохраняется — p.read_text(encoding=…) есть файловая операция, даже
    когда имя файла задано переменной и статически не разрешается;
  - значения конфигурации показываются как есть; маскировка возможна только
    по явному перечню имён через set_mask_keys();
  - структура файлов данных отдаётся указателем всех файлов, подробности —
    в пределах бюджета наблюдения; полный перечень остаётся в JSON досье.

Предупреждение о большом чтении выполняется в agent.py (_warn_large_read)
до вызова инструмента — здесь его нет намеренно.
"""
from __future__ import annotations

import ast
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

JSON_MARKER = "\n@@JSON@@ "

# Каталоги, не относящиеся к исходникам и документации проекта.
# 'docs' здесь НЕТ намеренно: там лежит проектная документация.
# '.docs' исключён оператором: рабочие материалы, не документация изделия.
SKIP_DIRS = {".git", "__pycache__", ".venv", "venv", "node_modules",
             ".idea", ".vscode", "var", ".pytest_cache", ".mypy_cache",
             "site-packages", "dist", "build", ".tox", ".eggs",
             ".old", "old", "archive", "deprecated", "legacy",
             ".docs"}

# Исключения ПО ПУТИ (относительно корня репозитория), а не по имени.
# Пусто по умолчанию: заполняется из main.py через register_exclude_path().
EXCLUDE_PATHS: Set[str] = set()

# Совместимость: старое имя EXCLUDE_FILES — алиас на EXCLUDE_PATHS.
EXCLUDE_FILES = EXCLUDE_PATHS

# Каталоги с инструкциями модели и тестами — не документация проекта.
DOC_SKIP_DIRS = {"prompts", "tests", "test", "examples", "samples"}
# Служебные заметки и манифесты, не являющиеся документацией.
DOC_SKIP_FILES = {"next.md", "todo.md", "changelog.md", "requirements.txt",
                  "requirements-dev.txt", "requirements_dev.txt"}
# Отладочные артефакты и файлы блокировок — не конфигурация проекта.
ARTIFACT_FILES = {"server_report.json", "package-lock.json", "poetry.lock",
                  "Pipfile.lock", "yarn.lock", "composer.lock"}

# Признаки декораторов и баз, объясняющих отсутствие методов у класса.
DATACLASS_DECORATORS = ("dataclass", "dataclasses.dataclass")
ENUM_BASE_NAMES = ("Enum", "IntEnum", "StrEnum", "Flag", "IntFlag")

# Резервный признак главной точки входа: модуль с __main__-guard, импортирующий
# хотя бы один якорь ядра. Основной критерий — достижимость по графу импортов,
# его применяет dossier при ингесте наблюдения и перезаписывает эти значения.
CORE_MODULES = {"agent", "planner", "builder", "assembler", "dossier"}


def attach_data(text: str, data: Dict[str, Any]) -> str:
    """Прикрепляет структурированные данные к тексту наблюдения."""
    return text + JSON_MARKER + json.dumps(data, ensure_ascii=False)


def split_observation(obs: str) -> tuple[str, Optional[Dict]]:
    """Разделяет наблюдение на текст и данные."""
    if JSON_MARKER in obs:
        text, raw = obs.split(JSON_MARKER, 1)
        try:
            return text, json.loads(raw)
        except json.JSONDecodeError:
            return text, None
    return obs, None


def _norm(path: Any) -> str:
    """
    Нормализация пути: разделители к '/' и снятие префикса './'.
    lstrip('./') снимал ведущую точку у имён '.docs', '.env', '.dev132' —
    путь превращался в 'docs/...', 'env', 'dev132/...' и переставал
    совпадать с перечнем исключений.
    """
    s = str(path).replace("\\", "/").strip()
    while s.startswith("./"):
        s = s[2:]
    return s


def register_exclude_path(rel_path: str) -> None:
    """
    Регистрация собственного вывода по относительному пути.
    Вызывается из main.py: register_exclude_path("docs/README.md").
    Голое имя файла НЕ принимается — иначе исключение станет глобальным
    и убьёт README.md любого анализируемого репозитория.
    """
    p = _norm(rel_path)
    if p and "/" in p:
        EXCLUDE_PATHS.add(p)


def is_excluded(p: Path) -> bool:
    """
    Проверка исключений. Сигнатура сохранена для dossier.py.

    Порядок: каталоги из SKIP_DIRS → точное совпадение нормализованного пути
    с EXCLUDE_PATHS → совпадение хвоста пути (для абсолютных путей вне корня).
    Базовое имя файла само по себе НЕ является основанием для исключения.
    """
    parts = p.parts
    if any(part in SKIP_DIRS for part in parts):
        return True
    norm = _norm(p)
    if norm in EXCLUDE_PATHS:
        return True
    return any(norm.endswith("/" + ex) for ex in EXCLUDE_PATHS)


def is_artifact(p: Path) -> bool:
    """Отладочные отчёты и файлы блокировок."""
    return p.name in ARTIFACT_FILES


class Tool:
    name = "tool"
    description = ""

    def __init__(self):
        self.repo_path = Path(".")
        self._mask_keys: Set[str] = set()

    def set_repo_path(self, repo_path: Path) -> None:
        self.repo_path = Path(repo_path).resolve()

    def set_mask_keys(self, keys: Optional[List[str]]) -> None:
        """
        ТОЧНЫЙ перечень имён параметров, значения которых скрывать.
        Умолчание — пусто, то есть не скрывать ничего. Сравнение точное,
        по последнему сегменту пути параметра, без подстрок.
        """
        self._mask_keys = {str(k).strip().lower() for k in (keys or []) if str(k).strip()}

    def _resolve(self, path: str) -> Path:
        p = Path(path or ".")
        return p if p.is_absolute() else (self.repo_path / p).resolve()

    def _rel(self, p: Path) -> str:
        try:
            return str(p.relative_to(self.repo_path)).replace("\\", "/")
        except ValueError:
            return str(p).replace("\\", "/")

    def _read(self, p: Path) -> str:
        try:
            return p.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            return p.read_text(encoding="cp1251", errors="replace")

    async def execute(self, **kwargs) -> str:
        raise NotImplementedError


# ── навигация ────────────────────────────────────────────────

class ListDirTool(Tool):
    name = "list_dir"
    description = "Содержимое директории. Args: path (str, default '.')"

    async def execute(self, path: str = ".") -> str:
        d = self._resolve(path)
        if not d.is_dir():
            return f"❌ Директория не найдена: {path}"
        entries = []
        lines = []
        for item in sorted(d.iterdir(), key=lambda x: (x.is_file(), x.name.lower())):
            if item.name in SKIP_DIRS:
                continue
            is_dir = item.is_dir()
            entries.append({"name": item.name, "type": "dir" if is_dir else "file"})
            lines.append(("📁 " if is_dir else "📄 ") + item.name)
        rel = self._rel(d)
        return attach_data(f"Содержимое {rel}:\n" + "\n".join(lines),
                           {"kind": "list_dir", "path": rel, "entries": entries})


class ReadFileTool(Tool):
    """
    Единый инструмент чтения файлов.

    - Без start_line/end_line: читает файл целиком (обрезается при большом размере).
    - С start_line и/или end_line: читает диапазон строк с нумерацией.
    """
    name = "read_file"
    description = ("Читает файл целиком или диапазон строк с нумерацией. "
                   "Args: path (str), start_line (int, optional), end_line (int, optional). "
                   "Без start_line/end_line читает весь файл (обрезается при >8000 симв.). "
                   "С ними — читает указанный диапазон строк.")
    MAX_CHARS = 8000

    async def execute(self, path: str,
                      start_line: Optional[int] = None,
                      end_line: Optional[int] = None) -> str:
        p = self._resolve(path)
        if not p.is_file():
            return f"❌ Файл не найден: {path}"

        # ── режим диапазона ──────────────────────────────────
        if start_line is not None or end_line is not None:
            lines = self._read(p).splitlines()
            total = len(lines)
            s = max(1, int(start_line or 1))
            e = min(total, int(end_line or total))
            if s > e:
                return f"❌ Неверный диапазон: {s} > {e}"
            body = "\n".join(f"{i + s:>4}: {ln}"
                             for i, ln in enumerate(lines[s - 1:e]))
            header = f"📄 {self._rel(p)} (строки {s}-{e} из {total})"
            return attach_data(f"{header}\n{body}",
                               {"kind": "read_file", "path": self._rel(p),
                                "start": s, "end": e, "total": total,
                                "content": body})

        # ── режим полного файла ──────────────────────────────
        content = self._read(p)
        shown = content[:self.MAX_CHARS]
        note = (f"\n\n... [обрезано, всего {len(content)} символов]"
                if len(content) > self.MAX_CHARS else "")
        return attach_data(shown + note,
                           {"kind": "read_file", "path": self._rel(p),
                            "lines": len(content.splitlines()), "content": shown})


class GrepTool(Tool):
    """
    Поиск по регулярному выражению.

    path может быть каталогом (обход *.py внутри) или конкретным файлом
    (поиск в нём, любое текстовое расширение). Обход rglob по файлу не даёт
    ничего — без этой ветки поиск с path='main.py' всегда возвращал
    «не найден», и агент перебирал паттерны вслепую.
    """
    name = "grep"
    description = ("Поиск regex. Args: pattern (str), path (str, default '.'). "
                   "path — каталог (обходятся *.py внутри) или конкретный файл "
                   "(поиск в нём, любое текстовое расширение).")
    MAX_HITS_PER_FILE = 5
    MAX_FILES_SHOWN = 40

    async def execute(self, pattern: str, path: str = ".") -> str:
        root = self._resolve(path)
        try:
            rx = re.compile(pattern, re.IGNORECASE)
        except re.error as e:
            return f"❌ Некорректный regex: {e}"

        if root.is_file():
            if is_excluded(root):
                return f"❌ Путь исключён из анализа: {self._rel(root)}"
            targets = [root]
        elif root.is_dir():
            targets = [f for f in sorted(root.rglob("*.py")) if not is_excluded(f)]
        else:
            return f"❌ Путь не найден: {path}"

        hits: List[Dict[str, Any]] = []
        out: List[str] = []
        scanned = 0
        shown_files = 0
        for f in targets:
            try:
                lines = self._read(f).splitlines()
            except Exception:
                continue
            scanned += 1
            local = [(i, ln.strip()) for i, ln in enumerate(lines, 1) if rx.search(ln)]
            if not local:
                continue
            rel = self._rel(f)
            for i, ln in local:
                hits.append({"path": rel, "line": i, "text": ln})
            if shown_files < self.MAX_FILES_SHOWN:
                out.append(f"\n{rel}:")
                for i, ln in local[:self.MAX_HITS_PER_FILE]:
                    out.append(f"  Строка {i}: {ln}")
                if len(local) > self.MAX_HITS_PER_FILE:
                    out.append(f"  ... и ещё {len(local) - self.MAX_HITS_PER_FILE}")
                shown_files += 1

        scope = self._rel(root)
        if not hits:
            return (f"Паттерн '{pattern}' не найден "
                    f"(область: {scope}, просмотрено файлов: {scanned})")
        header = (f"Найдено совпадений: {len(hits)} "
                  f"(область: {scope}, просмотрено файлов: {scanned}):")
        return attach_data(header + "\n".join(out),
                           {"kind": "grep", "pattern": pattern, "hits": hits})


# ── анализ кода ──────────────────────────────────────────────

def _ast_name(node) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return f"{_ast_name(node.value)}.{node.attr}"
    if isinstance(node, ast.Subscript):
        return _ast_name(node.value)
    if isinstance(node, ast.Call):
        return _ast_name(node.func)
    return "?"


def _ast_args(node) -> str:
    out = []
    for a in node.args.args:
        out.append(a.arg + (f": {ast.unparse(a.annotation)}" if a.annotation else ""))
    if node.args.vararg:
        out.append("*" + node.args.vararg.arg)
    if node.args.kwarg:
        out.append("**" + node.args.kwarg.arg)
    return ", ".join(out)


def analyze_source(src: str, rel: str) -> Dict[str, Any]:
    """
    Детерминированный разбор Python-модуля. Вынесено из инструмента, чтобы
    предварительный обход репозитория использовал ту же логику без вызова LLM.

    Импорты сохраняются в двух формах: «os.path» для ast.Import и
    «from dossier import X, Y» для ast.ImportFrom — по ним dossier строит граф.
    """
    tree = ast.parse(src)
    classes: List[Dict[str, Any]] = []
    functions: List[Dict[str, Any]] = []
    imports: List[str] = []
    constants: List[str] = []

    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            methods: List[Dict[str, Any]] = []
            fields: List[str] = []
            for n in node.body:
                if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    methods.append({
                        "name": n.name,
                        "line": n.lineno,
                        "async": isinstance(n, ast.AsyncFunctionDef),
                        "decorators": [_ast_name(d) for d in n.decorator_list],
                    })
                elif isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name):
                    fields.append(n.target.id)
                elif isinstance(n, ast.Assign):
                    fields += [t.id for t in n.targets if isinstance(t, ast.Name)]
            bases = [_ast_name(b) for b in node.bases]
            decorators = [_ast_name(d) for d in node.decorator_list]
            is_dataclass = any(d in DATACLASS_DECORATORS or d.endswith(".dataclass")
                               for d in decorators)
            is_enum = any(b.rsplit(".", 1)[-1] in ENUM_BASE_NAMES for b in bases)
            classes.append({
                "name": node.name,
                "bases": bases,
                "methods": methods,
                "method_names": [m["name"] for m in methods],
                "methods_count": len(methods),
                "fields": fields,
                "is_dataclass": is_dataclass,
                "is_enum": is_enum,
                "doc": (ast.get_docstring(node) or "")[:200],
                "line": node.lineno,
            })
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            functions.append({
                "name": node.name,
                "args": _ast_args(node),
                "returns": ast.unparse(node.returns) if node.returns else None,
                "async": isinstance(node, ast.AsyncFunctionDef),
                "doc": (ast.get_docstring(node) or "")[:200],
                "line": node.lineno,
            })
        elif isinstance(node, ast.Import):
            imports += [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            imports.append(f"from {node.module or ''} import "
                           + ", ".join(a.name for a in node.names))
        elif isinstance(node, ast.Assign):
            constants += [t.id for t in node.targets
                          if isinstance(t, ast.Name) and t.id.isupper()]

    return {
        "kind": "analyze_python", "path": rel,
        "loc": len(src.splitlines()),
        "doc": (ast.get_docstring(tree) or "")[:200].replace("\n", " "),
        "classes": classes, "functions": functions,
        "imports": imports, "constants": constants,
        "classes_count": len(classes),
        "functions_count": len(functions),
        "methods_total": sum(c["methods_count"] for c in classes),
    }


class AnalyzePythonTool(Tool):
    name = "analyze_python"
    description = ("AST-структура Python-файла: классы с методами, функции уровня "
                   "модуля, импорты. Args: path (str)")
    MAX_ITEMS = 20
    MAX_METHODS_SHOWN = 12

    async def execute(self, path: str) -> str:
        p = self._resolve(path)
        if not p.is_file():
            return f"❌ Файл не найден: {path}"
        if p.suffix != ".py":
            return f"❌ Не Python-файл: {path}"
        src = self._read(p)
        try:
            facts = analyze_source(src, self._rel(p))
        except SyntaxError as e:
            return f"❌ Синтаксическая ошибка {path}:{e.lineno}: {e.msg}"
        return attach_data(self._render(facts), facts)

    def _render(self, f: Dict[str, Any]) -> str:
        parts = [f"📄 {f['path']} ({f['loc']} строк)"]
        if f["doc"]:
            parts.append(f"Описание: {f['doc']}")
        parts.append(
            f"Состав: классов {f['classes_count']}; "
            f"функций уровня модуля {f['functions_count']}; "
            f"методов в классах {f['methods_total']}")
        parts.append(self._fmt("Классы", [self._class_line(c) for c in f["classes"]]))
        parts.append(self._fmt("Функции уровня модуля", [
            ("async " if fn["async"] else "") + f"{fn['name']}({fn['args']})"
            + (f" → {fn['returns']}" if fn["returns"] else "")
            for fn in f["functions"]]))
        parts.append(self._fmt("Импорты", f["imports"]))
        if f["constants"]:
            parts.append(self._fmt("Константы", f["constants"]))
        return "\n".join(parts)

    def _class_line(self, c: Dict[str, Any]) -> str:
        """
        Скобки вокруг условного выражения обязательны: без них '+' связывал
        сильнее, и методы терялись у классов с базовыми классами.
        """
        head = f"{c['name']}({', '.join(c['bases'])})" if c["bases"] else c["name"]
        marks = []
        if c["is_dataclass"]:
            marks.append("dataclass")
        if c["is_enum"]:
            marks.append("enum")
        if marks:
            head += " [" + ", ".join(marks) + "]"

        names = c["method_names"]
        if names:
            shown = ", ".join(names[:self.MAX_METHODS_SHOWN])
            tail = f" → методов {c['methods_count']}: {shown}"
            if len(names) > self.MAX_METHODS_SHOWN:
                tail += f", … ещё {len(names) - self.MAX_METHODS_SHOWN}"
            return head + tail
        if c["is_dataclass"] or c["is_enum"]:
            reason = "структура данных" if c["is_dataclass"] else "перечисление"
            flds = ", ".join(c["fields"][:10])
            return head + f" → методов нет ({reason})" + (f"; поля: {flds}" if flds else "")
        return head + " → методов нет"

    def _fmt(self, title: str, items: List[str]) -> str:
        if not items:
            return f"{title}: нет"
        lines = [f"{title} ({len(items)}):"]
        lines += [f"  • {i}" for i in items[:self.MAX_ITEMS]]
        if len(items) > self.MAX_ITEMS:
            lines.append(f"  ... и ещё {len(items) - self.MAX_ITEMS}")
        return "\n".join(lines)


# ── зависимости ──────────────────────────────────────────────

class DetectDependenciesTool(Tool):
    name = "detect_dependencies"
    description = ("Зависимости проекта (requirements/pyproject/setup/Pipfile). "
                   "Args: path (str, default '.')")
    MANIFESTS = ["requirements.txt", "requirements-dev.txt", "requirements_dev.txt",
                 "pyproject.toml", "setup.py", "setup.cfg", "Pipfile"]

    async def execute(self, path: str = ".") -> str:
        root = self._resolve(path)
        found = [root / m for m in self.MANIFESTS if (root / m).is_file()]
        if not found:
            return f"⚠️ Манифесты зависимостей не найдены в {path}"
        manifests, out = [], []
        for f in found:
            deps = self._parse(f)
            manifests.append({"file": f.name, "deps": deps})
            out.append(f"📄 **{f.name}** ({len(deps)}):")
            out += [f"  • {d}" for d in deps]
        return attach_data("\n".join(out), {"kind": "dependencies", "manifests": manifests})

    def _parse(self, f: Path) -> List[str]:
        try:
            content = self._read(f)
        except Exception:
            return []
        n = f.name.lower()
        if n.startswith("requirements"):
            return self._req(content)
        if n == "pyproject.toml":
            return self._pyproject(content)
        if n == "setup.py":
            m = re.search(r"install_requires\s*=\s*\[(.*?)\]", content, re.DOTALL)
            return [a or b for a, b in re.findall(r'"([^"]+)"|\'([^\']+)\'', m.group(1))] if m else []
        if n in ("setup.cfg", "pipfile"):
            section = "install_requires =" if n == "setup.cfg" else "[packages]"
            deps, inside = [], False
            for line in content.splitlines():
                s = line.strip()
                if s == section:
                    inside = True
                    continue
                if inside and (s.startswith("[") or (s and not line[:1].isspace())):
                    inside = False
                if inside and s and not s.startswith("#"):
                    deps.append(s)
            return deps
        return []

    @staticmethod
    def _req(content: str) -> List[str]:
        out = []
        for line in content.splitlines():
            s = line.strip()
            if not s or s.startswith(("#", "-")):
                continue
            out.append(s.split("#")[0].split(";")[0].strip())
        return [x for x in out if x]

    @staticmethod
    def _pyproject(content: str) -> List[str]:
        deps, inside, depth = [], False, 0
        for line in content.splitlines():
            s = line.strip()
            if re.match(r"^dependencies\s*=\s*\[", s):
                inside, depth = True, s.count("[") - s.count("]")
                deps += re.findall(r'"([^"]+)"', s)
                continue
            if inside:
                depth += s.count("[") - s.count("]")
                deps += re.findall(r'"([^"]+)"', s)
                if depth <= 0:
                    inside = False
        poetry = False
        for line in content.splitlines():
            s = line.strip()
            if s == "[tool.poetry.dependencies]":
                poetry = True
                continue
            if poetry and s.startswith("["):
                poetry = False
            if poetry and "=" in s and not s.startswith("#"):
                pkg, ver = s.split("=", 1)
                if pkg.strip().lower() != "python":
                    deps.append(pkg.strip() + ver.strip().strip('"\''))
        return deps


# ── общие помощники разбора AST ──────────────────────────────

DATA_SUFFIXES = {".yaml", ".yml", ".json", ".toml", ".ini", ".cfg", ".csv",
                 ".tsv", ".xml", ".md", ".txt", ".rst", ".env", ".conf", ".properties"}
SKIP_FILE_SUFFIXES = {".pyc", ".pyo", ".so", ".dll", ".exe", ".bin", ".png",
                      ".jpg", ".jpeg", ".gif", ".pdf", ".zip", ".gz", ".whl"}


def _walk_calls(tree: ast.AST):
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            yield node


def _call_name(node: ast.Call) -> str:
    f = node.func
    if isinstance(f, ast.Name):
        return f.id
    if isinstance(f, ast.Attribute):
        parts = [f.attr]
        cur = f.value
        while isinstance(cur, ast.Attribute):
            parts.append(cur.attr)
            cur = cur.value
        if isinstance(cur, ast.Name):
            parts.append(cur.id)
        return ".".join(reversed(parts))
    return ""


def _const_str(node: Optional[ast.AST]) -> Optional[str]:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    return None


def _kwarg(node: ast.Call, name: str) -> Optional[ast.AST]:
    for kw in node.keywords:
        if kw.arg == name:
            return kw.value
    return None


# ── интерфейсы, данные, среда ────────────────────────────────

class InspectInterfacesTool(Tool):
    """
    Точки входа и способ вызова. Признак primary здесь — резервный (якорный):
    окончательный ранг проставляет dossier по графу импортов при ингесте
    наблюдения. Владелец аргумента (path) пишется всегда — по нему таблицы
    группируют аргументы и различают одинаковые флаги разных парсеров.
    """
    name = "inspect_interfaces"
    description = ("Точки входа и способ вызова: блоки запуска, функции main, "
                   "аргументы командной строки, объявления в манифестах, Dockerfile. "
                   "Args: path (str, default '.')")

    async def execute(self, path: str = ".") -> str:
        root = self._resolve(path)
        entries: List[Dict[str, Any]] = []
        cli: List[Dict[str, Any]] = []
        manifests: List[Dict[str, Any]] = []
        containers: List[Dict[str, Any]] = []
        for f in sorted(root.rglob("*.py")):
            if is_excluded(f):
                continue
            rel = self._rel(f)
            try:
                tree = ast.parse(self._read(f))
            except (SyntaxError, UnicodeDecodeError, OSError):
                continue

            # Головы dotted-имён импортов — для резервного признака primary.
            module_imports: Set[str] = set()
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for a in node.names:
                        module_imports.add(a.name.split(".")[0])
                elif isinstance(node, ast.ImportFrom) and node.module:
                    module_imports.add(node.module.split(".")[0])
            imports_core = bool(module_imports & CORE_MODULES)

            for node in ast.walk(tree):
                if isinstance(node, ast.If) and self._is_main_guard(node.test):
                    called = [_call_name(c) for c in _walk_calls(node)]
                    entries.append({"path": rel, "line": node.lineno,
                                    "kind": "guard",
                                    "calls": [c for c in called if c][:6],
                                    "primary": imports_core})

            for node in tree.body:
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) \
                        and node.name in ("main", "cli", "run", "app"):
                    entries.append({"path": rel, "line": node.lineno,
                                    "kind": "function", "name": node.name,
                                    "async": isinstance(node, ast.AsyncFunctionDef),
                                    "primary": imports_core})

            cli += self._parse_cli(tree, rel)
        for name in ("pyproject.toml", "setup.py", "setup.cfg"):
            p = root / name
            if p.is_file():
                manifests += self._manifest_entries(self._read(p), name)
        for name in ("Dockerfile", "dockerfile", "Containerfile"):
            p = root / name
            if p.is_file():
                containers += self._docker(self._read(p), name)
        if not (entries or cli or manifests or containers):
            return attach_data("⚠️ Точки входа и способ вызова не обнаружены",
                               {"kind": "interfaces", "entries": [], "cli": [],
                                "manifests": [], "containers": []})

        out = ["ТОЧКИ ВХОДА И ВЫЗОВ:"]
        if entries:
            ordered = sorted(entries, key=self._rank)
            out.append(f"Точки входа ({len(ordered)}):")
            for e in ordered[:20]:
                mark = self._mark(e)
                if e["kind"] == "guard":
                    calls = ", ".join(e.get("calls", [])) or "—"
                    out.append(f"  • {e['path']}:{e['line']}{mark} — блок запуска; вызывает: {calls}")
                else:
                    pref = "async " if e.get("async") else ""
                    out.append(f"  • {e['path']}:{e['line']}{mark} — {pref}{e['name']}()")
            if len(ordered) > 20:
                out.append(f"  … и ещё {len(ordered) - 20}")
        if cli:
            ordered_cli = sorted(cli, key=self._rank)
            out.append(f"\nАргументы командной строки ({len(ordered_cli)}):")
            for a in ordered_cli[:40]:
                flags = ", ".join(a["flags"]) or "—"
                extra = []
                if a.get("default") is not None:
                    extra.append(f"по умолчанию: {a['default']}")
                if a.get("required"):
                    extra.append("обязательный")
                if a.get("help"):
                    extra.append(a["help"])
                tail = "; ".join(extra)
                out.append(f"  • [{a['path']}] {flags}" + (f" — {tail}" if tail else ""))
            if len(ordered_cli) > 40:
                out.append(f"  … и ещё {len(ordered_cli) - 40}")
        if manifests:
            out.append("\nОбъявления в манифестах:")
            for m in manifests:
                out.append(f"  • {m['file']}: {m['name']} = {m['target']}")
        if containers:
            out.append("\nКонтейнерный запуск:")
            for c in containers:
                out.append(f"  • {c['file']}: {c['directive']} {' '.join(c['value'])}")
        return attach_data("\n".join(out), {
            "kind": "interfaces", "entries": entries, "cli": cli,
            "manifests": manifests, "containers": containers})

    @staticmethod
    def _rank(rec: Dict[str, Any]) -> tuple:
        """Главная точка входа первой, вспомогательные утилиты — последними."""
        return (0 if rec.get("primary") else (2 if rec.get("utility") else 1),
                rec.get("path", ""), rec.get("line", 0))

    @staticmethod
    def _mark(rec: Dict[str, Any]) -> str:
        if rec.get("primary"):
            return " [ГЛАВНАЯ ТОЧКА ВХОДА]"
        if rec.get("utility"):
            return " [вспомогательная утилита]"
        return ""

    @staticmethod
    def _is_main_guard(test: ast.AST) -> bool:
        if not isinstance(test, ast.Compare) or not test.comparators:
            return False
        left_src = ast.unparse(test.left)
        right_src = ast.unparse(test.comparators[0])
        left_const = _const_str(test.left)
        right_const = _const_str(test.comparators[0])
        pairs = {(left_src, right_const), (right_src, left_const)}
        return ("__name__", "__main__") in pairs

    def _parse_cli(self, tree: ast.AST, rel: str) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        for call in _walk_calls(tree):
            fname = _call_name(call)
            if not fname.endswith("add_argument"):
                continue
            flags = [_const_str(a) for a in call.args]
            flags = [f for f in flags if f]
            if not flags:
                continue
            default_node = _kwarg(call, "default")
            default = None
            if isinstance(default_node, ast.Constant):
                default = repr(default_node.value)
            help_text = _const_str(_kwarg(call, "help")) or ""
            action = _const_str(_kwarg(call, "action")) or ""
            required_node = _kwarg(call, "required")
            required = isinstance(required_node, ast.Constant) and bool(required_node.value)
            out.append({"path": rel, "line": call.lineno, "flags": flags,
                        "default": default, "help": help_text[:160],
                        "action": action, "required": required})
        return out

    @staticmethod
    def _manifest_entries(content: str, filename: str) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        section = None
        for line in content.splitlines():
            s = line.strip()
            if s.startswith("[") and s.endswith("]"):
                section = s[1:-1]
                continue
            if section in ("project.scripts", "tool.poetry.scripts") and "=" in s:
                name, target = s.split("=", 1)
                out.append({"file": filename, "name": name.strip(),
                            "target": target.strip().strip('"\'')})
        for m in re.finditer(r"([\w.\-]+)\s*=\s*([\w.]+:[\w.]+)", content):
            if "console_scripts" in content or filename == "setup.cfg":
                out.append({"file": filename, "name": m.group(1), "target": m.group(2)})
        return out

    @staticmethod
    def _docker(content: str, filename: str) -> List[Dict[str, Any]]:
        out = []
        for line in content.splitlines():
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            parts = s.split(None, 1)
            if len(parts) == 2 and parts[0].upper() in ("ENTRYPOINT", "CMD", "FROM", "WORKDIR"):
                out.append({"file": filename, "directive": parts[0].upper(),
                            "value": [parts[1][:200]]})
        return out


class InspectDataIOTool(Tool):
    """
    Входные и выходные данные.

    Отбор операций — по имени файловой функции (READ_FUNCS / WRITE_FUNCS):
    операции в памяти (json.loads, ast.parse, argparse.parse_args) и вывод
    в консоль в перечень не входят, поэтому мусор вида '[bold]…' или
    'ExploreStatus.STEP_LIMIT' в таблицы не попадает.

    Цель очищается от переменных, разметки и шаблонов, но операция
    СОХРАНЯЕТСЯ: p.read_text(encoding=…) — реальная файловая операция, даже
    когда имя файла задано переменной и статически не разрешается. В таблице
    такая строка получает прочерк в колонке «Данные», но несёт формат,
    кодировку и место в коде. Отбрасывание таких записей лишало разделы
    о входных и выходных данных фактической базы.
    """
    name = "inspect_data_io"
    description = ("Входные и выходные данные: форматы, кодировки, пути, "
                   "шаблоны имён выходных файлов, операции чтения/записи. "
                   "Args: path (str, default '.')")
    # Только файловые операции. Убраны load / loads / dump / dumps / parse —
    # это работа со строками и объектами в памяти; убран write — он одинаково
    # обозначает запись в файл, в stdout и в сокет. Запись в журнал всё равно
    # учитывается: open(..., "a") проходит гейт и определяется как запись
    # по режиму. save добавлен: manifest.save / dossier.save / plan.save /
    # doc.save — реальные выходы изделия.
    READ_FUNCS = ("open", "read_text", "read_bytes", "safe_load",
                  "read_csv", "read_json", "read_excel")
    WRITE_FUNCS = ("write_text", "write_bytes", "save", "to_csv",
                   "to_json", "to_excel")

    async def execute(self, path: str = ".") -> str:
        root = self._resolve(path)
        reads: List[Dict[str, Any]] = []
        writes: List[Dict[str, Any]] = []
        encodings: Dict[str, int] = {}
        formats: Dict[str, int] = {}
        data_files: List[str] = []
        for f in sorted(root.rglob("*")):
            if not f.is_file() or is_excluded(f) or is_artifact(f):
                continue
            if f.suffix.lower() in DATA_SUFFIXES or f.name.startswith(".env"):
                data_files.append(self._rel(f))
        for f in sorted(root.rglob("*.py")):
            if is_excluded(f):
                continue
            rel = self._rel(f)
            try:
                tree = ast.parse(self._read(f))
            except (SyntaxError, UnicodeDecodeError, OSError):
                continue
            for call in _walk_calls(tree):
                fname = _call_name(call)
                short = fname.rsplit(".", 1)[-1]
                # Гейт по имени функции: только файловые операции.
                if short not in self.READ_FUNCS and short not in self.WRITE_FUNCS:
                    continue
                target = self._target_hint(call)
                enc = _const_str(_kwarg(call, "encoding"))
                if enc:
                    encodings[enc] = encodings.get(enc, 0) + 1
                fmt = self._format_hint(fname, target)
                if fmt is None:
                    fmt = self._payload_format(call)
                if fmt:
                    formats[fmt] = formats.get(fmt, 0) + 1
                mode = _const_str(call.args[1]) if len(call.args) > 1 else None
                if mode is None:
                    mode = _const_str(_kwarg(call, "mode"))
                if mode:
                    is_write = any(m in mode for m in "waxWAX+")
                else:
                    is_write = short in self.WRITE_FUNCS
                # Цель очищается, но операция сохраняется: имя файла может
                # быть задано переменной и статически не разрешаться.
                if target is not None and not _meaningful_io_target(target):
                    target = ""
                entry = {"path": rel, "line": call.lineno, "call": fname,
                         "target": (target or "")[:160],
                         "encoding": (enc or "")[:32],
                         "format": (fmt or "")[:16]}
                if is_write:
                    writes.append(entry)
                else:
                    reads.append(entry)
        out = ["ВХОДНЫЕ И ВЫХОДНЫЕ ДАННЫЕ:"]
        if data_files:
            out.append(f"Файлы данных в репозитории ({len(data_files)}):")
            for p in data_files[:40]:
                out.append(f"  • {p}")
            if len(data_files) > 40:
                out.append(f"  … и ещё {len(data_files) - 40}")
        if formats:
            out.append("\nФорматы в файловых операциях:")
            for k, v in sorted(formats.items(), key=lambda x: -x[1])[:12]:
                out.append(f"  • {k} ({v})")
        if encodings:
            out.append("\nКодировки:")
            for k, v in sorted(encodings.items(), key=lambda x: -x[1])[:8]:
                out.append(f"  • {k} ({v})")
        if reads:
            out.append(f"\nОперации чтения ({len(reads)}):")
            for r in reads[:20]:
                tgt = f" → {r['target']}" if r["target"] else ""
                enc = f" [{r['encoding']}]" if r["encoding"] else ""
                out.append(f"  • {r['path']}:{r['line']} {r['call']}{tgt}{enc}")
            if len(reads) > 20:
                out.append(f"  … и ещё {len(reads) - 20}")
        if writes:
            out.append(f"\nОперации записи ({len(writes)}):")
            for w in writes[:20]:
                tgt = f" → {w['target']}" if w["target"] else ""
                enc = f" [{w['encoding']}]" if w["encoding"] else ""
                out.append(f"  • {w['path']}:{w['line']} {w['call']}{tgt}{enc}")
            if len(writes) > 20:
                out.append(f"  … и ещё {len(writes) - 20}")
        return attach_data("\n".join(out), {
            "kind": "dataflow", "reads": reads, "writes": writes,
            "encodings": encodings, "formats": formats, "data_files": data_files})

    @staticmethod
    def _expr_path(node: Optional[ast.AST]) -> Optional[str]:
        """Путь из выражения: литерал, f-строка, конкатенация, Path(...), join(...)."""
        if node is None:
            return None
        s = _const_str(node)
        if s:
            return s[:160]
        if isinstance(node, ast.JoinedStr):
            parts = [str(v.value) if isinstance(v, ast.Constant) else "{…}"
                     for v in node.values]
            return "".join(parts)[:160]
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Div)):
            left = InspectDataIOTool._expr_path(node.left) or "{…}"
            right = InspectDataIOTool._expr_path(node.right) or "{…}"
            sep = "/" if isinstance(node.op, ast.Div) else ""
            return f"{left}{sep}{right}"[:160]
        if isinstance(node, ast.Call):
            name = _call_name(node)
            short = name.rsplit(".", 1)[-1]
            if short in ("Path", "PurePath", "PosixPath", "WindowsPath") and node.args:
                return InspectDataIOTool._expr_path(node.args[0])
            if name in ("os.path.join", "path.join", "posixpath.join") and node.args:
                parts = [InspectDataIOTool._expr_path(a) or "{…}" for a in node.args]
                return "/".join(parts)[:160]
            if short == "open" and node.args:
                return InspectDataIOTool._expr_path(node.args[0])
            return None
        if isinstance(node, ast.Attribute):
            return ast.unparse(node)[:160]
        return None

    @staticmethod
    def _target_hint(call: ast.Call) -> Optional[str]:
        """У Path("...").write_text(...) путь в приёмнике, поэтому он проверяется первым."""
        f = call.func
        if isinstance(f, ast.Attribute):
            recv = InspectDataIOTool._expr_path(f.value)
            if recv:
                return recv
        if call.args:
            return InspectDataIOTool._expr_path(call.args[0])
        return None

    @staticmethod
    def _format_hint(fname: str, target: Optional[str]) -> Optional[str]:
        low = fname.lower()
        for key, fmt in (("yaml", "YAML"), ("json", "JSON"), ("toml", "TOML"),
                         ("csv", "CSV"), ("excel", "XLSX"), ("xml", "XML")):
            if key in low:
                return fmt
        if target:
            suffix = Path(target.split("{")[0]).suffix.lower()
            mapping = {".yaml": "YAML", ".yml": "YAML", ".json": "JSON",
                       ".jsonl": "JSON", ".toml": "TOML", ".csv": "CSV",
                       ".tsv": "TSV", ".xml": "XML", ".md": "Markdown",
                       ".txt": "текст", ".rst": "reStructuredText",
                       ".docx": "DOCX", ".log": "журнал",
                       ".ini": "INI", ".cfg": "INI", ".env": "переменные окружения"}
            if suffix in mapping:
                return mapping[suffix]
        return None

    @staticmethod
    def _payload_format(call: ast.Call) -> Optional[str]:
        """
        Формат по содержимому записи: path.write_text(json.dumps(...)) → JSON.
        Имя файла часто задано переменной, а формат виден в сериализаторе.
        """
        for node in list(call.args) + [kw.value for kw in call.keywords]:
            for sub in ast.walk(node):
                if isinstance(sub, ast.Call):
                    name = _call_name(sub).lower()
                    for key, fmt in (("json.dump", "JSON"),
                                     ("yaml.safe_dump", "YAML"),
                                     ("yaml.dump", "YAML")):
                        if key in name:
                            return fmt
        return None


class InspectEnvironmentTool(Tool):
    name = "inspect_environment"
    description = ("Требования к среде исполнения и внешние взаимодействия: "
                   "версия Python, ОС, контейнер, сетевые службы, запуск процессов. "
                   "Args: path (str, default '.')")

    async def execute(self, path: str = ".") -> str:
        root = self._resolve(path)
        python_req: List[str] = []
        platforms: List[str] = []
        containers: List[str] = []
        network: List[Dict[str, Any]] = []
        processes: List[Dict[str, Any]] = []
        env_vars: List[str] = []
        for name in ("pyproject.toml", "setup.py", "setup.cfg", "Pipfile"):
            p = root / name
            if not p.is_file():
                continue
            content = self._read(p)
            for m in re.finditer(r"requires-python\s*=\s*[\"']([^\"']+)[\"']", content):
                python_req.append(f"{name}: {m.group(1)}")
            for m in re.finditer(r"python_requires\s*=\s*[\"']([^\"']+)[\"']", content):
                python_req.append(f"{name}: {m.group(1)}")
            for m in re.finditer(r"Programming Language :: Python :: ([\d.]+)", content):
                python_req.append(f"{name}: Python {m.group(1)}")
            for m in re.finditer(r"Operating System :: ([^\n\"']+)", content):
                platforms.append(f"{name}: {m.group(1).strip()}")
        for name in ("Dockerfile", "dockerfile", "Containerfile"):
            p = root / name
            if p.is_file():
                for line in self._read(p).splitlines():
                    s = line.strip()
                    if s.upper().startswith("FROM "):
                        containers.append(f"{name}: {s[5:].strip()[:120]}")
        for f in sorted(root.rglob("*.py")):
            if is_excluded(f):
                continue
            rel = self._rel(f)
            try:
                src = self._read(f)
                tree = ast.parse(src)
            except (SyntaxError, UnicodeDecodeError, OSError):
                continue
            for call in _walk_calls(tree):
                fname = _call_name(call)
                low = fname.lower()
                # Якорь на начало dotted-имени: HTTPX_BOILERPLATE_RX.sub не сеть.
                if _classify_net(fname) == "call":
                    url = _const_str(call.args[0]) if call.args else None
                    if url is None:
                        url = _const_str(_kwarg(call, "url"))
                    network.append({"path": rel, "line": call.lineno,
                                    "call": fname, "url": (url or "")[:160]})
                if any(k in low for k in ("subprocess.", "os.system", "os.exec",
                                          "os.spawn", "pty.")):
                    cmd = _const_str(call.args[0]) if call.args else None
                    processes.append({"path": rel, "line": call.lineno,
                                      "call": fname, "cmd": (cmd or "")[:160]})
            for m in re.finditer(r"os\.environ(?:\.get)?\(\s*[\"']([^\"']+)[\"']", src):
                if m.group(1) not in env_vars:
                    env_vars.append(m.group(1))
            for m in re.finditer(r"os\.getenv\(\s*[\"']([^\"']+)[\"']", src):
                if m.group(1) not in env_vars:
                    env_vars.append(m.group(1))
        if not (python_req or platforms or containers or network or processes or env_vars):
            return attach_data("⚠️ Сведения о среде исполнения не обнаружены",
                               {"kind": "environment", "python": [], "platforms": [],
                                "containers": [], "network": [], "processes": [],
                                "env_vars": []})
        out = ["СРЕДА ИСПОЛНЕНИЯ И ВНЕШНИЕ СВЯЗИ:"]
        if python_req:
            out.append("Требования к версии Python:")
            out += [f"  • {r}" for r in python_req]
        if platforms:
            out.append("Заявленные операционные системы:")
            out += [f"  • {p}" for p in platforms]
        if containers:
            out.append("Базовые образы контейнеров:")
            out += [f"  • {c}" for c in containers]
        if network:
            out.append(f"\nСетевые обращения ({len(network)}):")
            for n in network[:20]:
                url = f" → {n['url']}" if n["url"] else ""
                out.append(f"  • {n['path']}:{n['line']} {n['call']}{url}")
            if len(network) > 20:
                out.append(f"  … и ещё {len(network) - 20}")
        if processes:
            out.append(f"\nЗапуск сторонних процессов ({len(processes)}):")
            for p in processes[:15]:
                cmd = f" → {p['cmd']}" if p["cmd"] else ""
                out.append(f"  • {p['path']}:{p['line']} {p['call']}{cmd}")
        if env_vars:
            out.append("\nИспользуемые переменные окружения (имена):")
            out += [f"  • {v}" for v in env_vars[:20]]
        return attach_data("\n".join(out), {
            "kind": "environment", "python": python_req, "platforms": platforms,
            "containers": containers, "network": network, "processes": processes,
            "env_vars": env_vars})


# ── проектная документация как источник фактов ───────────────

DOC_PATTERNS = ("*.md", "*.markdown", "*.rst", "*.txt")
DOC_PRIORITY_NAMES = ("readme", "описание", "руководство", "применени",
                      "требован", "архитектур", "install", "deployment",
                      "разверт", "эксплуатац", "specification", "тз", "design")
# '.docs' сюда НЕ входит: каталог исключён оператором (см. SKIP_DIRS).
DOC_ROOT_DIRS = ("docs", "doc", "documentation", "design")
DOC_MAX_CHARS_PER_FILE = 6000
DOC_MAX_FILES = 25
DOC_MAX_REQUIREMENTS = 60

# Категории требований — по ключевым словам, без окон вокруг них: окно
# [^.。\n]* рвало версии (Ubuntu 22.04), имена файлов (config.yaml) и URL
# на любую точку. Границы предложения определяются в _requirements().
REQUIREMENT_PATTERNS = (
    ("cpu", re.compile(
        r"\b(\d+\s*(?:ядер|ядра|core|cores|vCPU|CPU|поток(?:ов|а)?)|"
        r"AVX[-\s]?\d*|процессор\w*)", re.IGNORECASE)),
    ("memory", re.compile(
        r"\b(\d+\s*(?:ГБ|GB|GiB|TB|ТБ)|RAM|ОЗУ|оперативн\w+ памят\w+)",
        re.IGNORECASE)),
    ("disk", re.compile(
        r"\b(диск\w*|SSD|NVMe|HDD|\d+\s*(?:МБ|MB|ГБ|GB|ТБ|TB)\s*"
        r"(?:дисков\w*|места|storage)|рабоч\w+ каталог\w*)",
        re.IGNORECASE)),
    ("os", re.compile(
        r"\b(Astra\s*Linux|Ubuntu\s*[\d.]*|Debian\s*[\d.]*|"
        r"RHEL\s*[\d.]*|CentOS\s*[\d.]*|Alt\s*Linux|"
        r"Windows\s*(?:Server)?\s*[\d.]*|МСВС|RedOS|РЕД\s*ОС|macOS)",
        re.IGNORECASE)),
    ("security", re.compile(
        r"(мандатн\w+ разграничен\w+|МРД|PARSEC|SELinux|AppArmor|"
        r"мандатн\w+ доступ\w*|pdp-exec|уровн\w+ конфиденциальност\w*)",
        re.IGNORECASE)),
    ("container", re.compile(
        r"\b(Docker|Podman|containerd|Kubernetes|k8s|контейнер\w*)",
        re.IGNORECASE)),
    ("network", re.compile(
        r"(порт\w*\s*[:№]?\s*\d{2,5}|\b\d{2,5}\s*(?:/tcp|/udp)|"
        r"localhost:\d+|https?://[^\s)]+)", re.IGNORECASE)),
    ("python", re.compile(r"\bPython\s*3[.\d]*", re.IGNORECASE)),
    ("integration", re.compile(
        r"\b(Apache\s*NiFi|NiFi|Kafka|RabbitMQ|Redis|PostgreSQL|"
        r"ClickHouse|MinIO|S3|REST\s*API|gRPC|task_id)",
        re.IGNORECASE)),
)
# Одно предложение — одна лучшая категория. disk приоритетнее memory,
# чтобы «~50 МБ для зависимостей» не попадало в «Оперативная память».
REQUIREMENT_PRIORITY = ("cpu", "disk", "memory", "os", "security",
                        "container", "network", "python", "integration")

# Сетевой детектор: regex-методы (.sub/.match/.search/.compile/...) и настройки
# (Timeout/Limits) — не сетевые обращения, хотя в их имени встречается httpx.
_REGEX_METHODS = {"sub", "subn", "match", "search", "fullmatch",
                  "findall", "finditer", "split", "compile", "escape"}
_NET_CLIENT = re.compile(r"^(?:httpx|requests|aiohttp|urllib3|httpcore)\.", re.I)
_NET_SETTINGS = {"timeout", "limits", "proxy", "transport", "auth"}


def _classify_net(dotted: str) -> Optional[str]:
    """Возвращает "call" | "settings" | None."""
    if not _NET_CLIENT.match(dotted or ""):
        return None
    tail = dotted.rsplit(".", 1)[-1]
    if tail in _REGEX_METHODS:
        return None
    return "settings" if tail.lower() in _NET_SETTINGS else "call"


# ── Фильтр целей операций ввода-вывода ───────────────────────
#
# Цель должна выглядеть как файл или путь. Отбрасываются:
#   - пустые и чисто пунктуационные строки;
#   - сообщения консоли и rich-разметка ([bold]…[/bold]);
#   - шаблоны с плейсхолдерами форматирования ({…});
#   - регулярные выражения;
#   - переменные и цепочки атрибутов (dossier.modules, self.log_file);
#   - произвольный текст без признаков пути.
# Порядок проверок важен: путь и расширение проверяются ДО цепочки
# идентификаторов, иначе «config.yaml» был бы принят за атрибут.
#
# Отброшенная цель НЕ удаляет операцию: вызов прошёл гейт по имени функции,
# значит это файловая операция; в таблице цель показывается прочерком.
_IO_JUNK = re.compile(r"^[\W_]+$")
_IO_IDENT_CHAIN = re.compile(r"^[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*$")
_IO_MARKUP = re.compile(r"\[/?[a-zA-Z][a-zA-Z0-9 _#=:,.]*\]")
_IO_PLACEHOLDER = re.compile(r"\{[^{}]*\}")
_IO_REGEXY = re.compile(r"[$^]|\(\?|\[\^")
_IO_FILE_EXT = re.compile(
    r"\.(yaml|yml|json|jsonl|toml|ini|cfg|conf|properties|env|md|markdown|"
    r"rst|txt|py|pyc|pyo|docx|doc|pdf|csv|tsv|xml|html|htm|log|lock|svg|"
    r"png|jpg|jpeg|gif|whl|gz|zip|"
    r"pth|pt|joblib|pkl|pickle|onnx)$", re.IGNORECASE)


def _meaningful_io_target(t: str) -> bool:
    """Цель операции ввода-вывода должна выглядеть как файл или путь."""
    t = (t or "").strip()
    if not t or _IO_JUNK.match(t):
        return False
    # Путь с разделителем — файловая цель.
    if "/" in t or "\\" in t:
        return True
    if _IO_MARKUP.search(t):
        return False
    if _IO_PLACEHOLDER.search(t):
        return False
    if _IO_REGEXY.search(t):
        return False
    # Имя файла с известным расширением — раньше цепочки идентификаторов.
    if _IO_FILE_EXT.search(t):
        return True
    # Цепочка идентификаторов без расширения — переменная или атрибут.
    if _IO_IDENT_CHAIN.match(t):
        return False
    return False


class ReadDocsTool(Tool):
    name = "read_docs"
    description = ("Читает проектную документацию (.md/.rst/.txt, README, docs/) как "
                   "источник фактов: заголовки разделов и утверждения о требованиях "
                   "(ядра CPU, память, диски, ОС, МРД, контейнеры, порты, интеграции). "
                   "Вызывай ОДИН РАЗ без паттерна. Повторные вызовы блокируются.")
    MAX_HEADINGS = 40

    def __init__(self):
        super().__init__()
        # Защита от зацикливания: флаг «документация уже искалась».
        self._search_done: bool = False
        self._cached_result: Optional[str] = None

    def _doc_candidate(self, f: Path) -> bool:
        """
        Документацией считаются файлы корня и каталогов документации.
        Инструкции модели (prompts/), тесты и примеры исключаются, как и
        собственные выводы конвейера, служебные заметки и каталог .docs.
        """
        if not f.is_file() or is_excluded(f) or is_artifact(f):
            return False
        if f.name.lower() in DOC_SKIP_FILES:
            return False
        rel_parts = Path(self._rel(f)).parts
        if any(part in DOC_SKIP_DIRS or part in SKIP_DIRS for part in rel_parts[:-1]):
            return False
        if len(rel_parts) == 1:
            return True
        return any(part in DOC_ROOT_DIRS for part in rel_parts[:-1])

    async def execute(self, path: str = ".", pattern: str = "") -> str:
        if self._search_done:
            if self._cached_result is not None:
                return (self._cached_result +
                        "\n\n[Это кэшированный результат первого вызова read_docs. "
                        "Документация уже найдена и сохранена в досье. "
                        "Повторные поиски с другими паттернами бесполезны. "
                        "Переходи к чтению кода или вызывай finish.]")
            return ("⚠ read_docs уже вызывался и документация не была найдена. "
                    "Повторные поиски бесполезны — в репозитории нет проектной "
                    "документации (.md/.rst/.txt в корне и docs/). "
                    "Используй собранные факты из других инструментов или вызывай finish.")

        root = self._resolve(path)
        if not root.exists():
            self._search_done = True
            return f"❌ Путь не найден: {path}"
        candidates: List[Path] = []
        seen: Set[str] = set()
        for pat in DOC_PATTERNS:
            for f in sorted(root.rglob(pat)):
                if not self._doc_candidate(f):
                    continue
                rel = self._rel(f)
                if rel in seen:
                    continue
                if pattern and pattern.lower() not in rel.lower():
                    continue
                seen.add(rel)
                candidates.append(f)
        if not candidates:
            self._search_done = True
            result = attach_data(
                "⚠️ Проектная документация не найдена (.md/.rst/.txt в корне и docs/). "
                "Требования к техническим средствам и условиям применения "
                "из кода невыводимы.",
                {"kind": "documentation", "files": [], "requirements": [],
                 "total_candidates": 0})
            return result

        def rank(p: Path) -> tuple:
            low = p.name.lower()
            named = 0 if any(h in low for h in DOC_PRIORITY_NAMES) else 1
            depth = len(Path(self._rel(p)).parts)
            try:
                size = p.stat().st_size
            except OSError:
                size = 0
            return (named, depth, -size)

        candidates.sort(key=rank)
        files: List[Dict[str, Any]] = []
        requirements: List[Dict[str, Any]] = []
        for f in candidates[:DOC_MAX_FILES]:
            info = self._inspect(f)
            if info is None:
                continue
            requirements.extend(info.pop("_reqs", []))
            files.append(info)
        requirements = requirements[:DOC_MAX_REQUIREMENTS]

        out = [f"ПРОЕКТНАЯ ДОКУМЕНТАЦИЯ ({len(files)} из {len(candidates)} файлов):"]
        for info in files:
            out.append(f"\n{info['path']} — {info['lines']} строк, "
                       f"разделов: {len(info['headings'])}")
            for h in info["headings"][:12]:
                out.append(f"  {'  ' * (h['level'] - 1)}{'#' * h['level']} {h['title']}")
            if len(info["headings"]) > 12:
                out.append(f"  … и ещё {len(info['headings']) - 12} разделов")
            if info["excerpt"]:
                out.append(f"  Фрагмент: {info['excerpt'][:400]}")
        if requirements:
            out.append(f"\nУТВЕРЖДЕНИЯ О ТРЕБОВАНИЯХ ({len(requirements)}):")
            by_cat: Dict[str, List[Dict[str, Any]]] = {}
            for r in requirements:
                by_cat.setdefault(r["category"], []).append(r)
            labels = {"cpu": "Процессор", "memory": "Память", "disk": "Диски",
                      "os": "Операционная система", "security": "Защита информации",
                      "container": "Контейнеризация", "network": "Сеть и адреса",
                      "python": "Версия Python", "integration": "Интеграции"}
            for cat, items in by_cat.items():
                out.append(f"  {labels.get(cat, cat)}:")
                for r in items[:8]:
                    out.append(f"    • {r['path']}:{r['line']} — {r['text']}")
                if len(items) > 8:
                    out.append(f"    … и ещё {len(items) - 8}")
        else:
            out.append("\n⚠️ Явных утверждений о требованиях не извлечено — "
                       "читать документы целиком через read_file.")
        out.append("\nПравило: требования к техническим средствам и условия применения "
                   "брать из документации; код использовать для проверки реализации.")

        result = attach_data("\n".join(out), {
            "kind": "documentation", "files": files,
            "requirements": requirements,
            "total_candidates": len(candidates)})

        self._search_done = True
        self._cached_result = result
        return result

    def _inspect(self, f: Path) -> Optional[Dict[str, Any]]:
        try:
            raw = self._read(f)
        except OSError:
            return None
        if not raw.strip():
            return None
        rel = self._rel(f)
        lines = raw.splitlines()
        return {
            "path": rel, "lines": len(lines), "chars": len(raw),
            "headings": self._headings(lines)[:self.MAX_HEADINGS],
            "excerpt": self._first_paragraph(lines)[:DOC_MAX_CHARS_PER_FILE],
            "_reqs": self._requirements(lines, rel),
        }

    @staticmethod
    def _headings(lines: List[str]) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        in_fence = False
        for i, line in enumerate(lines, 1):
            s = line.strip()
            if s.startswith("```") or s.startswith("~~~"):
                in_fence = not in_fence
                continue
            if in_fence:
                continue
            m = re.match(r"^(#{1,6})\s+(.+)$", s)
            if m:
                out.append({"level": len(m.group(1)), "title": m.group(2)[:160],
                            "line": i})
                continue
            # Заголовок подчёркиванием (setext / reStructuredText)
            if s and i < len(lines):
                nxt = lines[i].strip()
                if nxt and re.fullmatch(r"[=\-~^\"']{3,}", nxt):
                    out.append({"level": 1 if nxt.startswith("=") else 2,
                                "title": s[:160], "line": i})
        return out

    @staticmethod
    def _first_paragraph(lines: List[str]) -> str:
        buf: List[str] = []
        in_fence = False
        for line in lines:
            s = line.strip()
            if s.startswith("```") or s.startswith("~~~"):
                in_fence = not in_fence
                continue
            if in_fence:
                continue
            if not s or s.startswith("#") or s.startswith("|"):
                if buf:
                    break
                continue
            buf.append(s)
            if sum(len(x) for x in buf) > 1200:
                break
        return " ".join(buf)

    # Извлечение требований:
    #   1. Пропуск блоков кода, заголовков и таблиц.
    #   2. Чистка markdown-акцентов, маркеров списков и внешних черт таблицы.
    #   3. Разбиение на предложения по РЕАЛЬНОЙ границе (точка/!/? + пробел):
    #      точки в версиях (22.04) и именах файлов (config.yaml) не режут.
    #   4. Одна лучшая категория по REQUIREMENT_PRIORITY.
    #   5. Фильтр длины и дедупликация.

    _REQ_BOLD = re.compile(r"\*{1,3}|`+")
    _REQ_LIST = re.compile(r"^\s*(?:[-*•+]|\d+[.)])\s+")
    _REQ_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+|(?<=\s)\n")
    _REQ_MIN_LEN = 8
    _REQ_MAX_LEN = 240

    @classmethod
    def _clean_req_text(cls, s: str) -> str:
        s = cls._REQ_BOLD.sub("", s)
        s = cls._REQ_LIST.sub("", s)
        s = s.strip("| \t")
        return re.sub(r"\s+", " ", s).strip()

    @staticmethod
    def _req_category(sentence: str) -> Optional[str]:
        hits = {cat for cat, rx in REQUIREMENT_PATTERNS if rx.search(sentence)}
        if not hits:
            return None
        for cat in REQUIREMENT_PRIORITY:
            if cat in hits:
                return cat
        return None

    @classmethod
    def _requirements(cls, lines: List[str], rel: str) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        seen: Set[str] = set()
        in_fence = False
        for i, line in enumerate(lines, 1):
            s = line.strip()
            if s.startswith("```") or s.startswith("~~~"):
                in_fence = not in_fence
                continue
            if in_fence or not s or s.startswith("#") or s.startswith("|"):
                continue
            cleaned = cls._clean_req_text(s)
            if not cleaned:
                continue
            for sent in cls._REQ_SENT_SPLIT.split(cleaned):
                sent = sent.strip(" \t-*•|:#")
                if len(sent) < cls._REQ_MIN_LEN or len(sent) > cls._REQ_MAX_LEN:
                    continue
                cat = cls._req_category(sent)
                if not cat:
                    continue
                key = f"{cat}:{sent.lower()}"
                if key in seen:
                    continue
                seen.add(key)
                out.append({"category": cat, "path": rel, "line": i, "text": sent})
        return out


# ── структура файлов данных ──────────────────────────────────

DATA_FILE_PATTERNS = ("*.yaml", "*.yml", "*.json", "*.toml", "*.ini", "*.cfg",
                      "*.conf", "*.properties", ".env", ".env.*", "*.env")
MAX_DEPTH = 6
MAX_ROWS_PER_FILE = 400
ROWS_SHOWN = 40
SCALAR_LIST_LIMIT = 8
VALUE_STR_LIMIT = 120
# Бюджет человекочитаемой части: указатель всех файлов идёт первым,
# подробности — пока хватает места. Полный перечень остаётся в JSON досье.
DATAFILES_HUMAN_MAX_CHARS = 12000


def _type_name(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "логический"
    if isinstance(value, int):
        return "целое"
    if isinstance(value, float):
        return "дробное"
    if isinstance(value, str):
        return "строка"
    if isinstance(value, list):
        return "список"
    if isinstance(value, dict):
        return "раздел"
    return type(value).__name__


def _scalar_list(values: List[Any]) -> Optional[str]:
    """
    Короткий список скаляров показывается перечислением: свёртка '<N элем.>'
    скрывала required_roles и needs, без которых раздел о настройке системы
    не может быть содержательным.
    """
    if len(values) > SCALAR_LIST_LIMIT:
        return None
    if any(isinstance(v, (dict, list)) for v in values):
        return None
    parts = []
    for v in values:
        if isinstance(v, bool):
            parts.append("true" if v else "false")
        elif v is None:
            parts.append("null")
        else:
            parts.append(str(v))
    return "[" + ", ".join(parts) + "]"


def _format_value(value: Any) -> str:
    """Значение показывается как есть, без маскировки по имени параметра."""
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return str(value)
    if isinstance(value, str):
        v = value.strip()
        if not v:
            return '""'
        if len(v) > VALUE_STR_LIMIT:
            v = v[:VALUE_STR_LIMIT - 1] + "…"
        return v
    if isinstance(value, list):
        inline = _scalar_list(value)
        return inline if inline is not None else f"<{len(value)} элем.>"
    if isinstance(value, dict):
        return f"<{len(value)} ключей>"
    return str(type(value).__name__)


class InspectDataFilesTool(Tool):
    """
    Структура файлов данных.

    Наблюдение строится в два слоя: сначала компактный указатель ВСЕХ файлов
    (путь, формат, число параметров), затем подробности по файлам, пока
    хватает бюджета. Прежний порядок начинался с 40 строк первого файла:
    при 52 файлах наблюдение вырастало до 97K символов, а окно агента — 4K,
    и списка остальных файлов агент не видел вовсе. JSON досье при этом
    всегда полный.
    """
    name = "inspect_data_files"
    description = ("Структура файлов данных (YAML, JSON, TOML, INI, .env): "
                   "путь параметра, тип, значение, назначение из комментария. "
                   "Значения показываются полностью. Args: path (str, default '.')")

    def _masked(self, key: str) -> bool:
        """Точное совпадение последнего сегмента с перечнем из конфигурации."""
        if not self._mask_keys:
            return False
        return key.rsplit(".", 1)[-1].lower() in self._mask_keys

    def _row(self, key: str, type_name: str, value: Any, desc: str,
             line: Optional[int]) -> Dict[str, Any]:
        masked = self._masked(key)
        return {"key": key, "type": type_name,
                "value": "[СКРЫТО]" if masked else _format_value(value),
                "desc": desc, "masked": masked, "line": line or 0}

    async def execute(self, path: str = ".") -> str:
        root = self._resolve(path)
        files: List[Dict[str, Any]] = []
        seen: Set[str] = set()
        for pattern in DATA_FILE_PATTERNS:
            for f in sorted(root.rglob(pattern)):
                if not f.is_file() or is_excluded(f) or is_artifact(f):
                    continue
                rel = self._rel(f)
                if rel in seen:
                    continue
                seen.add(rel)
                info = self._inspect(f, rel)
                if info:
                    files.append(info)
        if not files:
            return attach_data("⚠️ Файлы данных с разбираемой структурой не найдены",
                               {"kind": "datafiles", "files": []})

        out = [f"СТРУКТУРА ФАЙЛОВ ДАННЫХ ({len(files)}):"]
        for info in files:
            out.append(f"- {info['path']} — {info['format']}, "
                       f"параметров {info['total_rows']}")
        used = sum(len(x) + 1 for x in out)

        detailed = 0
        for info in files:
            if used >= DATAFILES_HUMAN_MAX_CHARS:
                break
            block = [f"\n{info['path']} — {info['format']}, "
                     f"параметров: {info['total_rows']}"]
            if info.get("error"):
                block.append(f"  ⚠ разбор: {info['error']}")
            for r in info["rows"][:ROWS_SHOWN]:
                val = f" = {r['value']}" if r["value"] else ""
                desc = f" — {r['desc']}" if r["desc"] else ""
                block.append(f"  • {r['key']} ({r['type']}){val}{desc}")
            if info["total_rows"] > ROWS_SHOWN:
                block.append(f"  … и ещё {info['total_rows'] - ROWS_SHOWN} параметров "
                             f"(полный перечень в досье)")
            out += block
            used += sum(len(x) + 1 for x in block)
            detailed += 1
        if detailed < len(files):
            out.append(f"\nПодробности показаны по {detailed} из {len(files)} файлов; "
                       f"полные параметры всех файлов — в приложенном JSON досье.")
        return attach_data("\n".join(out), {"kind": "datafiles", "files": files})

    # ── разбор одного файла ──────────────────────────────────

    def _inspect(self, f: Path, rel: str) -> Optional[Dict[str, Any]]:
        name = f.name.lower()
        is_env = name.startswith(".env") or name.endswith(".env")
        suffix = f.suffix.lower()
        try:
            raw = self._read(f)
        except OSError as e:
            return {"path": rel, "format": "неизвестно", "rows": [],
                    "total_rows": 0, "error": str(e)[:120]}
        comments = self._line_comments(raw)
        rows: List[Dict[str, Any]] = []
        error = ""
        if is_env:
            fmt = "переменные окружения"
            rows = self._parse_env(raw, comments)
        elif suffix in (".yaml", ".yml"):
            fmt = "YAML"
            rows, error = self._parse_yaml(raw, comments)
        elif suffix == ".json":
            fmt = "JSON"
            rows, error = self._parse_json(raw)
        elif suffix == ".toml":
            fmt = "TOML"
            rows, error = self._parse_toml(raw, comments)
        elif suffix in (".ini", ".cfg", ".conf", ".properties"):
            fmt = "INI"
            rows, error = self._parse_ini(raw, comments)
        else:
            return None
        return {"path": rel, "format": fmt, "rows": rows[:MAX_ROWS_PER_FILE],
                "total_rows": len(rows), "error": error}

    @staticmethod
    def _line_comments(raw: str) -> Dict[int, str]:
        """Комментарии по номерам строк (для описаний параметров)."""
        out: Dict[int, str] = {}
        for i, line in enumerate(raw.splitlines(), 1):
            s = line.strip()
            if s.startswith("#") or s.startswith(";"):
                out[i] = s.lstrip("#; ").strip()[:200]
            elif "#" in line:
                tail = line.split("#", 1)[1].strip()
                if tail and not tail.startswith("!"):
                    out[i] = tail[:200]
        return out

    def _desc_for(self, comments: Dict[int, str], line: Optional[int]) -> str:
        if not line:
            return ""
        if line in comments:
            return comments[line]
        return comments.get(line - 1, "")

    # ── форматы ──────────────────────────────────────────────

    def _parse_env(self, raw: str, comments: Dict[int, str]) -> List[Dict[str, Any]]:
        """.env обрабатывается как остальные форматы: имя и значение."""
        rows = []
        for i, line in enumerate(raw.splitlines(), 1):
            s = line.strip()
            if not s or s.startswith("#") or "=" not in s:
                continue
            key, value = s.split("=", 1)
            key = key.strip()
            if key.lower().startswith("export "):
                key = key[7:].strip()
            if not key:
                continue
            rows.append(self._row(key, "строка", value.strip().strip('"\''),
                                  self._desc_for(comments, i), i))
        return rows

    def _parse_yaml(self, raw: str, comments: Dict[int, str]):
        try:
            import yaml
        except ImportError:
            return [], "модуль PyYAML недоступен"
        try:
            data = yaml.safe_load(raw)
        except Exception as e:
            return [], f"ошибка разбора YAML: {str(e)[:100]}"
        if data is None:
            return [], ""
        rows: List[Dict[str, Any]] = []
        self._walk(data, "", rows, comments, self._key_lines(raw))
        return rows, ""

    def _parse_json(self, raw: str):
        try:
            data = json.loads(raw)
        except Exception as e:
            return [], f"ошибка разбора JSON: {str(e)[:100]}"
        rows: List[Dict[str, Any]] = []
        self._walk(data, "", rows, {}, {})
        return rows, ""

    def _parse_toml(self, raw: str, comments: Dict[int, str]):
        data = None
        try:
            import tomllib
            data = tomllib.loads(raw)
        except ImportError:
            pass
        except Exception as e:
            return [], f"ошибка разбора TOML: {str(e)[:100]}"
        if data is None:
            rows, section = [], ""
            for i, line in enumerate(raw.splitlines(), 1):
                s = line.strip()
                if not s or s.startswith("#"):
                    continue
                if s.startswith("[") and s.endswith("]"):
                    section = s[1:-1]
                    rows.append(self._row(section, "раздел", {},
                                          self._desc_for(comments, i), i))
                    continue
                if "=" in s:
                    k, v = s.split("=", 1)
                    key = f"{section}.{k.strip()}" if section else k.strip()
                    rows.append(self._row(key, "строка", v.strip().strip('"\''),
                                          self._desc_for(comments, i), i))
            return rows, ""
        rows = []
        self._walk(data, "", rows, comments, self._key_lines(raw))
        return rows, ""

    def _parse_ini(self, raw: str, comments: Dict[int, str]):
        rows, section = [], ""
        for i, line in enumerate(raw.splitlines(), 1):
            s = line.strip()
            if not s or s.startswith(("#", ";")):
                continue
            if s.startswith("[") and s.endswith("]"):
                section = s[1:-1]
                rows.append(self._row(section, "раздел", {},
                                      self._desc_for(comments, i), i))
                continue
            sep = "=" if "=" in s else (":" if ":" in s else None)
            if not sep:
                continue
            k, v = s.split(sep, 1)
            key = f"{section}.{k.strip()}" if section else k.strip()
            rows.append(self._row(key, "строка", v.strip(),
                                  self._desc_for(comments, i), i))
        return rows, ""

    # ── обход структуры ──────────────────────────────────────

    @staticmethod
    def _key_lines(raw: str) -> Dict[str, int]:
        """Грубое сопоставление имени ключа и номера строки для описаний."""
        out: Dict[str, int] = {}
        for i, line in enumerate(raw.splitlines(), 1):
            m = re.match(r"\s*([A-Za-z_][\w.\-]*)\s*[:=]", line)
            if m and m.group(1) not in out:
                out[m.group(1)] = i
        return out

    def _walk(self, node: Any, prefix: str, rows: List[Dict[str, Any]],
              comments: Dict[int, str], lines: Dict[str, int], depth: int = 0) -> None:
        if depth > MAX_DEPTH or len(rows) >= MAX_ROWS_PER_FILE:
            return
        if isinstance(node, dict):
            for k, v in node.items():
                key = f"{prefix}.{k}" if prefix else str(k)
                line = lines.get(str(k))
                desc = self._desc_for(comments, line)
                if isinstance(v, dict):
                    rows.append(self._row(key, "раздел", v, desc, line))
                    self._walk(v, key, rows, comments, lines, depth + 1)
                elif isinstance(v, list):
                    rows.append(self._row(key, "список", v, desc, line))
                    if v and isinstance(v[0], dict):
                        self._walk(v[0], key + "[]", rows, comments, lines, depth + 1)
                else:
                    rows.append(self._row(key, _type_name(v), v, desc, line))
        elif isinstance(node, list):
            rows.append(self._row(prefix or "(корень)", "список", node, "", 0))
            if node and isinstance(node[0], dict):
                self._walk(node[0], (prefix or "") + "[]", rows, comments, lines, depth + 1)
        else:
            rows.append(self._row(prefix or "(корень)", _type_name(node), node, "", 0))


# ── реестр инструментов ──────────────────────────────────────

ALL_TOOLS = (
    ListDirTool, ReadFileTool, GrepTool,
    AnalyzePythonTool, DetectDependenciesTool,
    InspectInterfacesTool, InspectDataIOTool, InspectEnvironmentTool,
    InspectDataFilesTool, ReadDocsTool,
)


def build_tools(config: Optional[Dict[str, Any]] = None) -> List[Tool]:
    """
    Единая точка создания набора инструментов. Применяет необязательный
    перечень маскировки из agent.mask_config_keys.
    """
    cfg = (config or {}).get("agent", {}) or {}
    mask_keys = cfg.get("mask_config_keys") or []
    tools: List[Tool] = []
    for cls in ALL_TOOLS:
        t = cls()
        t.set_mask_keys(mask_keys)
        tools.append(t)
    return tools
          