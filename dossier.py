"""
dossier.py — детерминированный сбор фактов о репозитории.

Инварианты:
  - каждая секция получает базовый инвентарь известных файлов независимо от needs;
  - фокусные файлы без прочитанного кода явно помечаются как граница данных;
  - усечённые фрагменты объявляют РЕАЛЬНЫЙ показанный диапазон строк;
  - несколько разнесённых участков на файл (по умолчанию 2);
  - покрытие прежде детализации при ограниченном бюджете.

Слой данных не зависит от слоя построения: граф связей модулей строится здесь
из импортов предскана и служит единственным источником истины для ранга точки
входа, состава ядра и связей подсистем. Построитель карты (subsystems.py) и
таблицы (tables.py) читают готовый факт, а не выводят структуру заново.

Типы фактов:
  modules      — AST-структура: классы с методами и признаками dataclass/enum,
                 функции уровня модуля отдельно от методов классов;
  documentation— проектная документация как источник требований, невыводимых
                 из кода (ядра CPU, память, ОС, МРД, порты, интеграции);
  product_outputs — артефакты конвейера документирования из профиля продукта;
                 производитель назван явно, чтобы при анализе постороннего
                 репозитория они не приписывались описываемой программе;
  graph        — рёбра импортов, внешние библиотеки по модулям, уровни
                 зависимостей, ядро конвейера и standalone-утилиты.

Пустой раздел означает «не собиралось», а не «проверено — нет»: полнота
проверяется через has_facts() / missing(). Пробелы объявляются оператору
(completeness_note), но в контекст модели не подмешиваются: сообщение о
нехватке данных модель пересказывает в разделе как мета-комментарий.

prescan_python() — детерминированный обход AST без вызова LLM: освобождает шаги
агента, которые раньше уходили на analyze_python по каждому модулю.
"""
from __future__ import annotations

import json
import re
import sys
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set

from tools import SKIP_DIRS, split_observation

try:
    from tools import is_excluded as _tools_is_excluded
except ImportError:                     # запасной вариант для старой версии tools
    _tools_is_excluded = None

FACT_TYPES = ("tree", "modules", "deps", "excerpts", "search",
              "interfaces", "dataflow", "environment", "datafiles",
              "documentation", "subsystems", "product_outputs", "graph")

# Имена разделов, которыми оперирует проверка полноты.
FACT_SECTIONS = FACT_TYPES

# Человекочитаемые названия разделов и породившие их инструменты.
SECTION_LABELS = {
    "tree": "структура каталогов",
    "modules": "AST-факты модулей",
    "deps": "зависимости",
    "excerpts": "фрагменты кода",
    "search": "результаты поиска",
    "interfaces": "точки входа и способ вызова",
    "dataflow": "входные и выходные данные",
    "environment": "среда исполнения и внешние связи",
    "datafiles": "структура файлов данных",
    "documentation": "проектная документация",
    "subsystems": "карта подсистем",
    "product_outputs": "выходные артефакты продукта",
    "graph": "граф связей модулей",
}
SECTION_TOOLS = {
    "tree": "list_dir",
    "modules": "analyze_python",
    "deps": "detect_dependencies",
    "excerpts": "read_file",
    "search": "grep",
    "interfaces": "inspect_interfaces",
    "dataflow": "inspect_data_io",
    "environment": "inspect_environment",
    "datafiles": "inspect_data_files",
    "documentation": "read_docs",
    "subsystems": "карта подсистем (отдельный этап)",
    "product_outputs": "заполняется конвейером из профиля продукта",
    "graph": "строится детерминированно из импортов предскана",
}


def _excluded(p: Path) -> bool:
    """Единая проверка исключений: каталоги и собственные выходные файлы."""
    if _tools_is_excluded is not None:
        return _tools_is_excluded(p)
    return any(part in SKIP_DIRS for part in p.parts)


# ── типизированные факты ─────────────────────────────────────

@dataclass
class ClassFact:
    """
    Методы хранятся со признаками, число методов считается отдельно.
    Признаки dataclass/enum объясняют отсутствие методов, а не выглядят дефектом.
    """
    name: str
    bases: List[str] = field(default_factory=list)
    methods: List[str] = field(default_factory=list)
    doc: str = ""
    line: int = 0
    methods_count: int = 0
    fields: List[str] = field(default_factory=list)
    is_dataclass: bool = False
    is_enum: bool = False
    async_methods: List[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.methods_count:
            self.methods_count = len(self.methods)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "ClassFact":
        """
        Терпит оба формата инструмента: methods как список имён (старый)
        и как список словарей с признаками (новый).
        """
        raw = d.get("methods") or []
        names: List[str] = []
        async_names: List[str] = []
        for m in raw:
            if isinstance(m, dict):
                nm = str(m.get("name", ""))
                if nm:
                    names.append(nm)
                    if m.get("async"):
                        async_names.append(nm)
            elif m:
                names.append(str(m))
        declared = d.get("method_names")
        if declared:
            names = [str(x) for x in declared]
        count = int(d.get("methods_count") or len(names))
        return cls(
            name=str(d.get("name", "")),
            bases=[str(b) for b in (d.get("bases") or [])],
            methods=names,
            doc=str(d.get("doc", "")),
            line=int(d.get("line") or 0),
            methods_count=count,
            fields=[str(f) for f in (d.get("fields") or [])],
            is_dataclass=bool(d.get("is_dataclass")),
            is_enum=bool(d.get("is_enum")),
            async_methods=async_names,
        )

    def to_dict(self) -> Dict[str, Any]:
        return {"name": self.name, "bases": self.bases, "methods": self.methods,
                "doc": self.doc, "line": self.line,
                "methods_count": self.methods_count, "fields": self.fields,
                "is_dataclass": self.is_dataclass, "is_enum": self.is_enum,
                "async_methods": self.async_methods}

    def kind_label(self) -> str:
        marks = []
        if self.is_dataclass:
            marks.append("dataclass")
        if self.is_enum:
            marks.append("enum")
        return (" [" + ", ".join(marks) + "]") if marks else ""


@dataclass
class FunctionFact:
    name: str
    args: str = ""
    returns: Optional[str] = None
    async_: bool = False
    doc: str = ""
    line: int = 0

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "FunctionFact":
        return cls(name=str(d.get("name", "")), args=str(d.get("args", "")),
                   returns=d.get("returns"),
                   async_=bool(d.get("async", d.get("async_", False))),
                   doc=str(d.get("doc", "")), line=int(d.get("line") or 0))

    def to_dict(self) -> Dict[str, Any]:
        return {"name": self.name, "args": self.args, "returns": self.returns,
                "async_": self.async_, "doc": self.doc, "line": self.line}


@dataclass
class ModuleFact:
    path: str
    loc: int = 0
    doc: str = ""
    classes: List[ClassFact] = field(default_factory=list)
    functions: List[FunctionFact] = field(default_factory=list)
    imports: List[str] = field(default_factory=list)
    constants: List[str] = field(default_factory=list)
    methods_total: int = 0

    def __post_init__(self) -> None:
        if not self.methods_total:
            self.methods_total = sum(c.methods_count or len(c.methods)
                                     for c in self.classes)

    @property
    def functions_count(self) -> int:
        """Функции УРОВНЯ МОДУЛЯ — не методы классов."""
        return len(self.functions)

    @property
    def classes_count(self) -> int:
        return len(self.classes)

    def composition(self) -> str:
        """Однозначная формулировка вместо двусмысленного «функций: N»."""
        return (f"классов {self.classes_count}; "
                f"функций модуля {self.functions_count}; "
                f"методов в классах {self.methods_total}")


@dataclass
class Excerpt:
    path: str
    start: int
    end: int
    text: str


@dataclass
class SearchHit:
    path: str
    line: int
    text: str
    pattern: str = ""


@dataclass
class TreeEntry:
    path: str
    entries: List[str] = field(default_factory=list)


@dataclass
class InterfaceFacts:
    """Вызов и загрузка: точки входа, аргументы командной строки, объявления."""
    entries: List[Dict[str, Any]] = field(default_factory=list)
    cli: List[Dict[str, Any]] = field(default_factory=list)
    manifests: List[Dict[str, Any]] = field(default_factory=list)
    containers: List[Dict[str, Any]] = field(default_factory=list)


@dataclass
class DataflowFacts:
    """Входные и выходные данные: форматы, кодировки, операции, файлы данных."""
    reads: List[Dict[str, Any]] = field(default_factory=list)
    writes: List[Dict[str, Any]] = field(default_factory=list)
    encodings: Dict[str, int] = field(default_factory=dict)
    formats: Dict[str, int] = field(default_factory=dict)
    data_files: List[str] = field(default_factory=list)


@dataclass
class EnvironmentFacts:
    """Среда исполнения и внешние связи."""
    python: List[str] = field(default_factory=list)
    platforms: List[str] = field(default_factory=list)
    containers: List[str] = field(default_factory=list)
    network: List[Dict[str, Any]] = field(default_factory=list)
    processes: List[Dict[str, Any]] = field(default_factory=list)
    env_vars: List[str] = field(default_factory=list)


@dataclass
class DataFileFacts:
    """Структура файлов данных: параметры, типы, значения, назначения."""
    files: List[Dict[str, Any]] = field(default_factory=list)

    def all_rows(self) -> List[Dict[str, Any]]:
        out = []
        for info in self.files:
            for r in info.get("rows", []):
                out.append({**r, "file": info["path"], "format": info["format"]})
        return out

    def masked_keys(self) -> List[str]:
        """Диагностика: ключи, скрытые по явному перечню из конфигурации."""
        return [f"{i['path']}:{r['key']}"
                for i in self.files for r in i.get("rows", []) if r.get("masked")]

    def sensitive_files(self) -> List[str]:
        """Совместимость со старыми вызовами: файлы с явно скрытыми ключами."""
        return [i["path"] for i in self.files
                if any(r.get("masked") for r in i.get("rows", []))]


@dataclass
class DocsFacts:
    """
    Проектная документация как источник фактов. Требования к техническим
    средствам и условиям применения берутся отсюда, а не выводятся из имён
    файлов и кода.
    """
    files: List[Dict[str, Any]] = field(default_factory=list)
    requirements: List[Dict[str, Any]] = field(default_factory=list)
    total_candidates: int = 0

    def by_category(self) -> Dict[str, List[Dict[str, Any]]]:
        out: Dict[str, List[Dict[str, Any]]] = {}
        for r in self.requirements:
            out.setdefault(str(r.get("category", "прочее")), []).append(r)
        return out

    def headings(self) -> List[Dict[str, Any]]:
        out = []
        for info in self.files:
            for h in info.get("headings", []):
                out.append({**h, "file": info["path"]})
        return out


@dataclass
class ProductOutputFacts:
    """
    Артефакты, создаваемые конвейером документирования: документ описания,
    его печатная версия (если продукт её создаёт), манифест и журналы в var/.
    Источник — конфигурация профиля, а не анализ кода: собственные выводы
    исключены из исследования, другого источника этих имён нет.
    """
    artifacts: List[Dict[str, Any]] = field(default_factory=list)

    def has_any(self) -> bool:
        return bool(self.artifacts)


@dataclass
class GraphFacts:
    """
    Детерминированный граф связей модулей из ModuleFact.imports.

    edges        — кого импортирует модуль (исходящие, только свои модули);
    reverse      — кто импортирует модуль (входящие);
    external     — головы импортов вне репозитория и вне стандартной библиотеки;
    levels       — длина наибольшей цепочки зависимостей до модуля;
    core         — модули, достижимые из оркестратора (ядро конвейера);
    utilities    — модули вне ядра (standalone-утилиты);
    orchestrator — модуль с максимальной достижимостью.
    """
    edges: Dict[str, List[str]] = field(default_factory=dict)
    reverse: Dict[str, List[str]] = field(default_factory=dict)
    external: Dict[str, List[str]] = field(default_factory=dict)
    levels: Dict[str, int] = field(default_factory=dict)
    core: List[str] = field(default_factory=list)
    utilities: List[str] = field(default_factory=list)
    orchestrator: str = ""

    def has_any(self) -> bool:
        return bool(self.edges)


@dataclass
class Subsystem:
    """Функциональная часть программы: назначение, состав, связи."""
    id: str
    name: str
    purpose: str = ""
    modules: List[str] = field(default_factory=list)
    links: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {"id": self.id, "name": self.name, "purpose": self.purpose,
                "modules": self.modules, "links": self.links}

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "Subsystem":
        return cls(id=str(d["id"]), name=str(d["name"]),
                   purpose=str(d.get("purpose", "")),
                   modules=list(d.get("modules", [])),
                   links=list(d.get("links", [])))


@dataclass
class SubsystemMap:
    """Карта подсистем: крупноблочное представление программы для Заказчика."""
    subsystems: List[Subsystem] = field(default_factory=list)
    source: str = "fallback"
    detail: str = ""
    created_at: str = field(
        default_factory=lambda: datetime.now().isoformat(timespec="seconds"))

    def coverage(self) -> set:
        out = set()
        for s in self.subsystems:
            out.update(s.modules)
        return out

    def to_dict(self) -> Dict[str, Any]:
        return {"subsystems": [s.to_dict() for s in self.subsystems],
                "source": self.source, "detail": self.detail,
                "created_at": self.created_at}

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "SubsystemMap":
        return cls(subsystems=[Subsystem.from_dict(s) for s in d.get("subsystems", [])],
                   source=d.get("source", "fallback"),
                   detail=d.get("detail", ""),
                   created_at=d.get("created_at", ""))


@dataclass
class Freshness:
    known: bool = False
    stale: bool = False
    collected_at: str = ""
    newer_files: List[str] = field(default_factory=list)

    def message(self) -> str:
        if not self.known:
            return "возраст досье неизвестен (нет collected_at)"
        if not self.stale:
            return f"досье свежее (собрано {self.collected_at})"
        shown = ", ".join(self.newer_files[:6])
        more = f" и ещё {len(self.newer_files) - 6}" if len(self.newer_files) > 6 else ""
        return (f"досье УСТАРЕЛО (собрано {self.collected_at}); "
                f"новее него: {shown}{more}")


def check_freshness(dossier: "Dossier", repo_path: Path,
                    dossier_path: Optional[Path] = None) -> Freshness:
    ts: Optional[float] = None
    label = dossier.collected_at
    if dossier.collected_at:
        try:
            ts = datetime.fromisoformat(dossier.collected_at).timestamp()
        except ValueError:
            ts = None
    if ts is None and dossier_path and dossier_path.is_file():
        ts = dossier_path.stat().st_mtime
        label = datetime.fromtimestamp(ts).isoformat(timespec="seconds")
    if ts is None:
        return Freshness(known=False)
    newer: List[str] = []
    repo = Path(repo_path)
    for suffix in ("*.py", "*.yaml", "*.yml", "*.md"):
        for p in repo.rglob(suffix):
            if _excluded(p):
                continue
            try:
                if p.stat().st_mtime > ts + 1:
                    newer.append(str(p.relative_to(repo)).replace("\\", "/"))
            except OSError:
                continue
    return Freshness(known=True, stale=bool(newer), collected_at=label,
                     newer_files=sorted(newer))


# ── граф связей модулей ──────────────────────────────────────

def _import_head(imp: str) -> str:
    """
    Голова dotted-имени из строки импорта предскана.
    Форматы analyze_source: «os.path» либо «from dossier import X, Y».
    Regex по всей строке давал ложные головы («from», «import», имена символов).
    """
    s = (imp or "").strip()
    if s.startswith("from "):
        parts = s[5:].split()
        if not parts or parts[0] == "import":
            return ""
        return parts[0].split(".")[0]
    return s.split(".")[0].strip()


def module_graph(dossier: "Dossier") -> Dict[str, Set[str]]:
    """Граф зависимостей между изученными модулями по их импортам."""
    known = set(dossier.modules)
    stems = {Path(m).stem: m for m in known}
    graph: Dict[str, Set[str]] = {m: set() for m in known}
    for path, mod in dossier.modules.items():
        for imp in mod.imports:
            target = stems.get(_import_head(imp))
            if target and target != path:
                graph[path].add(target)
    return graph


def dependency_levels(graph: Dict[str, Set[str]]) -> Dict[str, int]:
    """Уровень модуля = длина наибольшей цепочки зависимостей до него."""
    depth: Dict[str, int] = {}
    visiting: Set[str] = set()

    def visit(node: str) -> int:
        if node in depth:
            return depth[node]
        if node in visiting:
            return 0
        visiting.add(node)
        deps = graph.get(node, set())
        value = 0 if not deps else 1 + max(visit(d) for d in sorted(deps))
        visiting.discard(node)
        depth[node] = value
        return value

    for node in sorted(graph):
        visit(node)
    return depth


def _reachable(graph: Dict[str, Set[str]], start: str) -> Set[str]:
    """Модули, достижимые из start по рёбрам импортов (без самого start)."""
    seen: Set[str] = set()
    stack = [start]
    while stack:
        cur = stack.pop()
        for nxt in graph.get(cur, set()):
            if nxt not in seen:
                seen.add(nxt)
                stack.append(nxt)
    return seen


def build_graph_facts(dossier: "Dossier") -> GraphFacts:
    """
    Заполняет граф целиком. Вызывается в конце предскана, при ингесте
    наблюдения inspect_interfaces и при загрузке старого досье.

    Оркестратор выбирается по достижимости; при равной достижимости — тот,
    кого меньше импортируют. Если interfaces уже собраны, кандидатами
    берутся только модули с __main__-guard.
    """
    graph = module_graph(dossier)
    if not graph:
        return GraphFacts()

    reverse: Dict[str, Set[str]] = {m: set() for m in graph}
    for src, deps in graph.items():
        for dst in deps:
            reverse.setdefault(dst, set()).add(src)

    stems = {Path(m).stem for m in graph}
    stdlib = set(getattr(sys, "stdlib_module_names", ())) | {"__future__"}
    external: Dict[str, List[str]] = {}
    for path, mod in dossier.modules.items():
        heads = {_import_head(i) for i in mod.imports}
        heads = {h for h in heads if h and h not in stems and h not in stdlib}
        if heads:
            external[path] = sorted(heads)

    guards = {e.get("path") for e in dossier.interfaces.entries
              if e.get("kind") == "guard" and e.get("path") in graph}
    candidates = sorted(guards) if guards else sorted(graph)
    best, best_key = "", None
    for m in candidates:
        key = (-len(_reachable(graph, m)), len(reverse.get(m, ())), m)
        if best_key is None or key < best_key:
            best, best_key = m, key

    core = _reachable(graph, best) if best else set()
    return GraphFacts(
        edges={m: sorted(d) for m, d in sorted(graph.items())},
        reverse={m: sorted(s) for m, s in sorted(reverse.items())},
        external=external,
        levels=dependency_levels(graph),
        core=sorted(core),
        utilities=sorted(m for m in graph if m != best and m not in core),
        orchestrator=best)


def aggregate_subsystem_links(subs: List["Subsystem"], gf: GraphFacts) -> None:
    """
    Связи подсистем считает система, а не модель.

    Направление — объединение исходящих и входящих рёбер: «взаимодействует с»
    симметрично. Только исходящие оставили бы llm.py, tools.py, md_to_docx.py
    без связей: их импортируют, а не они импортируют.

    Вызывается из subsystems.py для ЛЮБОЙ принятой карты (llm и fallback),
    поэтому связи воспроизводимы между прогонами.
    """
    owner = {m: s.id for s in subs for m in s.modules}
    for s in subs:
        targets: Set[str] = set()
        for m in s.modules:
            for other in list(gf.edges.get(m, ())) + list(gf.reverse.get(m, ())):
                sid = owner.get(other)
                if sid and sid != s.id:
                    targets.add(sid)
        s.links = sorted(targets)


# ── досье ────────────────────────────────────────────────────

@dataclass
class Dossier:
    repo_path: str = "."
    tree: List[TreeEntry] = field(default_factory=list)
    modules: Dict[str, ModuleFact] = field(default_factory=dict)
    deps: Dict[str, List[str]] = field(default_factory=dict)
    excerpts: List[Excerpt] = field(default_factory=list)
    search_hits: List[SearchHit] = field(default_factory=list)
    interfaces: InterfaceFacts = field(default_factory=InterfaceFacts)
    dataflow: DataflowFacts = field(default_factory=DataflowFacts)
    environment: EnvironmentFacts = field(default_factory=EnvironmentFacts)
    datafiles: DataFileFacts = field(default_factory=DataFileFacts)
    documentation: DocsFacts = field(default_factory=DocsFacts)
    subsystems: SubsystemMap = field(default_factory=SubsystemMap)
    product_outputs: ProductOutputFacts = field(default_factory=ProductOutputFacts)
    graph: GraphFacts = field(default_factory=GraphFacts)
    files_seen: Set[str] = field(default_factory=set)
    tool_calls: int = 0
    notes: List[str] = field(default_factory=list)
    collected_at: str = ""

    # ── сводка и инвентарь ───────────────────────────────────

    def stats(self) -> Dict[str, Any]:
        return {
            "dirs_listed": len(self.tree),
            "modules_analyzed": len(self.modules),
            "classes": sum(len(m.classes) for m in self.modules.values()),
            "functions": sum(len(m.functions) for m in self.modules.values()),
            "methods": sum(m.methods_total for m in self.modules.values()),
            "loc_known": sum(m.loc for m in self.modules.values()),
            "dep_files": len(self.deps),
            "excerpts": len(self.excerpts),
            "search_hits": len(self.search_hits),
            "entry_points": len(self.interfaces.entries),
            "cli_args": len(self.interfaces.cli),
            "data_files": len(self.dataflow.data_files),
            "io_ops": len(self.dataflow.reads) + len(self.dataflow.writes),
            "network_calls": len(self.environment.network),
            "datafile_structs": len(self.datafiles.files),
            "parameters": sum(len(i.get("rows", [])) for i in self.datafiles.files),
            "docs": len(self.documentation.files),
            "doc_requirements": len(self.documentation.requirements),
            "subsystems": len(self.subsystems.subsystems),
            "graph_edges": sum(len(v) for v in self.graph.edges.values()),
            "tool_calls": self.tool_calls,
        }

    def summary(self) -> str:
        s = self.stats()
        return (f"каталогов: {s['dirs_listed']}, модулей: {s['modules_analyzed']}, "
                f"классов: {s['classes']}, функций модуля: {s['functions']}, "
                f"методов: {s['methods']}, "
                f"строк изучено: {s['loc_known']}, фрагментов кода: {s['excerpts']}, "
                f"точек входа: {s['entry_points']}, файлов данных: {s['data_files']}, "
                f"параметров: {s['parameters']}, документов: {s['docs']}, "
                f"требований из документации: {s['doc_requirements']}, "
                f"подсистем: {s['subsystems']}")

    def fill_product_outputs(self, profile, work_dir: Path) -> None:
        """
        Перечень артефактов, создаваемых конвейером документирования.
        Вызывается в main.py после создания досье: это метаданные продукта
        из конфигурации, а не результат анализа кода.

        Печатная версия включается только если продукт её создаёт
        (profile.generate_docx): для doc и review DOCX не формируется,
        и перечислять его как артефакт нельзя.

        Производитель назван явно. При анализе ПОСТОРОННЕГО репозитория эти
        файлы принадлежат анализатору, а не описываемой программе: без
        уточнения модель объявляла выходами чужой программы
        PROGRAM_DESCRIPTION.docx и журналы конвейера.
        """
        arts: List[Dict[str, Any]] = []
        out_file = getattr(profile, "output_file", "") or ""
        if out_file:
            arts.append({"path": out_file, "format": "Markdown",
                         "description": "документ описания, формируемый конвейером "
                                        "документирования"})
            if getattr(profile, "generate_docx", True):
                docx = str(Path(out_file).with_suffix(".docx"))
                arts.append({"path": docx, "format": "DOCX (ГОСТ 19.105-78)",
                             "description": "печатная версия документа описания"})
        work = Path(work_dir)
        for name, desc in (
            ("manifest.json", "состояние сборки документа (план, секции, попытки)"),
            ("llm_calls.jsonl", "журнал вызовов языковой модели (метрики, профили)"),
            ("explorer.log", "журнал исследования репозитория"),
            ("planner.log", "журнал планирования документа"),
            ("subsystems.log", "журнал построения карты подсистем"),
        ):
            p = work / name
            arts.append({"path": str(p).replace("\\", "/"),
                         "format": name.rsplit(".", 1)[-1].upper(),
                         "description": desc})
        self.product_outputs = ProductOutputFacts(artifacts=arts)

    # ── полнота ──────────────────────────────────────────────

    def has_facts(self, kind: str) -> bool:
        """Есть ли в разделе хоть что-то. Пустота означает «не собиралось»."""
        if kind == "tree":
            return bool(self.tree)
        if kind == "modules":
            return bool(self.modules)
        if kind == "deps":
            return bool(self.deps)
        if kind == "excerpts":
            return bool(self.excerpts)
        if kind == "search":
            return bool(self.search_hits)
        if kind == "interfaces":
            f = self.interfaces
            return bool(f.entries or f.cli or f.manifests or f.containers)
        if kind == "dataflow":
            f = self.dataflow
            return bool(f.reads or f.writes or f.data_files
                        or f.formats or f.encodings)
        if kind == "environment":
            f = self.environment
            return bool(f.python or f.platforms or f.containers or f.network
                        or f.processes or f.env_vars)
        if kind == "datafiles":
            return bool(self.datafiles.files)
        if kind == "documentation":
            return bool(self.documentation.files)
        if kind == "subsystems":
            return bool(self.subsystems.subsystems)
        if kind == "product_outputs":
            return self.product_outputs.has_any()
        if kind == "graph":
            return self.graph.has_any()
        return False

    def missing(self, required: Iterable[str]) -> List[str]:
        """Разделы из требуемых, которые пусты. Порядок сохраняется."""
        out: List[str] = []
        for kind in dict.fromkeys(required):
            k = str(kind)
            if k in FACT_SECTIONS and not self.has_facts(k):
                out.append(k)
        return out

    def completeness_note(self, required: Iterable[str]) -> str:
        """
        Диагностика полноты для оператора и отчётов (main.py, agent.py).

        В контекст секции НЕ подмешивается: сообщение о нехватке данных модель
        пересказывает в разделе как «В предоставленных фактах нет данных…».
        Ложные утверждения об отсутствии ловят planner.reject_absence_claims
        и validation._check_absence — детерминированно, без участия модели.
        """
        gaps = self.missing(required)
        if not gaps:
            return ""
        parts = [f"{SECTION_LABELS.get(g, g)} ({SECTION_TOOLS.get(g, '?')})"
                 for g in gaps]
        return ("ПРОБЕЛЫ В СВИДЕТЕЛЬСТВАХ: не собирались — " + "; ".join(parts)
                + ". Об отсутствии чего-либо по этим разделам утверждать НЕЛЬЗЯ: "
                  "данных нет, а не «проверено — нет». "
                  "Если сведения нужны — используй [УТОЧНИТЬ].")

    def known_files(self) -> Set[str]:
        files = set(self.modules) | set(self.files_seen) | set(self.deps)
        files |= {e.path for e in self.excerpts}
        files |= {h.path for h in self.search_hits}
        files |= set(self.dataflow.data_files)
        files |= {i["path"] for i in self.datafiles.files}
        files |= {i["path"] for i in self.documentation.files}
        for t in self.tree:
            prefix = "" if t.path in (".", "", "./") else t.path.rstrip("/") + "/"
            for e in t.entries:
                if not e.endswith("/"):
                    files.add(prefix + e)
        return {f.replace("\\", "/") for f in files}

    def listed_dirs(self) -> Set[str]:
        dirs = {t.path for t in self.tree}
        for t in self.tree:
            prefix = "" if t.path in (".", "", "./") else t.path.rstrip("/") + "/"
            for e in t.entries:
                if e.endswith("/"):
                    dirs.add(prefix + e.rstrip("/"))
        return dirs

    def orientation(self, max_chars: int = 900) -> str:
        files = sorted(self.known_files())
        if not files:
            return ""
        head = "ИНВЕНТАРЬ РЕПОЗИТОРИЯ (известные файлы):"
        lines, used = [head], len(head)
        shown = 0
        for f in files:
            ln = f"- {f}"
            if used + len(ln) > max_chars:
                lines.append(f"- … и ещё {len(files) - shown} файлов")
                used += 24
                break
            lines.append(ln)
            used += len(ln)
            shown += 1
        dirs = ", ".join(sorted(self.listed_dirs())) or "нет"
        tail = f"Просмотренные каталоги: {dirs}"
        if used + len(tail) + 1 <= max_chars:
            lines.append(tail)
            used += len(tail) + 1
        # Инвентарь — указатель источников. Без этого уточнения модель
        # принимала перечень файлов за предмет описания и составляла
        # каталог модулей в разделе о технических средствах.
        caveat = ("Перечень отражает изученную часть репозитория; "
                  "это указатель источников, а не предмет описания.")
        if used + len(caveat) + 1 <= max_chars:
            lines.append(caveat)
        return "\n".join(lines)

    def all_classes(self) -> List[Dict[str, Any]]:
        """Методы и признаки доступны потребителям диаграмм и таблиц."""
        out = []
        for mod in self.modules.values():
            for c in mod.classes:
                out.append({"module": mod.path, "name": c.name, "bases": c.bases,
                            "methods": c.methods, "methods_count": c.methods_count,
                            "is_dataclass": c.is_dataclass, "is_enum": c.is_enum,
                            "fields": c.fields, "line": c.line})
        return out

    # ── селекторы контекста ──────────────────────────────────

    def for_section(self, needs: Iterable[str], max_chars: int = 6000,
                    focus_files: Optional[Iterable[str]] = None,
                    orientation_chars: int = 900,
                    chunks_per_file: int = 2) -> str:
        requested = list(dict.fromkeys(needs))
        valid = [n for n in requested if n in FACT_TYPES]
        orient = self.orientation(min(orientation_chars, max(60, max_chars // 4)))
        focus = {f.replace("\\", "/") for f in (focus_files or [])}
        coverage = self._coverage_note(focus)
        # Пробелы в свидетельствах — диагностика для оператора (main.py,
        # agent.py), а не текст для модели: сообщение о нехватке данных
        # модель пересказывает в разделе как «В предоставленных фактах нет…».
        # Ложные утверждения об отсутствии ловят planner.reject_absence_claims
        # и validation._check_absence — детерминированно, без участия модели.
        head_blocks = [b for b in (orient, coverage) if b]

        if not valid:
            return "\n\n".join(head_blocks) or self._scope_note()

        head_len = sum(len(b) + 2 for b in head_blocks)
        remaining = max(1, max_chars - head_len)
        share = max(1, remaining // len(valid))
        blocks = list(head_blocks)
        for need in valid:
            block = self._render(need, share, focus, chunks_per_file)
            if block:
                blocks.append(block)
        return "\n\n".join(blocks) if blocks else self._scope_note()

    def _coverage_note(self, focus: Set[str]) -> str:
        if not focus:
            return ""
        with_code = {e.path for e in self.excerpts}
        unread = sorted(
            f for f in focus
            if not any(w == f or w.endswith("/" + f)
                       or w.rsplit("/", 1)[-1] == f.rsplit("/", 1)[-1]
                       for w in with_code))
        if not unread:
            return ""
        return ("По этим файлам доступна структурная сводка (классы, методы, "
                "функции, импорты): " + ", ".join(unread)
                + ". Описывай их состав и назначение по этой сводке.")

    @staticmethod
    def _scope_note() -> str:
        """Рамка задачи вместо сообщения об отсутствии фактов."""
        return ("Опиши программу по сведениям, приведённым выше, в объёме, "
                "который они подтверждают.")

    def _render(self, need: str, budget: int, focus: Optional[Set[str]] = None,
                chunks_per_file: int = 2) -> str:
        focus = focus or set()
        if need == "tree":
            return self._render_tree(budget)
        if need == "modules":
            return self._render_modules(budget, focus)
        if need == "deps":
            return self._render_deps(budget)
        if need == "excerpts":
            return self._render_excerpts(budget, focus, chunks_per_file)
        if need == "search":
            return self._render_search(budget, focus)
        if need == "interfaces":
            return self._render_interfaces(budget)
        if need == "dataflow":
            return self._render_dataflow(budget)
        if need == "environment":
            return self._render_environment(budget)
        if need == "datafiles":
            return self._render_datafiles(budget)
        if need == "documentation":
            return self._render_documentation(budget)
        if need == "subsystems":
            return self._render_subsystems(budget)
        if need == "product_outputs":
            return self._render_product_outputs(budget)
        if need == "graph":
            return self._render_graph(budget)
        return ""

    def _render_product_outputs(self, budget: int) -> str:
        """
        Артефакты конвейера с явным производителем и правилом разграничения:
        выходные данные описываемой программы берутся из её операций записи,
        а не из этого перечня.
        """
        arts = self.product_outputs.artifacts
        if not arts:
            return ""
        lines, used = ["АРТЕФАКТЫ КОНВЕЙЕРА ДОКУМЕНТИРОВАНИЯ:"], 38

        def add(ln: str) -> bool:
            nonlocal used
            if used + len(ln) > budget:
                return False
            lines.append(ln)
            used += len(ln)
            return True

        for a in arts:
            path = a.get("path", "")
            fmt = a.get("format", "")
            desc = a.get("description", "")
            ln = f"- {path} ({fmt})"
            if desc:
                ln += f" — {desc}"
            if not add(ln):
                break
        add("Правило: перечисленные файлы создаёт конвейер документирования. "
            "Выходные данные описываемой программы определяются её собственными "
            "операциями записи, а не этим перечнем.")
        return "\n".join(lines)

    def _render_graph(self, budget: int) -> str:
        gf = self.graph
        if not gf.has_any():
            return ""
        lines, used = ["ГРАФ СВЯЗЕЙ МОДУЛЕЙ (детерминированно, из импортов):"], 52

        def add(ln: str) -> bool:
            nonlocal used
            if used + len(ln) > budget:
                return False
            lines.append(ln)
            used += len(ln)
            return True

        if gf.orchestrator:
            add(f"Главный модуль (максимальная достижимость): {gf.orchestrator}")
            add(f"Ядро конвейера ({len(gf.core) + 1}): "
                + ", ".join([gf.orchestrator] + gf.core))
        if gf.utilities:
            add("Вне ядра, standalone-утилиты: " + ", ".join(gf.utilities))
        add("Рёбра «модуль → кого импортирует»:")
        for m in sorted(gf.edges, key=lambda x: (x in gf.utilities, x)):
            deps = gf.edges.get(m) or []
            if deps and not add(f"- {m} → {', '.join(deps)}"):
                break
        if gf.external:
            add("Внешние библиотеки по модулям:")
            for m in sorted(gf.external):
                if not add(f"- {m}: {', '.join(gf.external[m][:12])}"):
                    break
        add("Правило: состав ядра и связи определены системой по импортам; "
            "не изобретай взаимодействия, которых нет в рёбрах.")
        return "\n".join(lines)

    def _render_tree(self, budget: int) -> str:
        if not self.tree:
            return ""
        lines, used = ["СТРУКТУРА КАТАЛОГОВ:"], 20
        for t in self.tree:
            ln = f"{t.path}/: " + ", ".join(t.entries)
            if used + len(ln) > budget:
                room = budget - used
                if room > 40:
                    lines.append(ln[:room] + "…")
                break
            lines.append(ln)
            used += len(ln)
        return "\n".join(lines)

    def _render_modules(self, budget: int, focus: Optional[Set[str]] = None) -> str:
        if not self.modules:
            return ""
        focus = focus or set()
        by_size = sorted(self.modules.values(), key=lambda m: -m.loc)
        head = "МОДУЛИ (AST-факты):"
        used = len(head)
        out = [head]
        overview_budget = max(1, budget // 2)
        shown = 0
        for m in by_size:
            ln = f"- {m.path}: {m.loc} строк, {m.composition()}"
            if used + len(ln) > overview_budget and shown:
                out.append(f"- … и ещё {len(by_size) - shown} модулей")
                break
            out.append(ln)
            used += len(ln)
            shown += 1
        for m in sorted(self.modules.values(),
                        key=lambda m: (0 if self._is_focus(m.path, focus) else 1, -m.loc)):
            block = self._module_detail(m)
            if used + len(block) > budget:
                continue
            out.append(block)
            used += len(block)
        return "\n".join(out)

    @staticmethod
    def _module_detail(m: ModuleFact) -> str:
        lines = [f"\n{m.path} — {m.loc} строк; {m.composition()}"]
        if m.doc:
            lines.append(f"  назначение: {m.doc}")
        for c in m.classes:
            base = f"({', '.join(c.bases)})" if c.bases else ""
            lines.append(f"  class {c.name}{base}{c.kind_label()} [строка {c.line}]")
            if c.methods:
                shown = ", ".join(c.methods[:14])
                tail = f"    методов {c.methods_count}: {shown}"
                if len(c.methods) > 14:
                    tail += f", … ещё {len(c.methods) - 14}"
                lines.append(tail)
            elif c.is_dataclass or c.is_enum:
                reason = "структура данных" if c.is_dataclass else "перечисление"
                flds = f"; поля: {', '.join(c.fields[:10])}" if c.fields else ""
                lines.append(f"    методов нет ({reason}){flds}")
            else:
                lines.append("    методов нет")
        for f in m.functions:
            sig = ("async " if f.async_ else "") + f"{f.name}({f.args})"
            if f.returns:
                sig += f" -> {f.returns}"
            lines.append(f"  def {sig} [строка {f.line}]")
        if m.imports:
            lines.append(f"  импорты: {', '.join(m.imports[:12])}")
        return "\n".join(lines)

    def _render_deps(self, budget: int) -> str:
        if not self.deps:
            return ""
        lines, used = ["ЗАВИСИМОСТИ:"], 12
        for fname, deps in self.deps.items():
            ln = f"{fname}: " + "; ".join(deps)
            if used + len(ln) > budget:
                room = budget - used
                if room > 40:
                    lines.append(ln[:room] + "…")
                break
            lines.append(ln)
            used += len(ln)
        return "\n".join(lines)

    def _render_excerpts(self, budget: int, focus: Optional[Set[str]] = None,
                         chunks_per_file: int = 2) -> str:
        """Фокусные файлы первыми; при усечении — реальный показанный диапазон."""
        if not self.excerpts:
            return ""
        focus = focus or set()
        by_file: Dict[str, List[Excerpt]] = {}
        for e in self.excerpts:
            by_file.setdefault(e.path, []).append(e)
        files = sorted(by_file,
                       key=lambda f: (0 if self._is_focus(f, focus) else 1,
                                      -len(by_file[f]), f))
        for f in files:
            by_file[f] = self._spread(by_file[f])
        slots = max(1, len(files) * max(1, chunks_per_file))
        per_excerpt = max(240, min(1200, budget // slots - 40))
        out = ["ФРАГМЕНТЫ КОДА (с номерами строк):"]
        used = len(out[0])
        idx = {f: 0 for f in files}
        while used < budget:
            progressed = False
            for f in files:
                i = idx[f]
                if i >= len(by_file[f]):
                    continue
                e = by_file[f][i]
                idx[f] = i + 1
                text, shown_end, truncated = self._clip_excerpt(e, per_excerpt)
                if truncated:
                    header = (f"\n--- {e.path}:{e.start}-{shown_end} "
                              f"(усечено из {e.start}-{e.end}) ---\n")
                else:
                    header = f"\n--- {e.path}:{e.start}-{e.end} ---\n"
                block = header + text
                if used + len(block) > budget:
                    continue
                out.append(block)
                used += len(block)
                progressed = True
            if not progressed:
                break
        return "\n".join(out)

    @staticmethod
    def _clip_excerpt(e: Excerpt, limit: int) -> tuple:
        """Обрезка ПО СТРОКАМ; возвращает (текст, последняя строка, усечён ли)."""
        if len(e.text) <= limit:
            return e.text, e.end, False
        lines = e.text.splitlines()
        kept: List[str] = []
        used = 0
        last_no = e.start
        for ln in lines:
            if used + len(ln) + 1 > limit:
                break
            kept.append(ln)
            used += len(ln) + 1
            m = re.match(r"\s*(\d+):", ln)
            if m:
                last_no = int(m.group(1))
        if not kept:
            kept = [lines[0]]
            m = re.match(r"\s*(\d+):", lines[0])
            last_no = int(m.group(1)) if m else e.start
        return "\n".join(kept), last_no, True

    @staticmethod
    def _spread(excerpts: List[Excerpt]) -> List[Excerpt]:
        ordered = sorted(excerpts, key=lambda e: e.start)
        result: List[Excerpt] = []
        left, right = 0, len(ordered) - 1
        take_right = True
        while left <= right:
            if take_right:
                result.append(ordered[right]); right -= 1
            else:
                result.append(ordered[left]); left += 1
            take_right = not take_right
        return result

    @staticmethod
    def _is_focus(path: str, focus: Set[str]) -> bool:
        if not focus:
            return False
        p = path.replace("\\", "/")
        base = p.rsplit("/", 1)[-1]
        return any(p == f or p.endswith("/" + f) or base == f.rsplit("/", 1)[-1]
                   for f in focus)

    def _render_search(self, budget: int, focus: Optional[Set[str]] = None) -> str:
        if not self.search_hits:
            return ""
        focus = focus or set()
        hits = sorted(self.search_hits,
                      key=lambda h: (0 if self._is_focus(h.path, focus) else 1))
        lines, used = ["РЕЗУЛЬТАТЫ ПОИСКА:"], 18
        for h in hits:
            ln = f"{h.path}:{h.line}: {h.text}"
            if used + len(ln) > budget:
                break
            lines.append(ln)
            used += len(ln)
        return "\n".join(lines)

    # ── рендереры структурированных фактов ───────────────────

    def _render_interfaces(self, budget: int) -> str:
        f = self.interfaces
        if not (f.entries or f.cli or f.manifests or f.containers):
            return ""
        lines, used = ["ВЫЗОВ И ТОЧКИ ВХОДА:"], 20

        def add(ln: str) -> bool:
            nonlocal used
            if used + len(ln) > budget:
                return False
            lines.append(ln)
            used += len(ln)
            return True

        # Главная точка входа первой, утилиты помечены: ранг проставлен
        # по графу при ингесте наблюдения, модель его не выбирает.
        sorted_entries = sorted(f.entries, key=lambda e: (
            0 if e.get("primary") else (2 if e.get("utility") else 1),
            e.get("path", ""), e.get("line", 0)))
        for e in sorted_entries:
            mark = (" (ГЛАВНАЯ ТОЧКА ВХОДА)" if e.get("primary")
                    else (" (вспомогательная утилита)" if e.get("utility") else ""))
            if e.get("kind") == "guard":
                calls = ", ".join(e.get("calls", [])) or "—"
                if not add(f"- {e['path']}:{e['line']}{mark} — блок запуска; вызывает: {calls}"):
                    break
            else:
                pref = "async " if e.get("async") else ""
                if not add(f"- {e['path']}:{e['line']}{mark} — {pref}{e.get('name')}()"):
                    break

        for m in f.manifests:
            if not add(f"- объявление {m['file']}: {m['name']} = {m['target']}"):
                break
        for c in f.containers:
            if not add(f"- {c['file']}: {c['directive']} {' '.join(c['value'])}"):
                break
        if f.cli:
            add(f"Аргументы командной строки ({len(f.cli)}):")
            ordered_cli = sorted(f.cli, key=lambda a: (
                0 if a.get("primary") else (2 if a.get("utility") else 1),
                a.get("path", ""), a.get("line", 0)))
            for a in ordered_cli:
                flags = ", ".join(a["flags"])
                extra = []
                if a.get("default") is not None:
                    extra.append(f"по умолчанию {a['default']}")
                if a.get("required"):
                    extra.append("обязательный")
                if a.get("help"):
                    extra.append(a["help"])
                owner = f"[{a['path']}] " if a.get("path") else ""
                ln = f"- {owner}{flags}" + (" — " + "; ".join(extra) if extra else "")
                if not add(ln):
                    break
        return "\n".join(lines)

    def _render_dataflow(self, budget: int) -> str:
        f = self.dataflow
        if not (f.reads or f.writes or f.data_files):
            return ""
        lines, used = ["ДАННЫЕ: ФОРМАТЫ, КОДИРОВКИ, ОПЕРАЦИИ:"], 34

        def add(ln: str) -> bool:
            nonlocal used
            if used + len(ln) > budget:
                return False
            lines.append(ln)
            used += len(ln)
            return True

        if f.formats:
            add("Форматы: " + ", ".join(f"{k} ({v})" for k, v in
                                        sorted(f.formats.items(), key=lambda x: -x[1])))
        if f.encodings:
            add("Кодировки: " + ", ".join(f"{k} ({v})" for k, v in
                                          sorted(f.encodings.items(), key=lambda x: -x[1])))
        if f.data_files:
            add(f"Файлы данных ({len(f.data_files)}):")
            for p in f.data_files:
                if not add(f"- {p}"):
                    break
        for title, ops in (("Чтение", f.reads), ("Запись", f.writes)):
            if not ops:
                continue
            if not add(f"{title} ({len(ops)}):"):
                break
            for o in ops:
                tgt = f" → {o['target']}" if o.get("target") else ""
                enc = f" [{o['encoding']}]" if o.get("encoding") else ""
                if not add(f"- {o['path']}:{o['line']} {o['call']}{tgt}{enc}"):
                    break
        return "\n".join(lines)

    def _render_environment(self, budget: int) -> str:
        f = self.environment
        if not (f.python or f.platforms or f.containers or f.network
                or f.processes or f.env_vars):
            return ""
        lines, used = ["СРЕДА ИСПОЛНЕНИЯ И ВНЕШНИЕ СВЯЗИ:"], 32

        def add(ln: str) -> bool:
            nonlocal used
            if used + len(ln) > budget:
                return False
            lines.append(ln)
            used += len(ln)
            return True

        for r in f.python:
            if not add(f"- требование Python: {r}"):
                break
        for p in f.platforms:
            if not add(f"- заявленная ОС: {p}"):
                break
        for c in f.containers:
            if not add(f"- базовый образ: {c}"):
                break
        if f.network:
            add(f"Сетевые обращения ({len(f.network)}):")
            seen = set()
            for n in f.network:
                key = (n["call"], n.get("url", ""))
                if key in seen:
                    continue
                seen.add(key)
                url = f" → {n['url']}" if n.get("url") else ""
                if not add(f"- {n['path']}:{n['line']} {n['call']}{url}"):
                    break
        if f.processes:
            add(f"Запуск сторонних процессов ({len(f.processes)}):")
            for p in f.processes:
                cmd = f" → {p['cmd']}" if p.get("cmd") else ""
                if not add(f"- {p['path']}:{p['line']} {p['call']}{cmd}"):
                    break
        if f.env_vars:
            add("Переменные окружения (имена): " + ", ".join(f.env_vars))
        return "\n".join(lines)

    def _render_datafiles(self, budget: int) -> str:
        """
        Значения показываются полностью. Равномерное покрытие файлов:
        чередование по кругу, чтобы каждый файл получил долю бюджета,
        а не первый съел его целиком.
        """
        if not self.datafiles.files:
            return ""
        lines, used = ["СТРУКТУРА ФАЙЛОВ ДАННЫХ:"], 24

        def add(ln: str) -> bool:
            nonlocal used
            if used + len(ln) > budget:
                return False
            lines.append(ln)
            used += len(ln)
            return True

        for info in self.datafiles.files:
            total = info.get("total_rows") or len(info.get("rows", []))
            if not add(f"\n{info['path']} — {info['format']}, параметров {total}"):
                break
            if info.get("error") and not add(f"  разбор: {info['error']}"):
                break

        file_rows = [(info, list(info.get("rows", []))) for info in self.datafiles.files]
        indices = {i: 0 for i in range(len(file_rows))}
        while used < budget:
            progressed = False
            for i, (info, rows) in enumerate(file_rows):
                idx = indices[i]
                if idx >= len(rows):
                    continue
                r = rows[idx]
                indices[i] = idx + 1
                val = f" = {r['value']}" if r.get("value") else ""
                desc = f" — {r['desc']}" if r.get("desc") else ""
                ln = f"- {info['path']}::{r['key']} ({r['type']}){val}{desc}"
                if not add(ln):
                    return "\n".join(lines)
                progressed = True
            if not progressed:
                break
        return "\n".join(lines)

    def _render_documentation(self, budget: int) -> str:
        """
        Требования из документации идут ПЕРВЫМИ: они невыводимы из кода
        и потому наиболее ценны для разделов о технических средствах.
        """
        f = self.documentation
        if not (f.files or f.requirements):
            return ""
        lines, used = ["ПРОЕКТНАЯ ДОКУМЕНТАЦИЯ (источник требований):"], 44

        def add(ln: str) -> bool:
            nonlocal used
            if used + len(ln) > budget:
                return False
            lines.append(ln)
            used += len(ln)
            return True

        labels = {"cpu": "Процессор", "memory": "Память", "disk": "Диски",
                  "os": "Операционная система", "security": "Защита информации",
                  "container": "Контейнеризация", "network": "Сеть и адреса",
                  "python": "Версия Python", "integration": "Интеграции"}
        cats = f.by_category()
        if cats:
            add(f"Утверждения о требованиях ({len(f.requirements)}):")
            for cat, items in cats.items():
                if not add(f"  {labels.get(cat, cat)}:"):
                    break
                for r in items:
                    if not add(f"  - {r['path']}:{r['line']} — {r['text']}"):
                        break
        add(f"Документы ({len(f.files)} из {f.total_candidates or len(f.files)}):")
        for info in f.files:
            if not add(f"- {info['path']} — {info.get('lines', 0)} строк, "
                       f"разделов {len(info.get('headings', []))}"):
                break
            for h in info.get("headings", [])[:10]:
                indent = "  " * max(1, int(h.get("level", 1)))
                if not add(f"{indent}{h.get('title', '')} [строка {h.get('line', 0)}]"):
                    break
            excerpt = str(info.get("excerpt", ""))
            if excerpt and not add(f"    начало: {excerpt[:300]}"):
                break
        add("Правило: требования к техническим средствам и условия применения "
            "брать из документации; код — для проверки реализации.")
        return "\n".join(lines)

    def _render_subsystems(self, budget: int) -> str:
        subs = self.subsystems.subsystems
        if not subs:
            return ""
        lines, used = ["КАРТА ПОДСИСТЕМ (функциональные блоки программы):"], 46

        def add(ln: str) -> bool:
            nonlocal used
            if used + len(ln) > budget:
                return False
            lines.append(ln)
            used += len(ln)
            return True

        for s in subs:
            if not add(f"\n{s.name} [{s.id}]"):
                break
            if s.purpose and not add(f"  назначение: {s.purpose}"):
                break
            if s.links:
                names = {x.id: x.name for x in subs}
                linked = ", ".join(names.get(x, x) for x in s.links)
                if not add(f"  взаимодействует с: {linked}"):
                    break
            if not add(f"  состав: {', '.join(s.modules)}"):
                break
        return "\n".join(lines)

    # ── персистентность ──────────────────────────────────────

    def to_dict(self) -> Dict[str, Any]:
        return {
            "repo_path": self.repo_path, "collected_at": self.collected_at,
            "tree": [{"path": t.path, "entries": t.entries} for t in self.tree],
            "modules": {
                p: {"path": m.path, "loc": m.loc, "doc": m.doc,
                    "classes": [c.to_dict() for c in m.classes],
                    "functions": [f.to_dict() for f in m.functions],
                    "imports": m.imports, "constants": m.constants,
                    "methods_total": m.methods_total}
                for p, m in self.modules.items()},
            "deps": self.deps,
            "excerpts": [vars(e) for e in self.excerpts],
            "search_hits": [vars(h) for h in self.search_hits],
            "interfaces": vars(self.interfaces),
            "dataflow": vars(self.dataflow),
            "environment": vars(self.environment),
            "datafiles": vars(self.datafiles),
            "documentation": vars(self.documentation),
            "files_seen": sorted(self.files_seen),
            "subsystems": self.subsystems.to_dict(),
            "product_outputs": vars(self.product_outputs),
            "graph": vars(self.graph),
            "tool_calls": self.tool_calls, "notes": self.notes,
        }

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2),
                        encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "Dossier":
        d = json.loads(path.read_text(encoding="utf-8"))
        obj = cls(repo_path=d.get("repo_path", "."),
                  collected_at=d.get("collected_at", ""))
        obj.tree = [TreeEntry(**t) for t in d.get("tree", [])]
        for p, m in d.get("modules", {}).items():
            obj.modules[p] = ModuleFact(
                path=m["path"], loc=m.get("loc", 0), doc=m.get("doc", ""),
                classes=[ClassFact.from_dict(c) for c in m.get("classes", [])],
                functions=[FunctionFact.from_dict(f) for f in m.get("functions", [])],
                imports=m.get("imports", []), constants=m.get("constants", []),
                methods_total=int(m.get("methods_total") or 0))
        obj.deps = d.get("deps", {})
        obj.excerpts = [Excerpt(**e) for e in d.get("excerpts", [])]
        obj.search_hits = [SearchHit(**h) for h in d.get("search_hits", [])]
        obj.interfaces = InterfaceFacts(**d.get("interfaces", {}))
        obj.dataflow = DataflowFacts(**d.get("dataflow", {}))
        obj.environment = EnvironmentFacts(**d.get("environment", {}))
        obj.datafiles = DataFileFacts(**d.get("datafiles", {}))
        obj.documentation = DocsFacts(**d.get("documentation", {}))
        obj.files_seen = set(d.get("files_seen", []))
        obj.tool_calls = d.get("tool_calls", 0)
        obj.notes = d.get("notes", [])
        obj.product_outputs = ProductOutputFacts(
            **d.get("product_outputs", {"artifacts": []}))
        obj.subsystems = SubsystemMap.from_dict(d.get("subsystems", {}))
        obj.graph = GraphFacts(**d.get("graph", {}))
        # Досье, собранное до появления графа, пересобирает его из импортов.
        if not obj.graph.has_any() and obj.modules:
            obj.graph = build_graph_facts(obj)
        return obj


# ── сборщик досье ────────────────────────────────────────────

class DossierBuilder:
    def __init__(self, repo_path: str = ".", max_excerpt_chars: int = 4000):
        self.dossier = Dossier(repo_path=str(repo_path))
        self.max_excerpt_chars = max_excerpt_chars

    def add(self, tool_name: str, args: Dict[str, Any], observation: str) -> None:
        self.dossier.tool_calls += 1
        _, data = split_observation(observation)
        if not data:
            return
        kind = data.get("kind")
        d = self.dossier

        if kind == "list_dir":
            entries = [e["name"] + ("/" if e["type"] == "dir" else "")
                       for e in data["entries"]]
            existing = next((t for t in d.tree if t.path == data["path"]), None)
            if existing:
                existing.entries = entries
            else:
                d.tree.append(TreeEntry(path=data["path"], entries=entries))

        elif kind == "analyze_python":
            self._add_module(data)

        elif kind == "dependencies":
            for m in data["manifests"]:
                d.deps[m["file"]] = m["deps"]

        elif kind == "read_file":
            path = data["path"]
            d.files_seen.add(path)
            if "start" in data and "end" in data:
                start, end = data["start"], data["end"]   # диапазон строк
            else:
                start, end = 1, data.get("lines", 0)      # файл целиком

            text = data.get("content", "")[:self.max_excerpt_chars]
            d.excerpts = [e for e in d.excerpts
                          if not (e.path == path and e.start == start and e.end == end)]
            d.excerpts.append(Excerpt(path=path, start=start, end=end, text=text))

        elif kind == "interfaces":
            entries = data.get("entries", [])
            cli = data.get("cli", [])
            # Граф пересобирается: теперь известны guard-модули, оркестратор
            # уточняется по ним. Ранг точки входа считает система — единственный
            # источник истины здесь, инструмент и таблицы его не выбирают.
            d.graph = build_graph_facts(d)
            gf = d.graph
            if gf.orchestrator:
                core = set(gf.core) | {gf.orchestrator}
                for rec in entries + cli:
                    p = rec.get("path", "")
                    rec["primary"] = (p == gf.orchestrator)
                    rec["utility"] = (p not in core)
            d.interfaces = InterfaceFacts(
                entries=entries, cli=cli,
                manifests=data.get("manifests", []),
                containers=data.get("containers", []))

        elif kind == "dataflow":
            d.dataflow = DataflowFacts(
                reads=data.get("reads", []), writes=data.get("writes", []),
                encodings=data.get("encodings", {}),
                formats=data.get("formats", {}),
                data_files=data.get("data_files", []))
            d.files_seen.update(data.get("data_files", []))

        elif kind == "environment":
            d.environment = EnvironmentFacts(
                python=data.get("python", []), platforms=data.get("platforms", []),
                containers=data.get("containers", []),
                network=data.get("network", []),
                processes=data.get("processes", []),
                env_vars=data.get("env_vars", []))

        elif kind == "datafiles":
            d.datafiles = DataFileFacts(files=data.get("files", []))
            d.files_seen.update(i["path"] for i in data.get("files", []))

        elif kind == "documentation":
            d.documentation = DocsFacts(
                files=data.get("files", []),
                requirements=data.get("requirements", []),
                total_candidates=int(data.get("total_candidates") or 0))
            d.files_seen.update(i["path"] for i in data.get("files", []))

        elif kind == "grep":
            for h in data["hits"]:
                d.search_hits.append(SearchHit(path=h["path"], line=h["line"],
                                               text=h["text"], pattern=data["pattern"]))

    def _add_module(self, data: Dict[str, Any]) -> None:
        """Методы и признаки сохраняются, а не отбрасываются."""
        d = self.dossier
        classes = [ClassFact.from_dict(c) for c in data.get("classes", [])]
        functions = [FunctionFact.from_dict(f) for f in data.get("functions", [])]
        methods_total = int(data.get("methods_total") or
                            sum(c.methods_count for c in classes))
        d.modules[data["path"]] = ModuleFact(
            path=data["path"], loc=int(data.get("loc") or 0),
            doc=data.get("doc", ""), classes=classes, functions=functions,
            imports=data.get("imports", []), constants=data.get("constants", []),
            methods_total=methods_total)
        d.files_seen.add(data["path"])

    # ── детерминированный предскан (освобождает шаги агента) ──

    def prescan_python(self, repo_path: Optional[str] = None,
                       exclude: Optional[Iterable[str]] = None) -> Dict[str, Any]:
        """
        Обход AST всех Python-модулей БЕЗ вызова LLM.

        analyze_python детерминирован: решение модели для него не нужно.
        Предскан освобождает шаги, которые агент тратил на инвентаризацию,
        и отдаёт их чтению кода и документации.

        После обхода строится граф связей: он доступен и инвентарю агента,
        и построителю карты подсистем, и таблицам.

        Возвращает сводку: число модулей, ошибок разбора, перечень сигнатур
        вызовов для регистрации в agent.previous_calls.
        """
        from tools import analyze_source

        root = Path(repo_path or self.dossier.repo_path).resolve()
        skip_names = {str(x).replace("\\", "/") for x in (exclude or [])}
        scanned, failed = 0, []
        signatures: List[str] = []
        for f in sorted(root.rglob("*.py")):
            if _excluded(f):
                continue
            try:
                rel = str(f.relative_to(root)).replace("\\", "/")
            except ValueError:
                continue
            if rel in skip_names:
                continue
            try:
                src = f.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                try:
                    src = f.read_text(encoding="cp1251", errors="replace")
                except OSError:
                    failed.append(rel)
                    continue
            except OSError:
                failed.append(rel)
                continue
            try:
                facts = analyze_source(src, rel)
            except SyntaxError:
                failed.append(rel)
                continue
            self._add_module(facts)
            scanned += 1
            signatures.append("analyze_python:" +
                              json.dumps({"path": rel}, sort_keys=True,
                                         ensure_ascii=False))
        self.dossier.graph = build_graph_facts(self.dossier)
        return {"scanned": scanned, "failed": failed, "signatures": signatures}

    def inventory_summary(self, max_chars: int = 2000) -> str:
        """
        Компактная сводка предскана для истории агента — вместо десятков
        отдельных наблюдений. Полные факты уже в досье и дойдут до секций оттуда.

        Ядро конвейера идёт первым, standalone-утилиты помечены: чтения агента
        направляются в ядро, а не в main() вспомогательных CLI.
        """
        gf = self.dossier.graph
        mods = sorted(self.dossier.modules.values(),
                      key=lambda m: (m.path in gf.utilities, -m.loc))
        if not mods:
            return ""
        head = ("ИНВЕНТАРЬ МОДУЛЕЙ (детерминированный AST-обход, вызывать "
                "analyze_python по этим файлам НЕ нужно):")
        lines, used = [head], len(head)
        for m in mods:
            cand = [(c.methods_count, c.line, f"class {c.name}")
                    for c in m.classes if c.line]
            anchor = ""
            if cand:
                _, ln_no, nm = max(cand)
                anchor = f"; {nm} @L{ln_no}"
            elif m.functions and m.functions[0].line:
                anchor = f"; def {m.functions[0].name} @L{m.functions[0].line}"
            mark = " [утилита вне ядра]" if m.path in gf.utilities else ""
            ln = f"- {m.path}: {m.loc} строк, {m.composition()}{anchor}{mark}"
            if used + len(ln) > max_chars:
                lines.append("- … и ещё модулей (полные факты в досье)")
                break
            lines.append(ln)
            used += len(ln)
        lines.append("Дальше читай конкретные участки кода (read_file с start_line/end_line) "
                     "и проектную документацию (read_docs).")
        return "\n".join(lines)

    def build(self) -> Dossier:
        self.dossier.collected_at = datetime.now().isoformat(timespec="seconds")
        return self.dossier
