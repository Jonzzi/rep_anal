"""
profiles.py — профили продуктов.

Продукт описывает НАМЕРЕНИЕ: какие смысловые роли обязательны, какова политика
доказательств, диаграмм и таблиц. Для продуктов ГОСТ задаётся жёсткий каркас
(document_outline), определяющий нумерацию и порядок разделов.
Конкретную декомпозицию (id, заголовки внутри роли) выбирает планировщик.
Fallback-план гарантирует полноту.

Политика роли (needs, min_chars, citations, mermaid, tables, llm_profile)
неотключаема моделью: она применяется и к плану модели, и к резервным секциям.

generate_docx — создаёт ли продукт печатную версию. Описание программы по ГОСТ
идёт Заказчику в печать; README и код-ревью остаются Markdown-документами.
Флаг влияет и на регистрацию собственных выводов: .docx исключается из анализа
только для продуктов, которые его действительно создают. Умолчание True
сохраняет поведение профилей, где поле не задано.

required_facts — обязательные разделы ДОСЬЕ для продукта. Пустой раздел
означает «не собиралось», а не «проверено — нет». Исследователь добирает
недостающие инструменты вместо завершения; main.py объявляет пробелы
перед планированием и в итоге прогона. Имена проверяются против FACT_SECTIONS
при загрузке — опечатка выявляется на старте, а не в момент генерации секции.

needs: documentation — роли, которые физически не могут быть написаны из кода
(технические средства, условия применения, назначение системы).
needs: graph — детерминированные связи модулей, состав ядра и внешние
библиотеки по модулям; заменяет догадки модели о взаимодействиях.

llm_profile в RolePolicy и SectionSpec назначает профиль параметров LLM по
ролям; plan_profile и default_section_profile в ProductProfile задают умолчания.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

from dossier import FACT_TYPES

try:                                    # доступно после правок dossier.py
    from dossier import FACT_SECTIONS
except ImportError:                     # запасной вариант для старой версии
    FACT_SECTIONS = FACT_TYPES


@dataclass
class OutlineNode:
    """Узел каркаса документа: номер, заголовок, роль, вложенные узлы."""
    number: str
    title: str
    role: Optional[str] = None
    children: List["OutlineNode"] = field(default_factory=list)
    is_appendix: bool = False
    heading_level: int = 2
    tables: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {"number": self.number, "title": self.title, "role": self.role,
                "children": [c.to_dict() for c in self.children],
                "is_appendix": self.is_appendix, "heading_level": self.heading_level,
                "tables": self.tables}

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "OutlineNode":
        return cls(
            number=str(d["number"]), title=str(d["title"]),
            role=d.get("role"),
            children=[cls.from_dict(c) for c in d.get("children", [])],
            is_appendix=bool(d.get("is_appendix", False)),
            heading_level=int(d.get("heading_level", 2)),
            tables=list(d.get("tables", [])),
        )

    def walk(self) -> List["OutlineNode"]:
        """Плоский список всех узлов в порядке обхода (DFS)."""
        out = [self]
        for child in self.children:
            out.extend(child.walk())
        return out

    def leaf_roles(self) -> List[str]:
        """Роли листовых узлов (тех, что требуют контента от модели)."""
        if not self.children and self.role:
            return [self.role]
        out = []
        for child in self.children:
            out.extend(child.leaf_roles())
        return out


@dataclass
class RolePolicy:
    """Политика роли: задаётся профилем, модель не может её ослабить."""
    needs: List[str] = field(default_factory=list)
    min_chars: int = 400
    citations: bool = False
    mermaid: Optional[str] = None
    description: str = ""
    depends_on: List[str] = field(default_factory=list)
    tables: List[str] = field(default_factory=list)
    llm_profile: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {"needs": self.needs, "min_chars": self.min_chars,
                "citations": self.citations, "mermaid": self.mermaid,
                "description": self.description, "depends_on": self.depends_on,
                "tables": self.tables, "llm_profile": self.llm_profile}

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "RolePolicy":
        return cls(
            needs=[n for n in d.get("needs", []) if n in FACT_TYPES],
            min_chars=int(d.get("min_chars", 400)),
            citations=bool(d.get("citations", False)),
            mermaid=d.get("mermaid"),
            description=str(d.get("description", "")),
            depends_on=list(d.get("depends_on", [])),
            tables=list(d.get("tables", [])),
            llm_profile=d.get("llm_profile"),
        )


@dataclass
class SectionSpec:
    """
    Секция документа. depends_on задаёт зависимости конкретной секции:
    по ним генератор отбирает выжимки готовых секций для контекста.
    Порядок ГЕНЕРАЦИИ определяется зависимостями ролей (generation_order).
    """
    id: str
    title: str
    role: str = "generic"
    goal: str = ""
    needs: List[str] = field(default_factory=list)
    min_chars: int = 400
    mermaid: Optional[str] = None
    citations: bool = False
    tables: List[str] = field(default_factory=list)
    heading_base_level: int = 3
    llm_profile: Optional[str] = None
    depends_on: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {"id": self.id, "title": self.title, "role": self.role,
                "goal": self.goal, "needs": self.needs,
                "min_chars": self.min_chars, "mermaid": self.mermaid,
                "citations": self.citations, "tables": self.tables,
                "heading_base_level": self.heading_base_level,
                "llm_profile": self.llm_profile,
                "depends_on": self.depends_on}

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "SectionSpec":
        return cls(
            id=str(d["id"]), title=str(d["title"]),
            role=str(d.get("role", "generic")), goal=str(d.get("goal", "")),
            needs=[n for n in d.get("needs", []) if n in FACT_TYPES],
            min_chars=int(d.get("min_chars", 400)),
            mermaid=d.get("mermaid"), citations=bool(d.get("citations", False)),
            tables=list(d.get("tables", [])),
            heading_base_level=int(d.get("heading_base_level", 3)),
            llm_profile=d.get("llm_profile"),
            depends_on=[str(x) for x in (d.get("depends_on") or [])],
        )


@dataclass
class ProductProfile:
    key: str
    output_file: str
    title: str
    style_prompt: str
    plan_prompt: str
    section_prompt: str
    explore_task: str
    roles: Dict[str, RolePolicy] = field(default_factory=dict)
    required_roles: List[str] = field(default_factory=list)
    role_order: List[str] = field(default_factory=list)
    fallback_sections: List[SectionSpec] = field(default_factory=list)
    max_sections: int = 12
    min_sections: int = 3
    allow_extra_roles: bool = True
    section_max_chars: int = 6000
    retries: int = 2
    language: str = "ru"
    document_outline: List[OutlineNode] = field(default_factory=list)
    plan_profile: Optional[str] = None
    default_section_profile: Optional[str] = None
    # Обязательные разделы досье. Пусто — действует умолчание исследователя.
    required_facts: List[str] = field(default_factory=list)
    # Печатная версия: ГОСТ-описание идёт в печать, README и ревью — нет.
    generate_docx: bool = True

    def policy(self, role: str) -> RolePolicy:
        return self.roles.get(role, RolePolicy())

    def fallback_for_role(self, role: str) -> Optional[SectionSpec]:
        return next((s for s in self.fallback_sections if s.role == role), None)

    def facts_for_role(self, role: str) -> List[str]:
        """Разделы досье, запрошенные политикой роли (для диагностики пробелов)."""
        return list(dict.fromkeys(self.policy(role).needs))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "key": self.key, "output_file": self.output_file, "title": self.title,
            "style_prompt": self.style_prompt, "plan_prompt": self.plan_prompt,
            "section_prompt": self.section_prompt, "explore_task": self.explore_task,
            "roles": {r: p.to_dict() for r, p in self.roles.items()},
            "required_roles": self.required_roles, "role_order": self.role_order,
            "fallback_sections": [s.to_dict() for s in self.fallback_sections],
            "max_sections": self.max_sections, "min_sections": self.min_sections,
            "allow_extra_roles": self.allow_extra_roles,
            "section_max_chars": self.section_max_chars,
            "retries": self.retries, "language": self.language,
            "document_outline": [n.to_dict() for n in self.document_outline],
            "plan_profile": self.plan_profile,
            "default_section_profile": self.default_section_profile,
            "required_facts": self.required_facts,
            "generate_docx": self.generate_docx,
        }

    @classmethod
    def from_dict(cls, key: str, d: Dict[str, Any]) -> "ProductProfile":
        roles = {r: RolePolicy.from_dict(p) for r, p in d.get("roles", {}).items()}
        fallback = [SectionSpec.from_dict(s) for s in d.get("fallback_sections", [])]
        outline = [OutlineNode.from_dict(n) for n in d.get("document_outline", [])]

        # Политика роли применяется к резервным секциям (единый источник правил)
        for s in fallback:
            pol = roles.get(s.role)
            if pol:
                s.citations = pol.citations
                s.mermaid = pol.mermaid
                s.tables = list(pol.tables)
                s.llm_profile = pol.llm_profile
                if not s.needs:
                    s.needs = list(pol.needs)
                if not s.depends_on:
                    s.depends_on = list(pol.depends_on)
                s.min_chars = max(s.min_chars, pol.min_chars)

        order = d.get("role_order") or list(dict.fromkeys(s.role for s in fallback))

        # Имена разделов сохраняются как есть — проверка в load_profiles,
        # чтобы опечатка давала понятную ошибку, а не молча исчезала из перечня.
        required_facts = [str(x).strip() for x in (d.get("required_facts") or [])
                          if str(x).strip()]

        return cls(
            key=key, output_file=d["output_file"], title=d.get("title", key),
            style_prompt=d["style_prompt"], plan_prompt=d["plan_prompt"],
            section_prompt=d["section_prompt"], explore_task=d["explore_task"],
            roles=roles, required_roles=list(d.get("required_roles", [])),
            role_order=order, fallback_sections=fallback,
            max_sections=int(d.get("max_sections", 12)),
            min_sections=int(d.get("min_sections", 3)),
            allow_extra_roles=bool(d.get("allow_extra_roles", True)),
            section_max_chars=int(d.get("section_max_chars", 6000)),
            retries=int(d.get("retries", 2)), language=d.get("language", "ru"),
            document_outline=outline,
            plan_profile=d.get("plan_profile"),
            default_section_profile=d.get("default_section_profile"),
            required_facts=list(dict.fromkeys(required_facts)),
            generate_docx=bool(d.get("generate_docx", True)),
        )


def load_profiles(path: str = "profiles.yaml") -> Dict[str, ProductProfile]:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    products = raw.get("products", {})
    if not products:
        raise ValueError(f"В {path} не определён ни один продукт (секция products)")

    profiles: Dict[str, ProductProfile] = {}
    for key, d in products.items():
        # Печатная версия: bool("false") == True, поэтому строка в кавычках
        # молча включила бы DOCX. Тип проверяется ДО приведения.
        if "generate_docx" in d and not isinstance(d["generate_docx"], bool):
            raise ValueError(
                f"Профиль '{key}': generate_docx должен быть логическим "
                f"(true/false без кавычек), получено {d['generate_docx']!r}")

        p = ProductProfile.from_dict(key, d)
        if not p.fallback_sections:
            raise ValueError(f"Профиль '{key}': пустой fallback_sections")

        missing = [r for r in p.required_roles if p.fallback_for_role(r) is None]
        if missing:
            raise ValueError(f"Профиль '{key}': обязательные роли {missing} "
                             f"не покрыты fallback-секциями — план был бы точкой отказа")

        # Имена обязательных разделов должны быть известны досье
        unknown_facts = [f for f in p.required_facts if f not in FACT_SECTIONS]
        if unknown_facts:
            raise ValueError(
                f"Профиль '{key}': неизвестные разделы досье в required_facts: "
                f"{unknown_facts}. Допустимы: {', '.join(sorted(FACT_SECTIONS))}")

        # needs ролей фильтруются FACT_TYPES молча — это опасно, потому что
        # опечатка лишает роль источника фактов. Объявляем явно.
        for role_name, raw_policy in (d.get("roles") or {}).items():
            declared = [str(n) for n in (raw_policy.get("needs") or [])]
            dropped = [n for n in declared if n not in FACT_TYPES]
            if dropped:
                raise ValueError(
                    f"Профиль '{key}', роль '{role_name}': неизвестные типы фактов "
                    f"в needs: {dropped}. Допустимы: {', '.join(FACT_TYPES)}")

        if p.document_outline:
            errors = _validate_outline(p)
            if errors:
                raise ValueError(f"Профиль '{key}': {'; '.join(errors)}")

        profiles[key] = p
    return profiles


def _validate_outline(profile: ProductProfile) -> List[str]:
    """Проверяет целостность каркаса документа."""
    errors: List[str] = []
    all_nodes = []
    for node in profile.document_outline:
        all_nodes.extend(node.walk())

    numbers = [n.number for n in all_nodes]
    dupes = [n for n in numbers if numbers.count(n) > 1]
    if dupes:
        errors.append(f"дублирующиеся номера: {sorted(set(dupes))}")

    declared_roles = set(profile.roles.keys()) | {"generic"}
    for node in all_nodes:
        if node.role and node.role not in declared_roles:
            errors.append(f"узел '{node.number}' ссылается на необъявленную роль '{node.role}'")

    leaf_roles = set()
    for node in all_nodes:
        leaf_roles.update(node.leaf_roles())
    missing = set(profile.required_roles) - leaf_roles
    if missing:
        errors.append(f"обязательные роли не покрыты каркасом: {sorted(missing)}")
    return errors


def generation_order(sections: List[SectionSpec],
                     profile: ProductProfile) -> List[SectionSpec]:
    """
    Топологический порядок ГЕНЕРАЦИИ по depends_on ролей.

    Если профиль имеет каркас, порядок определяется обходом каркаса (DFS),
    но с учётом зависимостей: узел генерируется только после всех depends_on.
    Без каркаса — прежнее поведение.
    """
    deps = {r: set(p.depends_on) for r, p in profile.roles.items()}

    if profile.document_outline:
        outline_roles = []
        for node in profile.document_outline:
            for leaf_node in node.walk():
                if leaf_node.role and leaf_node.role not in outline_roles:
                    outline_roles.append(leaf_node.role)

        remaining = list(sections)
        out: List[SectionSpec] = []
        while remaining:
            remaining_roles = {s.role for s in remaining}
            ready = [s for s in remaining
                     if not (deps.get(s.role, set()) & remaining_roles)]
            if not ready:
                out.extend(remaining)
                break

            def order_key(s):
                try:
                    return outline_roles.index(s.role)
                except ValueError:
                    return len(outline_roles)

            ready.sort(key=order_key)
            s = ready[0]
            remaining.remove(s)
            out.append(s)
        return out

    remaining = list(sections)
    out: List[SectionSpec] = []
    while remaining:
        remaining_roles = {s.role for s in remaining}
        ready = [s for s in remaining if not (deps.get(s.role, set()) & remaining_roles)]
        if not ready:
            out.extend(remaining)
            break
        s = ready[0]
        remaining.remove(s)
        out.append(s)
    return out
