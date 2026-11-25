"""
planner.py — планирование документа (этап 3.1 + правки уровня 1).

Один малый LLM-вызов (kind="plan") → JSON-план → детерминированная нормализация.
Профиль задаёт ОБЯЗАТЕЛЬНЫЕ РОЛИ и политику; модель выбирает декомпозицию.
Непокрытая обязательная роль восполняется fallback-секцией этой роли.
При любом сбое — полный fallback-план профиля. План не является точкой отказа.

ПРАВКИ УРОВНЯ 1 — качество свидетельств:
  1.1 Метрика модуля называется однозначно: «функций модуля» и «методов».
      Прежняя строка «функций: 0» читалась моделью как «классы пустые» и породила
      шесть ложных секций о незавершённых прототипах. Классы dataclass/enum
      помечаются явно — отсутствие методов у них норма, а не дефект.
  1.2 Пробелы в свидетельствах объявляются модели ДО выбора декомпозиции.
      Пустой раздел означает «не собиралось», а не «проверено — нет».
      Секции, утверждающие об отсутствии чего-либо по пустому разделу,
      отклоняются при нормализации; если пробел делает роль недоказуемой,
      её цель дополняется требованием опираться на имеющиеся факты.
      Перечень непокрытых разделов сохраняется в плане и попадает в кэш.
  1.3 В контекст планировщика добавляется сводка проектной документации:
      заголовки и извлечённые требования. Роли о технических средствах и
      условиях применения получают источник, невыводимый из кода.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from jinja2 import Template
from rich.console import Console

from dossier import Dossier, FACT_TYPES, SECTION_LABELS, SECTION_TOOLS
from llm import LLMClient, StopReason
from profiles import ProductProfile, SectionSpec

console = Console()

# Разделы, без которых нельзя утверждать об отсутствии сущностей.
# Ключ — раздел досье, значение — слова-маркеры темы в заголовке/цели секции.
ABSENCE_TOPICS: Dict[str, Tuple[str, ...]] = {
    "interfaces": ("точк", "вход", "вызов", "запуск", "загрузк", "cli", "main"),
    "dataflow": ("данн", "ввод", "вывод", "входн", "выходн", "формат", "кодировк"),
    "datafiles": ("конфиг", "настройк", "параметр", "yaml", "json"),
    "environment": ("сред", "окружен", "зависимост", "сетев", "внешн", "интеграц"),
    "documentation": ("требован", "техническ", "средств", "применени", "назначен"),
    "excerpts": ("реализац", "метод", "алгоритм", "логик", "тело функц"),
    "modules": ("модул", "класс", "структур", "состав"),
}

# Формулировки, которыми секция заявляет об отсутствии чего-либо.
ABSENCE_RX = re.compile(
    r"(отсутстви\w*|отсутству\w*|нет\s+(?:точек|данных|файлов|модулей|классов|"
    r"методов|функций|тестов|документац\w*|реализац\w*|зависимост\w*)|"
    r"не\s+(?:обнаружен\w*|найден\w*|реализован\w*|определен\w*|определён\w*|"
    r"существу\w*|имеет\w*|содержит\w*)|"
    r"незавершённ\w*|незавершенн\w*|пусты\w+\s+(?:класс|каркас|оболочк)|"
    r"без\s+(?:методов|функций|реализации|тел))",
    re.IGNORECASE)


class PlanSource:
    LLM = "llm"
    FALLBACK = "fallback"
    CACHE = "cache"


@dataclass
class Plan:
    product: str
    sections: List[SectionSpec]
    source: str = PlanSource.FALLBACK
    detail: str = ""
    created_at: str = field(
        default_factory=lambda: datetime.now().isoformat(timespec="seconds"))
    # Правка 1.2: разделы досье, которые не собирались на момент планирования
    missing_facts: List[str] = field(default_factory=list)

    @property
    def fingerprint(self) -> str:
        """
        Отпечаток зависит и от состава секций, и от полноты свидетельств:
        после добора пробелов план должен пересобираться, а не браться из кэша.
        """
        payload = json.dumps({"sections": [s.to_dict() for s in self.sections],
                              "missing_facts": sorted(self.missing_facts)},
                             ensure_ascii=False, sort_keys=True)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]

    def titles(self) -> List[str]:
        return [s.title for s in self.sections]

    def roles_covered(self) -> List[str]:
        return list(dict.fromkeys(s.role for s in self.sections))

    def to_dict(self) -> Dict[str, Any]:
        return {"product": self.product, "source": self.source, "detail": self.detail,
                "created_at": self.created_at, "fingerprint": self.fingerprint,
                "roles_covered": self.roles_covered(),
                "missing_facts": self.missing_facts,
                "sections": [s.to_dict() for s in self.sections]}

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2),
                        encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "Plan":
        d = json.loads(path.read_text(encoding="utf-8"))
        return cls(product=d["product"],
                   sections=[SectionSpec.from_dict(s) for s in d["sections"]],
                   source=d.get("source", PlanSource.CACHE),
                   detail=d.get("detail", ""), created_at=d.get("created_at", ""),
                   missing_facts=list(d.get("missing_facts", [])))


class Planner:
    def __init__(self, llm: LLMClient, config: Dict[str, Any],
                 log_path: Optional[Path] = None):
        self.llm = llm
        pcfg = config.get("planner", {}) or {}
        self.enabled = bool(pcfg.get("enabled", True))
        self.max_attempts = int(pcfg.get("max_attempts", 2))
        # Правка 1.2: отклонять секции об отсутствии при пустом разделе фактов
        self.reject_absence_claims = bool(pcfg.get("reject_absence_claims", True))
        self.docs_brief_chars = int(pcfg.get("docs_brief_chars", 1200))
        self.log_path = Path(log_path or config.get("paths", {}).get(
            "planner_log", "var/planner.log"))
        self.log_path.parent.mkdir(parents=True, exist_ok=True)

    def _log(self, msg: str) -> None:
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}\n")

    async def plan(self, profile: ProductProfile, dossier: Dossier) -> Plan:
        required = list(getattr(profile, "required_facts", []) or [])
        gaps = dossier.missing(required) if required else []

        fallback = self._fallback_plan(profile, dossier, gaps)
        if not self.enabled:
            console.print("[dim]Планировщик LLM отключён — план профиля[/dim]")
            return self._mark(fallback, PlanSource.FALLBACK, "planner disabled")

        template = self._load(profile.plan_prompt)
        if template is None:
            return self._mark(fallback, PlanSource.FALLBACK, "plan prompt missing")

        if gaps:
            labels = ", ".join(SECTION_LABELS.get(k, k) for k in gaps)
            console.print(f"[yellow]⚠ Планирование при неполных свидетельствах: "
                          f"{labels}[/yellow]")
            self._log(f"GAPS: {gaps}")

        prompt = Template(template).render(
            product_title=profile.title,
            repo_summary=dossier.summary(),
            modules_list=self._modules_brief(dossier),
            fact_types=", ".join(FACT_TYPES),
            roles_catalog=self._roles_catalog(profile),
            required_roles=", ".join(profile.required_roles),
            max_sections=profile.max_sections,
            min_sections=profile.min_sections,
            allow_extra="да" if profile.allow_extra_roles else "нет",
            language=profile.language,
            # Правки 1.2–1.3: новые переменные шаблона. Старые промпты их
            # не используют — рендер остаётся совместимым.
            evidence_gaps=self._gaps_block(gaps),
            docs_brief=self._docs_brief(dossier, self.docs_brief_chars),
            available_facts=", ".join(k for k in FACT_TYPES if dossier.has_facts(k)),
        )

        last_detail = ""
        for attempt in range(1, self.max_attempts + 1):
            res = await self.llm.complete([{"role": "user", "content": prompt}], kind="plan")
            self._log(f"attempt {attempt}: stop={res.stop_reason.value} "
                      f"chars={res.chars} detail={res.detail}")
            if res.stop_reason != StopReason.DONE:
                last_detail = f"{res.stop_reason.value}: {res.detail}"
                console.print(f"[yellow]⚠ План: {last_detail} "
                              f"({attempt}/{self.max_attempts})[/yellow]")
                continue

            candidate, notes = self._normalize(res.text, profile, dossier, gaps)
            if candidate is not None:
                console.print(f"[green]✅ План от LLM: {len(candidate.sections)} секций, "
                              f"роли {candidate.roles_covered()}[/green]")
                for s in candidate.sections:
                    console.print(f"   • [{s.role}] {s.title}", markup=False)
                if notes:
                    console.print(f"[dim]нормализация: {'; '.join(notes)}[/dim]")
                self._log(f"LLM plan accepted: {candidate.titles()} notes={notes}")
                return self._mark(candidate, PlanSource.LLM,
                                  f"attempt {attempt}"
                                  + ("; " + "; ".join(notes) if notes else ""))

            last_detail = "; ".join(notes)
            console.print(f"[yellow]⚠ План отклонён: {last_detail} "
                          f"({attempt}/{self.max_attempts})[/yellow]")
            self._log(f"rejected: {last_detail} | raw={res.text[:400]}")

        console.print(f"[yellow]⚠ Fallback-план профиля ({len(fallback.sections)} секций). "
                      f"Причина: {last_detail}[/yellow]")
        return self._mark(fallback, PlanSource.FALLBACK, last_detail or "attempts exhausted")

    # ── fallback и нормализация ──────────────────────────────

    def _fallback_plan(self, profile: ProductProfile, dossier: Dossier,
                       gaps: List[str]) -> Plan:
        specs = [SectionSpec.from_dict(s.to_dict()) for s in profile.fallback_sections]
        specs = self._apply_evidence_limits(specs, dossier, gaps)
        return Plan(product=profile.key, sections=specs, missing_facts=list(gaps))

    @staticmethod
    def _mark(plan: Plan, source: str, detail: str) -> Plan:
        plan.source, plan.detail = source, detail
        return plan

    def _normalize(self, text: str, profile: ProductProfile, dossier: Dossier,
                   gaps: List[str]) -> Tuple[Optional[Plan], List[str]]:
        notes: List[str] = []
        data = self._extract_json(text)
        if data is None:
            return None, ["не найден валидный JSON"]
        raw = data.get("sections")
        if not isinstance(raw, list) or not raw:
            return None, ["поле sections отсутствует или пусто"]

        by_id = {s.id: s for s in profile.fallback_sections}
        specs: List[SectionSpec] = []
        seen: Set[str] = set()

        for i, item in enumerate(raw):
            if not isinstance(item, dict):
                notes.append(f"элемент {i}: не объект")
                continue
            sid = re.sub(r"[^a-zA-Z0-9_\-]", "", str(item.get("id", "")).strip())[:40]
            title = str(item.get("title", "")).strip()[:120]
            if not sid or not title:
                notes.append(f"элемент {i}: нет id/title")
                continue
            if sid in seen:
                notes.append(f"дубль id '{sid}' пропущен")
                continue

            base = by_id.get(sid)
            role = str(item.get("role") or (base.role if base else "generic")).strip()
            if role not in profile.roles:
                if not profile.allow_extra_roles:
                    notes.append(f"'{sid}': роль '{role}' вне каталога — пропущена")
                    continue
                role = "generic"
            pol = profile.policy(role)

            goal = str(item.get("goal") or (base.goal if base else ""))[:600]

            # Правка 1.2: утверждение об отсутствии при пустом разделе фактов
            if self.reject_absence_claims:
                blocked = self._absence_conflict(title, goal, dossier, gaps)
                if blocked:
                    labels = ", ".join(SECTION_LABELS.get(k, k) for k in blocked)
                    notes.append(f"'{sid}': утверждение об отсутствии при несобранных "
                                 f"разделах ({labels}) — пропущена")
                    self._log(f"ABSENCE REJECTED {sid}: {blocked} | {title}")
                    continue

            seen.add(sid)
            needs = [n for n in item.get("needs", []) if n in FACT_TYPES]
            if not needs:
                needs = list(pol.needs) or (list(base.needs) if base else ["modules"])
                notes.append(f"'{sid}': needs подставлены по политике роли")

            specs.append(SectionSpec(
                id=sid, title=title, role=role, goal=goal, needs=needs,
                min_chars=max(int(item.get("min_chars", 0) or 0), pol.min_chars),
                # Политика proof/diagram — только из профиля, модель её не ослабляет
                citations=pol.citations, mermaid=pol.mermaid, tables=list(pol.tables),
                llm_profile=pol.llm_profile,
            ))

        # Обязательные роли восполняются детерминированно
        covered = {s.role for s in specs}
        for role in profile.required_roles:
            if role not in covered:
                fb = profile.fallback_for_role(role)
                if fb and fb.id not in seen:
                    specs.append(SectionSpec.from_dict(fb.to_dict()))
                    seen.add(fb.id)
                    covered.add(role)
                    notes.append(f"обязательная роль '{role}' восполнена из профиля")

        # Правка 1.2: цели секций ограничиваются имеющимися свидетельствами
        specs, limit_notes = self._apply_evidence_limits(specs, dossier, gaps, True)
        notes.extend(limit_notes)

        # Порядок: по role_order, внутри роли — порядок модели
        order = {r: i for i, r in enumerate(profile.role_order)}
        specs.sort(key=lambda s: order.get(s.role, len(order)))

        if len(specs) > profile.max_sections:
            kept: List[SectionSpec] = []
            for role in profile.required_roles:
                cand = next((s for s in specs if s.role == role), None)
                if cand:
                    kept.append(cand)
            for s in specs:
                if len(kept) >= profile.max_sections:
                    break
                if s not in kept:
                    kept.append(s)
            specs = sorted(kept, key=lambda s: order.get(s.role, len(order)))
            notes.append(f"усечено до max_sections={profile.max_sections}")

        if len(specs) < profile.min_sections:
            return None, notes + [f"секций {len(specs)} < минимума {profile.min_sections}"]
        missing = [r for r in profile.required_roles if r not in {s.role for s in specs}]
        if missing:
            return None, notes + [f"обязательные роли не покрыты: {missing}"]

        return Plan(product=profile.key, sections=specs,
                    missing_facts=list(gaps)), notes

    # ── правка 1.2: работа с пробелами свидетельств ──────────

    @staticmethod
    def _absence_conflict(title: str, goal: str, dossier: Dossier,
                          gaps: List[str]) -> List[str]:
        """
        Возвращает разделы, по которым секция заявляет об отсутствии,
        хотя соответствующие факты не собирались.

        Пустой раздел — это «неизвестно», а не «нет». Утверждать об отсутствии
        по нему нельзя: именно так появились секции «отсутствие точек входа»
        при нуле собранных интерфейсов.
        """
        text = f"{title} {goal}"
        if not ABSENCE_RX.search(text):
            return []
        low = text.lower()
        blocked: List[str] = []
        for kind in gaps:
            markers = ABSENCE_TOPICS.get(kind, ())
            if any(m in low for m in markers):
                blocked.append(kind)
        # Общая формулировка об отсутствии при любых пробелах тоже недостоверна
        if not blocked and gaps and re.search(r"отсутстви\w*|не\s+обнаружен\w*", low):
            blocked = list(gaps)
        return blocked

    def _apply_evidence_limits(self, specs: List[SectionSpec], dossier: Dossier,
                               gaps: List[str],
                               with_notes: bool = False
                               ) -> Any:
        """
        Дополняет цель секции указанием на несобранные разделы, если её needs
        их затрагивают. Модель получает границу данных вместе с заданием,
        а не только в контексте фактов.
        """
        notes: List[str] = []
        if not gaps:
            return (specs, notes) if with_notes else specs
        gap_set = set(gaps)
        for s in specs:
            touched = [k for k in s.needs if k in gap_set]
            if not touched:
                continue
            labels = ", ".join(SECTION_LABELS.get(k, k) for k in touched)
            addition = (f" ГРАНИЦА ДАННЫХ: не собирались — {labels}. "
                        f"Об отсутствии чего-либо по этим разделам не утверждай; "
                        f"при нехватке сведений используй [УТОЧНИТЬ].")
            if addition.strip() not in s.goal:
                s.goal = (s.goal + addition)[:900]
                if with_notes:
                    notes.append(f"'{s.id}': цель ограничена по несобранным разделам")
        return (specs, notes) if with_notes else specs

    @staticmethod
    def _gaps_block(gaps: List[str]) -> str:
        if not gaps:
            return ""
        lines = ["ПРОБЕЛЫ В СВИДЕТЕЛЬСТВАХ (разделы НЕ собирались):"]
        for k in gaps:
            lines.append(f"- {SECTION_LABELS.get(k, k)} — инструмент "
                         f"{SECTION_TOOLS.get(k, '?')}")
        lines.append("Пустой раздел означает «неизвестно», а не «отсутствует». "
                     "НЕ создавай секций, утверждающих об отсутствии чего-либо "
                     "по этим разделам. Строй декомпозицию на имеющихся фактах.")
        return "\n".join(lines)

    # ── вспомогательное ──────────────────────────────────────

    @staticmethod
    def _extract_json(text: str) -> Optional[Dict]:
        t = text.strip()
        fenced = re.match(r"^```(?:json)?\s*(.*?)\s*```$", t, re.DOTALL)
        if fenced:
            t = fenced.group(1).strip()
        depth, start = 0, -1
        in_str = esc = False
        for i, ch in enumerate(t):
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
                continue
            if ch == '"':
                in_str = True
            elif ch == "{":
                if depth == 0:
                    start = i
                depth += 1
            elif ch == "}" and depth > 0:
                depth -= 1
                if depth == 0 and start >= 0:
                    try:
                        obj = json.loads(t[start:i + 1])
                        if isinstance(obj, dict):
                            return obj
                    except json.JSONDecodeError:
                        pass
                    start = -1
        return None

    @staticmethod
    def _load(path: str) -> Optional[str]:
        p = Path(path)
        return p.read_text(encoding="utf-8").strip() if p.is_file() else None

    @staticmethod
    def _roles_catalog(profile: ProductProfile) -> str:
        lines = []
        for role, pol in profile.roles.items():
            req = " (ОБЯЗАТЕЛЬНА)" if role in profile.required_roles else ""
            needs = ", ".join(pol.needs) or "—"
            lines.append(f"  {role}{req}: {pol.description} [факты: {needs}]")
        return "\n".join(lines)

    @staticmethod
    def _modules_brief(dossier: Dossier, limit: int = 25) -> str:
        """
        Правка 1.1: однозначные метрики. Прежнее «функций: N» означало функции
        уровня модуля и читалось как «в классах нет методов».
        """
        mods = sorted(dossier.modules.values(), key=lambda m: -m.loc)[:limit]
        if not mods:
            return "(модули не изучены)"
        lines = []
        for m in mods:
            composition = getattr(m, "composition", None)
            if callable(composition):
                metric = composition()
            else:
                methods = sum(len(c.methods) for c in m.classes)
                metric = (f"классов {len(m.classes)}; функций модуля "
                          f"{len(m.functions)}; методов в классах {methods}")
            line = f"- {m.path} ({m.loc} строк, {metric})"
            marks = []
            for c in m.classes:
                if getattr(c, "is_dataclass", False):
                    marks.append(f"{c.name}:dataclass")
                elif getattr(c, "is_enum", False):
                    marks.append(f"{c.name}:enum")
            if marks:
                line += " [" + ", ".join(marks[:6]) + "]"
            lines.append(line)
        lines.append("Примечание: «функций модуля» — функции верхнего уровня; "
                     "методы классов считаются отдельно. Классы dataclass и enum "
                     "не имеют методов по назначению — это не дефект.")
        return "\n".join(lines)

    @staticmethod
    def _docs_brief(dossier: Dossier, max_chars: int = 1200) -> str:
        """
        Правка 1.3: сводка проектной документации для планировщика.
        Требования к техническим средствам невыводимы из кода — планировщик
        должен видеть, что источник существует, прежде чем ставить такую роль.
        """
        docs = getattr(dossier, "documentation", None)
        if docs is None or not getattr(docs, "files", None):
            return "(проектная документация не собрана)"
        lines = [f"Документы: {len(docs.files)}"]
        used = len(lines[0])
        for info in docs.files[:8]:
            ln = f"- {info['path']} ({info.get('lines', 0)} строк)"
            heads = [h.get("title", "") for h in info.get("headings", [])[:4]]
            if heads:
                ln += ": " + "; ".join(heads)
            if used + len(ln) > max_chars:
                break
            lines.append(ln)
            used += len(ln)
        reqs = getattr(docs, "requirements", []) or []
        if reqs:
            cats: Dict[str, int] = {}
            for r in reqs:
                cats[str(r.get("category", "прочее"))] = \
                    cats.get(str(r.get("category", "прочее")), 0) + 1
            ln = "Извлечённые требования: " + ", ".join(
                f"{k} ({v})" for k, v in sorted(cats.items(), key=lambda x: -x[1]))
            if used + len(ln) <= max_chars:
                lines.append(ln)
        return "\n".join(lines)
