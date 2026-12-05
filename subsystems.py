"""
subsystems.py — построение карты подсистем (этап 11).

Агрегирует модули в функциональные блоки для крупноблочного описания программы.
Адресат — Заказчик, поэтому наименования подсистем функциональные, на русском
языке, а не имена файлов или классов.

Модель данных (Subsystem, SubsystemMap) определена в dossier.py: слой данных
не зависит от слоя построения. Здесь только логика агрегации и валидации.
Для совместимости с кодом, импортирующим эти классы из subsystems, оба имени
реэкспортируются.

Карта не является точкой отказа: при сбое модели применяется детерминированная
группировка по каталогам, для плоской структуры — по уровням графа зависимостей.
Обе части диагностики (причина обращения к резерву и основание группировки)
сохраняются в detail, чтобы в приложении к документу по ГОСТ было видно,
как построена карта.

P2: вид вызова передаётся явно как kind="subsystems", что позволяет
телеметрии и резолверу профилей отличать этот вызов от plan.
"""
from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from rich.console import Console

from dossier import Dossier, Subsystem, SubsystemMap
from llm import LLMClient, StopReason

console = Console()

CYRILLIC_RX = re.compile(r"[А-Яа-яЁё]")
IDENTIFIER_RX = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
# FILE_NAME_RX = re.compile(r"[\w\-]+\.[A-Za-z0-9]{1,6}")
FILE_NAME_RX = re.compile(r"[\w\-]+\.[A-Za-z][A-Za-z0-9]{0,5}")

MIN_SUBSYSTEMS = 2
MAX_SUBSYSTEMS = 12
MAX_MODULES_PER_SUBSYSTEM = 40


# ── вспомогательное ──────────────────────────────────────────

def _module_graph(dossier: Dossier) -> Dict[str, set]:
    """Граф зависимостей между изученными модулями по их импортам."""
    known = set(dossier.modules)
    stems = {Path(m).stem: m for m in known}
    graph: Dict[str, set] = {m: set() for m in known}
    for path, mod in dossier.modules.items():
        for imp in mod.imports:
            names = re.findall(r"[A-Za-z_][A-Za-z0-9_.]*", imp)
            for name in names:
                head = name.split(".")[0]
                target = stems.get(head)
                if target and target != path:
                    graph[path].add(target)
    return graph


def _levels(graph: Dict[str, set]) -> Dict[str, int]:
    """Уровень модуля = длина наибольшей цепочки зависимостей до него."""
    depth: Dict[str, int] = {}
    visiting: set = set()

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


def _functional_name(modules: List[str], dossier: Dossier) -> str:
    """Функциональное наименование группы из назначений её модулей."""
    docs = [dossier.modules[m].doc for m in modules if m in dossier.modules]
    words: List[str] = []
    for doc in docs:
        first = re.sub(r"^[^\s]+\.py\s*[—-]\s*", "", doc.strip())
        first = re.split(r"[.—\n(]", first)[0]
        for w in re.findall(r"[А-Яа-яЁё]{4,}", first):
            low = w.lower()
            if low not in words:
                words.append(low)
            if len(words) >= 3:
                break
        if len(words) >= 3:
            break
    if words:
        return "Подсистема " + " ".join(words[:3])
    return "Подсистема обработки данных"


# ── построитель карты ────────────────────────────────────────

class SubsystemMapper:
    def __init__(self, llm: Optional[LLMClient], config: Dict[str, Any],
                 log_path: Optional[Path] = None):
        scfg = config.get("subsystems", {})
        self.enabled = scfg.get("enabled", True)
        self.max_attempts = scfg.get("max_attempts", 2)
        self.min_subsystems = int(scfg.get("min_subsystems", MIN_SUBSYSTEMS))
        self.max_subsystems = int(scfg.get("max_subsystems", MAX_SUBSYSTEMS))
        self.llm = llm
        self.log_path = Path(log_path or config.get("paths", {}).get(
            "subsystems_log", "var/subsystems.log"))
        self.log_path.parent.mkdir(parents=True, exist_ok=True)

    def _log(self, msg: str) -> None:
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}\n")

    async def map(self, dossier: Dossier) -> SubsystemMap:
        modules = sorted(dossier.modules)
        if not modules:
            return SubsystemMap([], "fallback", "модули не изучены")

        fallback = self._fallback(dossier)
        if not self.enabled or self.llm is None:
            return self._mark(fallback, "fallback",
                              self._reason("построитель отключён", fallback))

        prompt = self._prompt(dossier)
        last = ""
        feedback = ""
        for attempt in range(1, self.max_attempts + 1):
            # P2: явный вид вызова — отличается от kind="plan" планировщика
            res = await self.llm.complete(
                [{"role": "user", "content": prompt + feedback}], kind="subsystems")
            self._log(f"attempt {attempt}: stop={res.stop_reason.value} "
                      f"chars={res.chars} detail={res.detail}")
            if res.stop_reason != StopReason.DONE:
                last = f"{res.stop_reason.value}: {res.detail}"
                console.print(f"[yellow]⚠ Карта подсистем: {last} "
                              f"({attempt}/{self.max_attempts})[/yellow]")
                continue

            candidate, notes = self._parse(res.text, dossier)
            if candidate is not None:
                console.print(f"[green]✅ Карта подсистем: "
                              f"{len(candidate.subsystems)} блоков[/green]")
                for s in candidate.subsystems:
                    console.print(f"   • {s.name} ({len(s.modules)} модулей)",
                                  markup=False)
                if notes:
                    console.print(f"[dim]нормализация: {'; '.join(notes)}[/dim]")
                self._log(f"accepted: {[s.name for s in candidate.subsystems]}")
                return self._mark(candidate, "llm", "; ".join(notes))

            last = "; ".join(notes)

            feedback = ("\n\nПРЕДЫДУЩАЯ КАРТА ОТКЛОНЕНА: " + last +
                        ". Верни исправленный JSON целиком. Сверь состав со списком: "
                        "КАЖДЫЙ модуль должен быть назначен ровно одной подсистеме, без пропусков.")

            console.print(f"[yellow]⚠ Карта отклонена: {last} "
                          f"({attempt}/{self.max_attempts})[/yellow]")
            self._log(f"rejected: {last} | raw={res.text[:400]}")

        reason = self._reason(last or "попытки исчерпаны", fallback)

        console.print(f"[yellow]⚠ Резервная группировка: {len(fallback.subsystems)} блоков, "
                      f"покрытие {len(fallback.coverage())}/{len(dossier.modules)} модулей. "
                      f"LLM-карта отклонена: {last or 'попытки исчерпаны'}. "
                      f"Основание резерва: {fallback.detail}[/yellow]")

        return self._mark(fallback, "fallback", reason)

    # ── запрос к модели ──────────────────────────────────────

    def _prompt(self, dossier: Dossier) -> str:
        graph = _module_graph(dossier)
        lines = []
        for path, mod in sorted(dossier.modules.items(), key=lambda x: -x[1].loc):
            purpose = (mod.doc or "").replace("\n", " ")[:160]
            deps = ", ".join(sorted(graph.get(path, set()))) or "—"
            lines.append(f"- {path} ({mod.loc} строк): {purpose}\n"
                         f"    использует: {deps}")
        catalogue = "\n".join(lines)
        return f"""Ты составляешь карту функциональных подсистем программы для документа
«Описание программы» по ГОСТ 19.402-78. Адресат документа — Заказчик, а не разработчик.

МОДУЛИ ПРОГРАММЫ:
{catalogue}

ЗАДАЧА: объедини модули в {self.min_subsystems}–{self.max_subsystems} функциональных
подсистем. Подсистема — это часть программы, решающая связную задачу.

ТРЕБОВАНИЯ К НАИМЕНОВАНИЯМ:
- Наименование на русском языке, отражает выполняемую функцию
- ЗАПРЕЩЕНО использовать имена файлов, классов и функций как наименование
- ЗАПРЕЩЕНЫ наименования вида «модуль такой-то», «файл такой-то»
- Примеры удачных наименований: «Сбор сведений о программе»,
  «Формирование текста документа», «Взаимодействие со службой языковой модели»

ТРЕБОВАНИЯ К СОСТАВУ:
- Каждый модуль отнесён РОВНО К ОДНОЙ подсистеме
- Перечислены ВСЕ модули из списка выше, без пропусков и добавлений
- Связи (links) указывают на идентификаторы других подсистем этой карты

ФОРМАТ ОТВЕТА — РОВНО ОДИН JSON, без markdown-обёрток и пояснений:
{{"subsystems":[{{"id":"collect","name":"Сбор сведений о программе",
"purpose":"Что делает подсистема, одно-два предложения",
"modules":["tools.py","agent.py"],"links":["build"]}}]}}"""

    # ── разбор и валидация ───────────────────────────────────

    def _parse(self, text: str, dossier: Dossier
               ) -> Tuple[Optional[SubsystemMap], List[str]]:
        notes: List[str] = []
        data = self._extract_json(text)
        if data is None:
            return None, ["не найден валидный JSON"]
        raw = data.get("subsystems")
        if not isinstance(raw, list) or not raw:
            return None, ["поле subsystems отсутствует или пусто"]

        known = set(dossier.modules)
        stems = {Path(m).stem.lower(): m for m in known}
        classes = {c["name"].lower() for c in dossier.all_classes()}

        subs: List[Subsystem] = []
        seen_ids: set = set()
        assigned: Dict[str, str] = {}

        for i, item in enumerate(raw):
            if not isinstance(item, dict):
                notes.append(f"элемент {i}: не объект")
                continue
            sid = re.sub(r"[^a-zA-Z0-9_\-]", "", str(item.get("id", "")).strip())[:40]
            name = str(item.get("name", "")).strip()[:120]
            if not sid or not name:
                notes.append(f"элемент {i}: нет id или наименования")
                continue
            if sid in seen_ids:
                notes.append(f"дубль идентификатора '{sid}' пропущен")
                continue

            if not CYRILLIC_RX.search(name):
                return None, [f"'{name}': наименование не на русском языке"]
            if FILE_NAME_RX.search(name) or IDENTIFIER_RX.match(name):
                return None, [f"'{name}': наименование совпадает с именем файла "
                              f"или идентификатором кода"]
            if name.lower() in classes or name.lower() in stems:
                return None, [f"'{name}': наименование совпадает с классом или модулем"]

            mods: List[str] = []
            for m in item.get("modules", []):
                path = str(m).replace("\\", "/").strip()
                if path not in known:
                    base = Path(path).name
                    match = next((k for k in known
                                  if k == base or k.endswith("/" + base)), None)
                    if match is None:
                        notes.append(f"'{sid}': неизвестный модуль '{path}' пропущен")
                        continue
                    path = match
                if path in assigned:
                    notes.append(f"модуль '{path}' уже в '{assigned[path]}' — "
                                 f"повтор в '{sid}' пропущен")
                    continue
                assigned[path] = sid
                mods.append(path)

            if not mods:
                notes.append(f"'{sid}': состав пуст — подсистема пропущена")
                continue

            seen_ids.add(sid)
            subs.append(Subsystem(
                id=sid, name=name,
                purpose=str(item.get("purpose", ""))[:400],
                modules=mods,
                links=[str(x) for x in item.get("links", [])][:12]))

        missing = known - set(assigned)
        if missing:
            return None, [f"не покрыты модули: {', '.join(sorted(missing)[:6])}"
                          + (f" и ещё {len(missing) - 6}" if len(missing) > 6 else "")]

        if len(subs) < self.min_subsystems and len(known) >= self.min_subsystems:
            return None, [f"подсистем {len(subs)} < минимума {self.min_subsystems}"]
        if len(subs) > self.max_subsystems:
            return None, [f"подсистем {len(subs)} > максимума {self.max_subsystems}"]

        valid_ids = {s.id for s in subs}
        for s in subs:
            bad = [x for x in s.links if x not in valid_ids or x == s.id]
            if bad:
                notes.append(f"'{s.id}': связи {bad} удалены")
            s.links = [x for x in s.links if x in valid_ids and x != s.id]

        return SubsystemMap(subs), notes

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

    # ── резервная группировка ────────────────────────────────

    def _fallback(self, dossier: Dossier) -> SubsystemMap:
        """Каталоги; для плоской структуры — уровни графа зависимостей."""
        modules = sorted(dossier.modules)
        groups: Dict[str, List[str]] = {}
        by_dir: Dict[str, List[str]] = {}
        for m in modules:
            parent = str(Path(m).parent).replace("\\", "/")
            by_dir.setdefault(parent, []).append(m)

        if len(by_dir) >= self.min_subsystems:
            for parent, items in sorted(by_dir.items()):
                key = parent if parent not in (".", "") else "корень"
                groups[key] = items
            basis = "группировка по каталогам"
        else:
            levels = _levels(_module_graph(dossier))
            for m in modules:
                groups.setdefault(f"уровень {levels.get(m, 0)}", []).append(m)
            basis = "группировка по уровням зависимостей"

        keys = sorted(groups)
        while len(keys) > self.max_subsystems:
            smallest = min(keys, key=lambda k: len(groups[k]))
            rest = [k for k in keys if k != smallest]
            target = rest[0]
            groups[target] = sorted(groups[target] + groups.pop(smallest))
            keys = sorted(groups)

        subs: List[Subsystem] = []
        for idx, key in enumerate(sorted(groups), 1):
            items = groups[key][:MAX_MODULES_PER_SUBSYSTEM]
            subs.append(Subsystem(
                id=f"part{idx}",
                name=_functional_name(items, dossier),
                purpose=f"Функциональная группа ({basis}): " + ", ".join(items[:6]),
                modules=items))

        graph = _module_graph(dossier)
        owner = {m: s.id for s in subs for m in s.modules}
        for s in subs:
            targets = set()
            for m in s.modules:
                for dep in graph.get(m, set()):
                    other = owner.get(dep)
                    if other and other != s.id:
                        targets.add(other)
            s.links = sorted(targets)

        return SubsystemMap(subs, "fallback", basis)

    @staticmethod
    def _reason(reason: str, fallback: SubsystemMap) -> str:
        """Причина обращения к резерву и основание группировки — обе важны."""
        return (f"карта модели отклонена ({reason}); резерв: {fallback.detail}"
                if fallback.detail else reason)

    @staticmethod
    def _mark(m: SubsystemMap, source: str, detail: str) -> SubsystemMap:
        m.source, m.detail = source, detail
        return m
