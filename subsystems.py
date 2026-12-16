"""
subsystems.py — построение карты подсистем.

Агрегирует модули в функциональные блоки для крупноблочного описания программы.
Адресат — Заказчик, поэтому наименования подсистем функциональные, на русском
языке, а не имена файлов или классов.

Разделение ответственности:
  - модель данных (Subsystem, SubsystemMap) и граф связей живут в dossier.py;
  - здесь только логика агрегации и валидации;
  - СВЯЗИ между подсистемами считает система агрегацией рёбер графа импортов,
    модель отвечает лишь за наименование, назначение и состав блоков.
    Благодаря этому связи воспроизводимы между прогонами и не зависят от
    того, какие идентификаторы придумала модель.

Карта не является точкой отказа: при сбое модели применяется детерминированная
группировка по каталогам, для плоской структуры — по уровням графа зависимостей.
Обе части диагностики (причина обращения к резерву и основание группировки)
сохраняются в detail, чтобы в приложении к документу по ГОСТ было видно,
как построена карта.

Вид вызова передаётся явно как kind="subsystems": телеметрия и резолвер профилей
отличают его от plan.
"""
from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from rich.console import Console

from dossier import (Dossier, Subsystem, SubsystemMap,
                     aggregate_subsystem_links, build_graph_facts)
from llm import LLMClient, StopReason

console = Console()

CYRILLIC_RX = re.compile(r"[А-Яа-яЁё]")
IDENTIFIER_RX = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
# Расширение обязано начинаться с буквы: иначе номера стандартов
# («ГОСТ 19.105-78») и версии («2.0») принимаются за имена файлов.
FILE_NAME_RX = re.compile(r"[\w\-]+\.[A-Za-z][A-Za-z0-9]{0,5}")

MIN_SUBSYSTEMS = 2
MAX_SUBSYSTEMS = 12
MAX_MODULES_PER_SUBSYSTEM = 40


# ── вспомогательное ──────────────────────────────────────────

def _graph_of(dossier: Dossier):
    """
    Граф досье. Для досье, собранных до появления графа, — пересборка из
    импортов предскана. Слой построения не строит граф сам, а берёт готовый факт.
    """
    if not dossier.graph.has_any() and dossier.modules:
        dossier.graph = build_graph_facts(dossier)
    return dossier.graph


def _functional_name(modules: List[str], dossier: Dossier) -> str:
    """
    Функциональное наименование группы из назначений её модулей.
    Префикс «имя.py — » срезается ДО разбиения на предложения, иначе точка
    в имени файла обрывала фразу и слов не находилось вовсе.
    """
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
            res = await self.llm.complete(
                [{"role": "user", "content": prompt + feedback}], kind="subsystems")
            self._log(f"attempt {attempt}: stop={res.stop_reason.value} "
                      f"chars={res.chars} detail={res.detail}")

            if res.stop_reason != StopReason.DONE:
                last = f"{res.stop_reason.value}: {res.detail}"
                feedback = ("\n\nПРЕДЫДУЩИЙ ОТВЕТ НЕ ПРИНЯТ: " + last +
                            ". Верни РОВНО ОДИН JSON целиком, без пояснений, "
                            "и существенно короче.")
                console.print(f"[yellow]⚠ Карта подсистем: {last} "
                              f"({attempt}/{self.max_attempts})[/yellow]")
                continue

            candidate, notes = self._parse(res.text, dossier)
            if candidate is not None:
                # Связи считает система, а не модель: агрегация рёбер графа
                # в обоих направлениях. Только исходящие оставили бы llm.py,
                # tools.py, md_to_docx.py без связей — их импортируют, а не они.
                aggregate_subsystem_links(candidate.subsystems, _graph_of(dossier))
                notes.append("связи построены из графа импортов (детерминированно)")
                linked = sum(1 for s in candidate.subsystems if s.links)
                console.print(f"[green]✅ Карта подсистем: "
                              f"{len(candidate.subsystems)} блоков, "
                              f"связи у {linked}[/green]")
                for s in candidate.subsystems:
                    console.print(f"   • {s.name} ({len(s.modules)} модулей)",
                                  markup=False)
                if notes:
                    console.print(f"[dim]нормализация/основание: {'; '.join(notes)}[/dim]")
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
        gf = _graph_of(dossier)
        lines = []
        for path, mod in sorted(dossier.modules.items(), key=lambda x: -x[1].loc):
            purpose = (mod.doc or "").replace("\n", " ")[:160]
            deps = ", ".join(gf.edges.get(path, [])) or "—"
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
- Связи между подсистемами НЕ указывай: их строит система из графа импортов

ФОРМАТ ОТВЕТА — РОВНО ОДИН JSON, без markdown-обёрток и пояснений:
{{"subsystems":[{{"id":"collect","name":"Сбор сведений о программе",
"purpose":"Что делает подсистема, одно-два предложения",
"modules":["tools.py","agent.py"]}}]}}"""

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
                links=[]))          # связи заполнит система после разбора

        missing = known - set(assigned)
        if missing:
            return None, [f"не покрыты модули: {', '.join(sorted(missing)[:6])}"
                          + (f" и ещё {len(missing) - 6}" if len(missing) > 6 else "")]

        if len(subs) < self.min_subsystems and len(known) >= self.min_subsystems:
            return None, [f"подсистем {len(subs)} < минимума {self.min_subsystems}"]
        if len(subs) > self.max_subsystems:
            return None, [f"подсистем {len(subs)} > максимума {self.max_subsystems}"]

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
        gf = _graph_of(dossier)
        groups: Dict[str, List[str]] = {}
        by_dir: Dict[str, List[str]] = {}
        for m in modules:
            parent = str(Path(m).parent).replace("\\", "/")
            by_dir.setdefault(parent, []).append(m)

        # Плоский репозиторий даёт один каталог «корень» — это не группировка.
        # Требуем минимум два каталога, иначе идём по уровням графа.
        if len(by_dir) >= max(2, self.min_subsystems):
            for parent, items in sorted(by_dir.items()):
                key = parent if parent not in (".", "") else "корень"
                groups[key] = items
            basis = "группировка по каталогам"
        else:
            levels = gf.levels
            for m in modules:
                groups.setdefault(f"уровень {levels.get(m, 0)}", []).append(m)
            basis = "группировка по уровням зависимостей"

        # Страховка: если групп всё равно меньше двух — делим крупнейшую.
        while len(groups) < 2 and groups:
            largest = max(groups, key=lambda k: len(groups[k]))
            items = groups.pop(largest)
            if len(items) < 2:
                groups[largest] = items
                break
            mid = len(items) // 2
            groups[f"{largest} (часть 1)"] = items[:mid]
            groups[f"{largest} (часть 2)"] = items[mid:]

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

        aggregate_subsystem_links(subs, gf)

        return SubsystemMap(subs, "fallback", basis + "; связи из графа импортов")

    @staticmethod
    def _reason(reason: str, fallback: SubsystemMap) -> str:
        """Причина обращения к резерву и основание группировки — обе важны."""
        return (f"карта модели отклонена ({reason}); резерв: {fallback.detail}"
                if fallback.detail else reason)

    @staticmethod
    def _mark(m: SubsystemMap, source: str, detail: str) -> SubsystemMap:
        m.source, m.detail = source, detail
        return m
