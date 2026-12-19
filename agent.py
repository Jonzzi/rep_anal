"""
agent.py — исследователь репозитория (Explorer).

Единственная задача: исследовать репозиторий инструментами и завершиться
сигналом {"action": "finish"}. Прозу не генерирует, файлы не пишет,
о документах и диаграммах ничего не знает.

Результат: ExplorationResult со статусом и досье, собранным детерминированно
из наблюдений инструментов. Разделы, заполняемые конвейером вне агента
(граф связей, выходные артефакты продукта), исключены из его требований:
агент не может их добрать, и ложные предупреждения о пробелах не печатаются.

Ключевые инварианты:
  - max_observation_chars ограничивает наблюдение В ИСТОРИИ АГЕНТА;
    досье получает полный вывод инструмента вместе с @@JSON@@-хвостом
    (builder.add вызывается до усечения);
  - tool_stats заполняется на каждом фактическом вызове инструмента;
  - сводка исследования печатается на ВСЕХ выходах из run();
  - dedupe_calls, allow_deferred_queue, verbose_steps,
    warn_large_read_threshold читаются из конфигурации;
  - пригодность (usable) отделена от полноты (complete): пустой раздел
    означает «не собиралось», а не «проверено — нет»;
  - добор пробелов: если агент сказал finish, но обязательные разделы пусты,
    цикл НЕ завершается — недостающие инструменты ставятся в очередь;
  - read_docs блокируется после первого вызова (успешного или пустого),
    чтобы модель не тратила шаги на повторные поиски;
  - предскан AST выполняется до цикла агента и освобождает шаги;
  - единый инструмент read_file принимает опциональные параметры диапазона;
  - добор excerpts по инвентарю выбирает модули ядра конвейера по графу,
    а не по объёму: утилиты не вытесняют builder/planner/assembler.

Защита от зацикливания поисков: grep, не давший результатов несколько раз
подряд по одной области, блокируется для этой области. Дедупликация ловит
повтор тех же аргументов, но не перебор разных паттернов по одному файлу —
именно он сжигал шаги. Блок снимается после чтения этого файла.

Лимит шагов адаптируется к размеру репозитория после предскана: крупный
репозиторий не должен упираться в лимит, заданный для небольшого.
"""
from __future__ import annotations

import asyncio
import json
import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

from jinja2 import Template
from rich.console import Console

from dossier import Dossier, DossierBuilder, SECTION_LABELS, SECTION_TOOLS
from llm import LLMClient, StopReason
from tools import Tool, split_observation

console = Console()

# Разделы досье, обязательные по умолчанию. Продукт может задать свой перечень.
DEFAULT_REQUIRED_FACTS = ("interfaces", "dataflow", "datafiles", "environment")

# Соответствие раздела досье инструменту, который его наполняет.
# "modules" и "excerpts" обрабатываются особо: modules — предсканом,
# excerpts — чтением тел по инвентарю.
SECTION_TOOL_MAP = {
    "tree": ("list_dir", {"path": "."}),
    "deps": ("detect_dependencies", {"path": "."}),
    "interfaces": ("inspect_interfaces", {"path": "."}),
    "dataflow": ("inspect_data_io", {"path": "."}),
    "environment": ("inspect_environment", {"path": "."}),
    "datafiles": ("inspect_data_files", {"path": "."}),
    "documentation": ("read_docs", {"path": "."}),
}

DEFAULT_MAX_OBSERVATION_CHARS = 4000
DEFAULT_WARN_LARGE_READ = 200
CONTEXT_SKEW_SHARE = 0.4          # доля одного инструмента в контексте
MAX_COMPLETION_ROUNDS = 2         # сколько раз принудительно добирать пробелы
EXCERPT_DOBOR_MODULES = 3         # сколько модулей читать при доборе excerpts
EXCERPT_DOBOR_LINES = 120         # размер диапазона чтения тела
MAX_TRUNCATED_RETRIES = 2         # сколько раз разрешить повтор усечённого вызова
MAX_GREP_FAILURES = 3             # неудачных поисков по области до блокировки
DEFAULT_STEPS_PER_MODULE = 1.0    # добавочных шагов на модуль сверх базового лимита
DEFAULT_MAX_STEPS_CAP = 100       # потолок адаптивного лимита шагов

# Разделы, заполняемые конвейером, а не инструментами агента.
# graph строится предсканом, product_outputs — из профиля продукта в main.py.
# Агент не может их добрать, поэтому они исключены из его требований.
PIPELINE_FILLED_FACTS = {"graph", "product_outputs"}


def load_prompt(path: str) -> str:
    return Path(path).read_text(encoding="utf-8").strip()


class ExploreStatus:
    FINISHED = "finished"          # агент сам сказал finish
    STEP_LIMIT = "step_limit"      # исчерпан лимит шагов (досье пригодно)
    INTERRUPTED = "interrupted"    # отмена пользователем
    FAILED = "failed"              # транспорт/парсинг исчерпаны


@dataclass
class ExplorationResult:
    status: str
    dossier: Dossier
    steps: int = 0
    detail: str = ""
    observations: List[Dict[str, Any]] = field(default_factory=list)
    required_facts: List[str] = field(default_factory=list)
    missing_facts: List[str] = field(default_factory=list)
    completion_rounds: int = 0
    prescanned: int = 0

    @property
    def usable(self) -> bool:
        """Есть ли данные вообще. Учитывает и вызовы инструментов, и модули из предскана."""
        if self.status not in (ExploreStatus.FINISHED, ExploreStatus.STEP_LIMIT):
            return False
        return self.dossier.tool_calls > 0 or bool(self.dossier.modules)

    @property
    def complete(self) -> bool:
        """Все обязательные для продукта разделы наполнены."""
        return self.usable and not self.missing_facts

    def completeness_note(self) -> str:
        if not self.missing_facts:
            return ""
        parts = [f"{SECTION_LABELS.get(k, k)} ({SECTION_TOOLS.get(k, '?')})"
                 for k in self.missing_facts]
        return ("не собирались: " + "; ".join(parts)
                + ". Утверждения об отсутствии по этим разделам недостоверны.")


class Explorer:
    def __init__(self, config: Dict[str, Any], llm: LLMClient,
                 tools: List[Tool], repo_path: str = ".",
                 stop_event: Optional[asyncio.Event] = None):
        acfg = config.get("agent", {}) or {}
        self.max_steps_base = int(acfg.get("max_steps", 25))
        self.max_steps = self.max_steps_base
        self.max_parse_failures = int(acfg.get("max_parse_failures", 3))
        self.max_degenerations = int(acfg.get("max_degenerations", 2))
        self.obs_preview_chars = int(acfg.get("obs_preview_chars", 200))

        self.max_observation_chars = int(acfg.get(
            "max_observation_chars", DEFAULT_MAX_OBSERVATION_CHARS))

        self.dedupe_calls = bool(acfg.get("dedupe_calls", True))
        self.allow_deferred_queue = bool(acfg.get("allow_deferred_queue", True))
        self.verbose_steps = bool(acfg.get("verbose_steps", False))
        self.warn_large_read_threshold = int(acfg.get(
            "warn_large_read_threshold", DEFAULT_WARN_LARGE_READ))

        self.prescan_ast = bool(acfg.get("prescan_ast", True))
        self.force_completion = bool(acfg.get("force_completion", True))
        self.max_completion_rounds = int(acfg.get(
            "max_completion_rounds", MAX_COMPLETION_ROUNDS))
        self.inventory_chars = int(acfg.get("inventory_chars", 2000))

        # Лимит шагов под размер репозитория: базовый лимит из конфига —
        # нижняя граница, число модулей из предскана поднимает её до потолка.
        self.adaptive_steps = bool(acfg.get("adaptive_steps", True))
        self.steps_per_module = float(acfg.get(
            "steps_per_module", DEFAULT_STEPS_PER_MODULE))
        self.max_steps_cap = int(acfg.get("max_steps_cap", DEFAULT_MAX_STEPS_CAP))

        # Размер добора excerpts настраивается без правки кода
        self.excerpt_dobor_modules = int(acfg.get(
            "excerpt_dobor_modules", EXCERPT_DOBOR_MODULES))
        self.excerpt_dobor_lines = int(acfg.get(
            "excerpt_dobor_lines", EXCERPT_DOBOR_LINES))
        self.max_grep_failures = int(acfg.get("max_grep_failures", MAX_GREP_FAILURES))

        self.llm = llm
        self.stop_event = stop_event
        self.repo_path = Path(repo_path).resolve()
        self.tools = {t.name: t for t in tools}
        for t in tools:
            t.set_repo_path(self.repo_path)

        prompt_path = config["paths"].get("explore_system_prompt",
                                          "prompts/explore_system.txt")
        self._system_template = load_prompt(prompt_path)

        log_path = config.get("paths", {}).get("explore_log", "var/explorer.log")
        self.log_file = Path(log_path)
        self.log_file.parent.mkdir(parents=True, exist_ok=True)
        self.log_file.write_text(f"=== Explorer {datetime.now()} ===\n", encoding="utf-8")

        self.history: List[Dict] = []
        self.tool_stats: Dict[str, Dict[str, int]] = {}
        self.previous_calls: Set[str] = set()
        self.pending_calls: List[Dict] = []
        self.truncated_calls: Set[str] = set()
        self.prescanned_calls: Set[str] = set()
        self.forced_sections: Set[str] = set()
        self._truncated_retry_count: Dict[str, int] = {}
        self._read_docs_done: bool = False
        # Неудачные поиски по области и заблокированные области
        self._grep_failures: Dict[str, int] = {}
        self._grep_blocked: Set[str] = set()

    # ── служебное ────────────────────────────────────────────

    def _log(self, msg: str) -> None:
        with open(self.log_file, "a", encoding="utf-8") as f:
            f.write(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}\n")

    def _cancelled(self) -> bool:
        return self.stop_event is not None and self.stop_event.is_set()

    def system_prompt(self) -> str:
        desc = "\n".join(f"- {t.name}: {t.description}" for t in self.tools.values())
        return Template(self._system_template).render(tools_description=desc)

    def _truncate_for_history(self, human: str, name: str) -> str:
        """
        Ограничение наблюдения, попадающего в историю агента.
        Применяется ТОЛЬКО к копии для LLM. Досье и observations полные.
        Формулировка смягчена: не провоцирует модель на «дочитывание».
        """
        limit = self.max_observation_chars
        if limit <= 0 or len(human) <= limit:
            return human
        return (human[:limit] +
                f"\n\n[…вывод сокращён для истории. Полные факты уже сохранены в досье "
                f"и будут использованы при генерации. Если нужны конкретные строки кода — "
                f"используй {name} с диапазонами. Иначе — переходи к следующему файлу.]")

    def _warn_large_read(self, name: str, args: Dict[str, Any]) -> None:
        """
        Предупреждение о большом чтении ДО выполнения, в строках.
        Проверяет наличие start_line/end_line в args (единый инструмент read_file).
        """
        if name != "read_file":
            return
        if "start_line" not in args and "end_line" not in args:
            return
        try:
            start = int(args.get("start_line", 1))
            end = int(args.get("end_line", start))
        except (TypeError, ValueError):
            return
        span = end - start + 1
        if span > self.warn_large_read_threshold:
            path = args.get("path", "?")
            console.print(
                f"⚠ read_file: {span} строк ({path}) — это добавит много "
                f"контекста. Порог {self.warn_large_read_threshold} строк; "
                f"читай конкретные функции.", style="yellow", markup=False)
            self._log(f"LARGE READ {path} {span} строк")

    @staticmethod
    def _grep_scope(args: Dict[str, Any]) -> str:
        """Область поиска: путь из аргументов, нормализованный."""
        return str(args.get("path") or ".").replace("\\", "/").strip() or "."

    def _note_grep_result(self, args: Dict[str, Any], obs: str) -> None:
        """
        Считает неудачные поиски по области. После max_grep_failures подряд
        область блокируется: перебор паттернов по одному файлу тратит шаги,
        а сведений не даёт. Успешный поиск счётчик области сбрасывает.
        """
        scope = self._grep_scope(args)
        failed = ("не найден" in obs) or ("Некорректный regex" in obs)
        if not failed:
            self._grep_failures.pop(scope, None)
            return
        self._grep_failures[scope] = self._grep_failures.get(scope, 0) + 1
        if self._grep_failures[scope] >= self.max_grep_failures:
            self._grep_blocked.add(scope)
            self._log(f"GREP BLOCKED: {scope} "
                      f"({self._grep_failures[scope]} неудач подряд)")

    def _release_grep_scope(self, path: str) -> None:
        """Чтение файла снимает блок с его области: поиск снова осмыслен."""
        scope = str(path or ".").replace("\\", "/").strip() or "."
        if scope in self._grep_blocked:
            self._grep_blocked.discard(scope)
            self._grep_failures.pop(scope, None)
            self._log(f"GREP UNBLOCKED: {scope} после чтения файла")

    def _print_stats(self, dossier: Optional[Dossier] = None,
                     required: Optional[List[str]] = None) -> None:
        """Сводка на всех выходах из run(). Полнота оценивается по разделам досье."""
        console.print("\n[bold]📊 Статистика исследования:[/bold]")
        if not self.tool_stats:
            console.print("  [dim]инструменты не вызывались[/dim]")
        else:
            total_chars = total_ctx = 0
            rows = sorted(self.tool_stats.items(),
                          key=lambda kv: -kv[1].get("ctx_chars", 0))
            for name, st in rows:
                calls = st.get("calls", 0)
                chars = st.get("chars", 0)
                ctx = st.get("ctx_chars", 0)
                errors = st.get("errors", 0)
                total_chars += chars
                total_ctx += ctx
                marks = []
                if errors:
                    marks.append(f"⚠ ошибок: {errors}")
                if chars > ctx:
                    marks.append(f"усечено {chars - ctx} симв.")
                mark = ("  " + " ".join(marks)) if marks else ""
                console.print(f"  {name:24s} {calls:3d} выз., "
                              f"{chars:7d} симв. → {ctx:7d} в контексте{mark}",
                              markup=False)
            console.print(f"  [dim]{'итого':24s} {total_chars:7d} симв. → "
                          f"{total_ctx:7d} в контексте "
                          f"(~{total_ctx // 3} ток.)[/dim]")

            if total_ctx > 0:
                top_name, top_st = rows[0]
                share = top_st.get("ctx_chars", 0) / total_ctx
                if share > CONTEXT_SKEW_SHARE and len(rows) > 1:
                    console.print(
                        f"  ⚠ {top_name} занимает {share:.0%} контекста "
                        f"({top_st.get('ctx_chars', 0)} из {total_ctx} симв.). "
                        f"Читай конкретные функции, а не целые файлы.",
                        style="yellow", markup=False)
                    self._log(f"CONTEXT SKEW: {top_name} {share:.0%}")

        if self._grep_blocked:
            console.print("  [dim]поиск заблокирован по областям: "
                          + ", ".join(sorted(self._grep_blocked)) + "[/dim]")

        if dossier is not None and required:
            gaps = dossier.missing(required)
            filled = [k for k in required if k not in gaps]
            if filled:
                console.print("[green]  ✅ Наполнены разделы: "
                              + ", ".join(SECTION_LABELS.get(k, k) for k in filled)
                              + "[/green]")
            if gaps:
                console.print("[yellow]  ⚠ Не собраны обязательные разделы:[/yellow]")
                for k in gaps:
                    console.print(f"    • {SECTION_LABELS.get(k, k)} — "
                                  f"инструмент {SECTION_TOOLS.get(k, '?')}",
                                  markup=False)
                console.print("[yellow]    По этим разделам утверждать об отсутствии "
                              "чего-либо НЕЛЬЗЯ: данных нет, а не «проверено — нет»."
                              "[/yellow]")
                self._log(f"MISSING FACTS: {', '.join(gaps)}")

    @staticmethod
    def _extract_json_objects(text: str) -> List[Dict]:
        """Сканер фигурных скобок с учётом строк и экранирования."""
        objs, depth, start = [], 0, -1
        in_str = esc = False
        for i, ch in enumerate(text):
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
                        o = json.loads(text[start:i + 1])
                        if isinstance(o, dict):
                            objs.append(o)
                    except json.JSONDecodeError:
                        pass
                    start = -1
        return objs

    def _parse(self, response: str) -> Dict:
        text = response.strip()
        if not text:
            return {}
        fenced = re.match(r"^```(?:json)?\s*(.*?)\s*```$", text, re.DOTALL)
        if fenced:
            text = fenced.group(1).strip()
        blocks = self._extract_json_objects(text)
        if not blocks:
            return {}
        first = blocks[0]
        if "action" not in first:
            return {}
        extra = [b for b in blocks[1:] if "action" in b]
        if extra:
            if self.allow_deferred_queue:
                self.pending_calls.extend(extra)
            else:
                names = ", ".join(str(b.get("action")) for b in extra)
                console.print(f"⚠ очередь отложена выключена — отброшены вызовы: "
                              f"{names}", style="yellow", markup=False)
                self._log(f"DEFERRED DROPPED: {names}")
        return first

    # ── добор недостающих разделов ───────────────────────────

    def _queue_missing(self, dossier: Dossier, required: List[str]) -> List[str]:
        """
        Ставит в очередь инструменты для пустых обязательных разделов.
        Возвращает перечень разделов, которые действительно поставлены.
        Повторно один и тот же раздел не добираем — иначе цикл не сойдётся.

        excerpts добираются чтением тел модулей ядра по номерам строк из предскана.
        """
        queued: List[str] = []
        for kind in dossier.missing(required):
            if kind in self.forced_sections:
                continue

            if kind == "excerpts":
                added = self._queue_excerpt_reads(dossier)
                if added:
                    self.forced_sections.add(kind)
                    queued.append(kind)
                continue

            entry = SECTION_TOOL_MAP.get(kind)
            if not entry:
                continue
            tool_name, args = entry
            if tool_name not in self.tools or args is None:
                continue
            self.forced_sections.add(kind)
            self.pending_calls.append({"action": tool_name, "args": dict(args)})
            queued.append(kind)
        return queued

    def _queue_excerpt_reads(self, dossier: Dossier) -> bool:
        """
        Ставит в очередь read_file с параметрами диапазона для тел модулей ядра.
        Диапазоны берутся из номеров строк классов и функций предскана.

        Модули выбираются по принадлежности ядру конвейера (из графа досье),
        а не по объёму: утилиты (llm_report, llm_probe, llm_errors) не вытесняют
        builder/planner/assembler. При пустом графе — откат к сортировке по LOC.
        """
        if "read_file" not in self.tools:
            return False
        gf = dossier.graph
        core = set(gf.core) | ({gf.orchestrator} if gf.orchestrator else set())
        mods = sorted(dossier.modules.values(),
                      key=lambda m: (m.path not in core, -m.loc))
        added = False
        for m in mods[:self.excerpt_dobor_modules]:
            first_line = None
            for c in m.classes:
                if c.line and (first_line is None or c.line < first_line):
                    first_line = c.line
            for f in m.functions:
                if f.line and (first_line is None or f.line < first_line):
                    first_line = f.line
            if first_line is None:
                first_line = 1
            end_line = min(first_line + self.excerpt_dobor_lines - 1, m.loc)
            args = {"path": m.path, "start_line": first_line, "end_line": end_line}
            sig = "read_file:" + json.dumps(args, sort_keys=True, ensure_ascii=False)
            if sig not in self.previous_calls:
                self.pending_calls.append({"action": "read_file", "args": args})
                added = True
        return added

    def _completion_message(self, queued: List[str]) -> str:
        labels = ", ".join(SECTION_LABELS.get(k, k) for k in queued)
        return ("Исследование нельзя завершить: не собраны обязательные разделы — "
                f"{labels}. Их инструменты поставлены в очередь и будут выполнены. "
                "После них продолжай читать код и документацию либо заверши работу "
                'сигналом {"action":"finish"}.')

    # ── основной цикл ────────────────────────────────────────

    async def run(self, task: str,
                  required_facts: Optional[List[str]] = None) -> ExplorationResult:
        """
        required_facts — обязательные разделы досье для продукта
        (profiles.required_facts). Умолчание — interfaces/dataflow/datafiles/environment.

        Разделы из PIPELINE_FILLED_FACTS исключаются из требований агента:
        они заполняются конвейером (предскан, main.py), агент не может их добрать.
        Проверка полноты в main.py работает с полным списком из профиля.
        """
        required = [k for k in dict.fromkeys(required_facts or DEFAULT_REQUIRED_FACTS)
                    if k not in PIPELINE_FILLED_FACTS]
        builder = DossierBuilder(repo_path=str(self.repo_path))
        self.max_steps = self.max_steps_base
        self.previous_calls.clear()
        self.pending_calls.clear()
        self.tool_stats.clear()
        self.truncated_calls.clear()
        self._truncated_retry_count.clear()
        self.prescanned_calls.clear()
        self.forced_sections.clear()
        self._read_docs_done = False
        self._grep_failures.clear()
        self._grep_blocked.clear()
        observations: List[Dict[str, Any]] = []
        parse_failures = degenerations = 0
        completion_rounds = 0
        prescanned = 0
        self._log(f"TASK: {task[:400]}")
        self._log(f"REQUIRED FACTS: {', '.join(required)}")

        # ── Детерминированный предскан AST ───────────────────
        inventory = ""
        if self.prescan_ast:
            try:
                report = builder.prescan_python(str(self.repo_path))
                prescanned = int(report.get("scanned", 0))
                for sig in report.get("signatures", []):
                    self.previous_calls.add(sig)
                    self.prescanned_calls.add(sig)
                failed = report.get("failed", [])
                console.print(f"[dim]🔎 Предскан AST: модулей {prescanned}"
                              + (f", не разобрано {len(failed)}" if failed else "")
                              + " — шаги агента на analyze_python не тратятся[/dim]")
                self._log(f"PRESCAN: {prescanned} модулей, failed={failed}")
                inventory = builder.inventory_summary(self.inventory_chars)

                # Лимит шагов под размер репозитория: базовый лимит — нижняя
                # граница, крупные репозитории получают добавочные шаги.
                if self.adaptive_steps and prescanned:
                    need = self.max_steps_base + int(prescanned * self.steps_per_module)
                    adjusted = min(self.max_steps_cap, max(self.max_steps_base, need))
                    if adjusted != self.max_steps:
                        console.print(f"[dim]Лимит шагов: {self.max_steps} → {adjusted} "
                                      f"(модулей {prescanned})[/dim]")
                        self._log(f"STEP LIMIT ADJUSTED: "
                                  f"{self.max_steps} → {adjusted}")
                        self.max_steps = adjusted
            except Exception as e:
                console.print(f"[yellow]⚠ Предскан AST не выполнен: "
                              f"{type(e).__name__}: {e}[/yellow]")
                self._log(f"PRESCAN FAILED: {type(e).__name__}: {e}")

        first_message = task if not inventory else f"{inventory}\n\n{task}"
        self.history = [{"role": "user", "content": first_message}]

        def finish_result(status: str, step: int, detail: str) -> ExplorationResult:
            dossier = builder.build()
            gaps = dossier.missing(required)
            self._print_stats(dossier, required)
            return ExplorationResult(status, dossier, step, detail, observations,
                                     required_facts=required, missing_facts=gaps,
                                     completion_rounds=completion_rounds,
                                     prescanned=prescanned)

        for step in range(1, self.max_steps + 1):
            if self._cancelled():
                return finish_result(ExploreStatus.INTERRUPTED, step, "stop_event")

            console.print(f"\n[bold cyan]─── Шаг {step} ───[/bold cyan]")
            if self.verbose_steps:
                ctx_chars = sum(len(str(m.get("content", ""))) for m in self.history)
                console.print(f"[dim]   (контекст: ~{ctx_chars // 3} ток., "
                              f"шагов: {step}/{self.max_steps})[/dim]")

            if self.pending_calls:
                action = self.pending_calls.pop(0)
                raw = json.dumps(action, ensure_ascii=False)
                console.print("⚡ отложенный вызов", style="magenta")
            else:
                res = await self.llm.complete(
                    [{"role": "system", "content": self.system_prompt()}, *self.history],
                    kind="tool_call")
                raw = res.text
                self._log(f"LLM stop={res.stop_reason.value} chars={res.chars} "
                          f"detail={res.detail}")

                if res.stop_reason == StopReason.ERROR:
                    console.print(f"Транспорт: {res.detail}", style="red")
                    return finish_result(ExploreStatus.FAILED, step, res.detail)
                if res.stop_reason == StopReason.INTERRUPTED:
                    return finish_result(ExploreStatus.INTERRUPTED, step, "interrupted")
                if res.stop_reason == StopReason.DEGENERATED:
                    degenerations += 1
                    console.print(f"⚠ дегенерация управляющего вывода "
                                  f"({degenerations}/{self.max_degenerations})",
                                  style="yellow")
                    if degenerations > self.max_degenerations:
                        return finish_result(ExploreStatus.FAILED, step,
                                             "degeneration limit")
                    self.history.append({"role": "user", "content":
                        "Твой вывод зациклился. Ответь ОДНИМ коротким JSON-вызовом "
                        'инструмента или {"action":"finish"}.'})
                    continue
                if res.stop_reason == StopReason.EMPTY:
                    self.history.append({"role": "user", "content":
                        'Пустой ответ. Ответь одним JSON: {"action": ..., "args": {...}} '
                        'или {"action":"finish"}.'})
                    continue

                action = self._parse(raw)

            # ── finish с проверкой полноты ───────────────────
            if action.get("action") == "finish":
                snapshot = builder.build()
                gaps = snapshot.missing(required)
                if (gaps and self.force_completion
                        and completion_rounds < self.max_completion_rounds):
                    queued = self._queue_missing(snapshot, required)
                    if queued:
                        completion_rounds += 1
                        labels = ", ".join(SECTION_LABELS.get(k, k) for k in queued)
                        console.print(f"[yellow]↻ Завершение отложено: не собраны "
                                      f"{labels}. Добор {completion_rounds}/"
                                      f"{self.max_completion_rounds}[/yellow]")
                        self._log(f"COMPLETION ROUND {completion_rounds}: {queued}")
                        self.history.append({"role": "assistant", "content": raw})
                        self.history.append({"role": "user",
                                             "content": self._completion_message(queued)})
                        continue

                dossier = builder.build()
                gaps = dossier.missing(required)
                if gaps:
                    console.print(f"\n[yellow]⚠ Исследование завершено с пробелами: "
                                  f"{dossier.summary()}[/yellow]")
                else:
                    console.print(f"\n[green]✅ Исследование завершено: "
                                  f"{dossier.summary()}[/green]")
                self._log(f"FINISH: {dossier.stats()}")
                return finish_result(ExploreStatus.FINISHED, step, "")

            # ── вызов инструмента ────────────────────────────
            if action.get("action"):
                parse_failures = 0
                name = action["action"]
                args = action.get("args") or {}
                sig = name + ":" + json.dumps(args, sort_keys=True, ensure_ascii=False)
                executed = False

                # Защита от зацикливания read_docs
                if name == "read_docs" and self._read_docs_done:
                    obs = ("❌ СИСТЕМНЫЙ БЛОК: read_docs уже вызывался. "
                           "Документация либо найдена и сохранена в досье, "
                           "либо её нет в репозитории. "
                           "Повторные поиски с другими паттернами бесполезны и тратят шаги. "
                           "Переходи к чтению кода (read_file) или вызывай finish.")
                    console.print("❌ блок read_docs (повторный поиск)", style="red")
                    self._log("READ_DOCS BLOCKED: повторный вызов после завершения поиска")

                # Защита от перебора паттернов по одной области
                elif name == "grep" and self._grep_scope(args) in self._grep_blocked:
                    scope = self._grep_scope(args)
                    fails = self._grep_failures.get(scope, self.max_grep_failures)
                    obs = (f"❌ СИСТЕМНЫЙ БЛОК: поиск по «{scope}» не дал результатов "
                           f"{fails} раз подряд. Перебор паттернов по этой области "
                           f"тратит шаги и не добавляет сведений. "
                           f"Читай файл через read_file с start_line/end_line "
                           f"или ищи в другой области.")
                    console.print(f"❌ блок grep (область {scope})", style="red")
                    self._log(f"GREP BLOCK HIT: {scope}")

                elif name not in self.tools:
                    obs = (f"Инструмент '{name}' не существует. "
                           f"Доступны: {', '.join(self.tools)} или finish.")
                    console.print(f"⚠ неизвестный инструмент {name}", style="yellow")

                elif self.dedupe_calls and sig in self.previous_calls:
                    if sig in self.prescanned_calls:
                        obs = (f"{name} для этого файла уже выполнен предсканом AST. "
                               f"Факты (классы, методы, функции с номерами строк) "
                               f"уже в досье. Повторный вызов ничего не добавит. "
                               f"Читай тело через read_file с start_line/end_line по указанным строкам.")
                        console.print(f"⚠ дубль {name} (предскан)", style="yellow")

                    elif sig in self.truncated_calls:
                        self._truncated_retry_count[sig] = \
                            self._truncated_retry_count.get(sig, 0) + 1
                        retry = self._truncated_retry_count[sig]

                        if retry >= MAX_TRUNCATED_RETRIES:
                            obs = ("❌ СИСТЕМНЫЙ БЛОК: Ты повторно запрашиваешь усечённый "
                                   "файл через read_file. Это запрещено и тратит шаги. "
                                   "ПОЛНЫЙ текст уже сохранён в досье и пойдёт в документ. "
                                   "Немедленно переходи к следующему файлу, используй "
                                   "read_docs для документации или вызывай finish.")
                            console.print(f"❌ блок {name} (повтор #{retry})", style="red")
                        else:
                            obs = ("⚠ Вывод усечён в истории, но ПОЛНЫЙ текст уже в досье. "
                                   "НЕ вызывай read_file для этого файла повторно. "
                                   "Если нужно тело конкретной функции — используй "
                                   "read_file с start_line/end_line. "
                                   "Иначе — читай следующий файл или используй read_docs.")
                            console.print(f"⚠ дубль {name} (усечён, попытка {retry})",
                                          style="yellow")
                    else:
                        obs = (f"{name} уже вызывался с этими аргументами — "
                               f"используй результат из истории.")
                        console.print(f"⚠ дубль {name}", style="yellow")

                else:
                    self.previous_calls.add(sig)
                    self._warn_large_read(name, args)
                    console.print(f"→ {name} {args}", style="yellow", markup=False)
                    stats = self.tool_stats.setdefault(
                        name, {"calls": 0, "chars": 0, "ctx_chars": 0, "errors": 0})
                    executed = True
                    try:
                        obs = await self.tools[name].execute(**args)
                    except TypeError as e:
                        obs = f"Неверные аргументы {name}: {e}"
                        stats["errors"] += 1
                    except Exception as e:
                        obs = f"Ошибка {name}: {type(e).__name__}: {e}"
                        stats["errors"] += 1
                    builder.add(name, args, obs)
                    stats["calls"] += 1

                    if name == "read_docs":
                        self._read_docs_done = True
                        found = "ПРОЕКТНАЯ ДОКУМЕНТАЦИЯ" in obs and "не найдена" not in obs
                        self._log(f"READ_DOCS DONE: {'найдена' if found else 'не найдена'}")

                    if name == "grep":
                        self._note_grep_result(args, obs)
                    elif name == "read_file":
                        self._release_grep_scope(str(args.get("path") or "."))

                human, _ = split_observation(obs)
                console.print(human[:self.obs_preview_chars], style="dim", markup=False)
                self._log(f"TOOL {name} {args} -> {human[:300]}")
                observations.append({"step": step, "tool": name, "args": args,
                                     "observation": human})

                human_ctx = self._truncate_for_history(human, name)
                if executed:
                    stats = self.tool_stats[name]
                    stats["chars"] += len(human)
                    stats["ctx_chars"] += len(human_ctx)
                    if len(human_ctx) < len(human):
                        self.truncated_calls.add(sig)
                        self._log(f"TRUNCATED {name}: {len(human)} → "
                                  f"{len(human_ctx)} симв.")

                self.history.append({"role": "assistant", "content": raw})
                self.history.append({"role": "user",
                                     "content": f"Результат {name}:\n{human_ctx}"})
                continue

            # ── ошибка парсинга ──────────────────────────────
            parse_failures += 1
            console.print(f"Не распознан ответ ({parse_failures}/{self.max_parse_failures})",
                          style="red")
            self._log(f"PARSE FAIL: {raw[:300]}")
            if parse_failures >= self.max_parse_failures:
                return finish_result(ExploreStatus.FAILED, step, "parse limit")
            self.history.append({"role": "assistant", "content": raw})
            self.history.append({"role": "user", "content":
                'Нужен РОВНО ОДИН JSON: {"action":"имя","args":{...}} '
                'или {"action":"finish"}. Без пояснений и без markdown-обёрток.'})

        # ── Лимит шагов: последняя попытка добора ────────────
        dossier = builder.build()
        gaps = dossier.missing(required)
        if (gaps and self.force_completion
                and completion_rounds < self.max_completion_rounds):
            queued = self._queue_missing(dossier, required)
            if queued:
                completion_rounds += 1
                console.print(f"[yellow]↻ Лимит шагов, но не собраны обязательные "
                              f"разделы — добор вне лимита: "
                              f"{', '.join(SECTION_LABELS.get(k, k) for k in queued)}"
                              f"[/yellow]")
                self._log(f"COMPLETION AFTER LIMIT: {queued}")
                while self.pending_calls and not self._cancelled():
                    action = self.pending_calls.pop(0)
                    name = action["action"]
                    args = action.get("args") or {}
                    if name not in self.tools:
                        continue
                    console.print(f"→ {name} {args} (добор)", style="yellow", markup=False)
                    stats = self.tool_stats.setdefault(
                        name, {"calls": 0, "chars": 0, "ctx_chars": 0, "errors": 0})
                    try:
                        obs = await self.tools[name].execute(**args)
                    except Exception as e:
                        obs = f"Ошибка {name}: {type(e).__name__}: {e}"
                        stats["errors"] += 1
                    builder.add(name, args, obs)
                    stats["calls"] += 1
                    human, _ = split_observation(obs)
                    stats["chars"] += len(human)
                    stats["ctx_chars"] += len(human)
                    observations.append({"step": self.max_steps, "tool": name,
                                         "args": args, "observation": human})
                    self._log(f"FORCED {name} {args} -> {human[:200]}")

        console.print(f"\n[yellow]⚠ Лимит шагов исчерпан. Досье: "
                      f"{builder.dossier.summary()}[/yellow]")
        self._log(f"STEP LIMIT: {builder.dossier.stats()}")
        return finish_result(ExploreStatus.STEP_LIMIT, self.max_steps, "step limit")
