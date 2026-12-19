"""
main.py — единый оркестратор конвейера.

Запуск:
    python main.py [repo_path] [--product KEY [KEY ...]] [--reexplore] [--force]
                   [--force-section ID] [--skip-assemble] [--dry-run]
                   [--config PATH] [--profiles PATH] [--var-dir PATH]
                   [--list-products] [--llm-profile NAME] [--no-llm-profiles]
                   [--run-tag NAME]

Без --product выводится нумерованный перечень режимов и ожидается ввод оператора.

Кэш изолирован по анализируемому репозиторию: var/<имя>-<хэш пути>/.

Печатная версия (DOCX) формируется только для продуктов с generate_docx:
описание программы по ГОСТ идёт Заказчику в печать, README и код-ревью
остаются Markdown-документами. Собственные выводы регистрируются как
исключения ПО ОТНОСИТЕЛЬНОМУ ПУТИ и только те, что продукт действительно
создаёт, — каталог docs внешнего репозитория остаётся видимым.

Порядок обёрток LLM-клиента: httpx → телеметрия → профили.
Профиль подменяет параметры запроса первым, телеметрия записывает фактические.
Вид вызова передаётся явно через CallContext; телеметрия привязывается
к резолверу профилей (bind_resolver), чтобы в журнале отражалось, применён
ли профиль фактически и был ли он принудительным.

Каждый запуск продукта получает собственный идентификатор прогона:
он и метка (--run-tag) попадают в журнал, печатаются в шапке и в итоге.

Полнота свидетельств: required_facts продукта передаются исследователю,
пробелы объявляются перед планированием и в итоге прогона. Пригодность
(usable) и полнота (complete) разделены — неполное досье допускается
к работе, но с пометкой в результате.

Предскан AST выполняется внутри Explorer до цикла агента и освобождает шаги.
"""
from __future__ import annotations

import argparse
import asyncio
import signal
import sys
import time as _time
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml
from rich.console import Console

from agent import Explorer, load_prompt
from assembler import Assembler
from builder import SectionBuilder
from dossier import Dossier, SECTION_LABELS, check_freshness
from llm import LLMClient
from llm_profiles import (ProfileError, install_profiles, load_llm_profiles,
                          restore_profiles, validate_profile_refs)
from llm_telemetry import CallContext, install_telemetry
from md_to_docx import convert_md_to_docx
from planner import Plan, Planner
from profiles import ProductProfile, load_profiles
from selection import SelectionError, format_menu, resolve_products
from subsystems import SubsystemMapper
from tools import build_tools, register_exclude_path
from workspace import DEFAULT_VAR_DIR, Workspace, migrate_legacy

console = Console()

DEFAULT_OUTPUT_DIR = "docs"


# ── вспомогательное отображение ──────────────────────────────

def status_text(value: Any) -> str:
    """
    Приводит статус к строке значения. BuildStatus — миксин (str, Enum),
    поэтому str() даёт 'BuildStatus.FULL', а не 'full'. Нужно .value.
    """
    raw = getattr(value, "value", value)
    return str(raw or "").strip().lower()


def status_mark(status: str) -> str:
    if status == "full":
        return "✅"
    if status in ("partial", "empty"):
        return "⚠"
    return "❌"


def product_required_facts(profile: ProductProfile) -> List[str]:
    """
    Обязательные разделы досье для продукта. Источник — profiles.yaml
    (required_facts). Если поле не задано, возвращается пустой список
    и действует умолчание исследователя.
    """
    raw = getattr(profile, "required_facts", None) or []
    return [str(x) for x in raw]


def product_generates_docx(profile: ProductProfile) -> bool:
    """
    Создаёт ли продукт печатную версию. Умолчание True — прежнее поведение
    для профилей, где поле не задано. README и код-ревью остаются Markdown.
    """
    return bool(getattr(profile, "generate_docx", True))


def output_dir_of(cfg: Dict[str, Any]) -> str:
    """Каталог готовых документов относительно корня репозитория."""
    raw = (cfg.get("paths", {}) or {}).get("output_dir") or DEFAULT_OUTPUT_DIR
    return str(raw).replace("\\", "/").strip("/") or DEFAULT_OUTPUT_DIR


def register_own_outputs(profiles: Dict[str, ProductProfile],
                         output_dir: str = DEFAULT_OUTPUT_DIR) -> List[str]:
    """
    Регистрация собственных выводов конвейера как исключений из анализа.

    Каталог docs не исключён целиком — иначе проектная документация внешних
    репозиториев невидима. Исключаются ТОЛЬКО файлы, которые продукт
    действительно создаёт, и притом по относительному пути, а не по базовому
    имени: register_exclude_path отвергает голое имя без разделителя.
    Печатная версия регистрируется только для продуктов с generate_docx.
    """
    registered: List[str] = []
    out = output_dir.strip("/")
    for p in profiles.values():
        name = Path(str(getattr(p, "output_file", "") or "")).name
        if not name:
            continue
        candidates = [name]
        if product_generates_docx(p):
            candidates.append(Path(name).with_suffix(".docx").name)
        for candidate in candidates:
            rel = f"{out}/{candidate}"
            register_exclude_path(rel)
            registered.append(rel)
    return sorted(set(registered))


# ── валидация конфигурации ───────────────────────────────────

def validate_config(cfg: Dict[str, Any]) -> List[str]:
    errors: List[str] = []

    llm = cfg.get("llm")
    if not isinstance(llm, dict):
        errors.append("Отсутствует или некорректна секция 'llm'")
        llm = {}
    else:
        for key in ("api_url", "model"):
            if not str(llm.get(key, "")).strip():
                errors.append(f"llm.{key} не задан или пуст")
        budgets = llm.get("budgets", {})
        if not isinstance(budgets, dict):
            errors.append("llm.budgets должен быть словарём")
        else:
            for kind in ("tool_call", "plan", "section"):
                val = budgets.get(kind)
                if not isinstance(val, int) or val <= 0:
                    errors.append(f"llm.budgets.{kind} должен быть положительным целым")
        n_ctx = llm.get("n_ctx")
        if n_ctx is not None and (not isinstance(n_ctx, int) or n_ctx <= 0):
            errors.append("llm.n_ctx должен быть положительным целым либо отсутствовать")
        reserve = llm.get("reserve_tokens")
        if reserve is not None and (not isinstance(reserve, int) or reserve < 0):
            errors.append("llm.reserve_tokens должен быть неотрицательным целым")

    paths = cfg.get("paths")
    if not isinstance(paths, dict):
        errors.append("Отсутствует или некорректна секция 'paths'")
    else:
        if not paths.get("explore_system_prompt"):
            errors.append("paths.explore_system_prompt не задан")
        for key in ("var_dir", "plans_dir", "work_dir", "output_dir"):
            if key in paths and not isinstance(paths[key], str):
                errors.append(f"paths.{key} должен быть строкой")

    agent_cfg = cfg.get("agent")
    if not isinstance(agent_cfg, dict):
        errors.append("Отсутствует или некорректна секция 'agent'")
    else:
        # Целочисленные ручки исследователя, включая адаптивный лимит шагов,
        # размер добора фрагментов и порог блокировки безрезультатных поисков.
        for key in ("max_steps", "max_observation_chars", "warn_large_read_threshold",
                    "inventory_chars", "max_completion_rounds", "max_steps_cap",
                    "excerpt_dobor_modules", "excerpt_dobor_lines",
                    "max_grep_failures"):
            if key in agent_cfg and not isinstance(agent_cfg[key], int):
                errors.append(f"agent.{key} должен быть целым")
        # Добавочных шагов на модуль может быть дробным числом
        spm = agent_cfg.get("steps_per_module")
        if spm is not None and (isinstance(spm, bool)
                                or not isinstance(spm, (int, float))):
            errors.append("agent.steps_per_module должен быть числом")
        for key in ("dedupe_calls", "allow_deferred_queue", "verbose_steps",
                    "prescan_ast", "force_completion", "adaptive_steps"):
            if key in agent_cfg and not isinstance(agent_cfg[key], bool):
                errors.append(f"agent.{key} должен быть логическим")
        mask = agent_cfg.get("mask_config_keys")
        if mask is not None and not isinstance(mask, list):
            errors.append("agent.mask_config_keys должен быть списком имён параметров")

    planner_cfg = cfg.get("planner")
    if planner_cfg is not None:
        if not isinstance(planner_cfg, dict):
            errors.append("Секция 'planner' должна быть словарём")
        else:
            if "reject_absence_claims" in planner_cfg and \
                    not isinstance(planner_cfg["reject_absence_claims"], bool):
                errors.append("planner.reject_absence_claims должен быть логическим")
            if "docs_brief_chars" in planner_cfg and \
                    not isinstance(planner_cfg["docs_brief_chars"], int):
                errors.append("planner.docs_brief_chars должен быть целым")

    try:
        load_llm_profiles(cfg)
    except ProfileError as e:
        errors.append(f"Профили LLM: {e}")
    except Exception as e:
        errors.append(f"Профили LLM: {type(e).__name__}: {e}")

    return errors


def validate_product_profiles(profiles: Dict[str, ProductProfile],
                              cfg: Optional[Dict[str, Any]] = None) -> List[str]:
    errors: List[str] = []
    known_sections = set(SECTION_LABELS)
    for key, p in profiles.items():
        for attr in ("style_prompt", "plan_prompt", "section_prompt", "explore_task"):
            path = getattr(p, attr, "")
            if path and not Path(path).is_file():
                errors.append(f"Профиль '{key}': файл {attr}='{path}' не найден")
        for role in p.required_roles:
            if p.fallback_for_role(role) is None:
                errors.append(f"Профиль '{key}': обязательная роль '{role}' "
                              f"не покрыта fallback-секциями")
        # Имена обязательных разделов должны быть известны досье
        for fact in product_required_facts(p):
            if fact not in known_sections:
                errors.append(f"Профиль '{key}': неизвестный раздел досье "
                              f"в required_facts: '{fact}'. "
                              f"Допустимы: {', '.join(sorted(known_sections))}")
        if not isinstance(product_generates_docx(p), bool):
            errors.append(f"Профиль '{key}': generate_docx должен быть логическим")
    if cfg is not None:
        try:
            llm_profs = load_llm_profiles(cfg)
            errors.extend(validate_profile_refs(profiles, llm_profs))
        except ProfileError:
            pass
    return errors


def product_config(cfg: Dict[str, Any], ws: Workspace, product: str) -> Dict[str, Any]:
    """Копия конфигурации с путями журналов внутри пространства репозитория."""
    paths = dict(cfg.get("paths", {}))
    paths["explore_log"] = str(ws.log("explorer", product))
    paths["planner_log"] = str(ws.log("planner", product))
    paths["subsystems_log"] = str(ws.log("subsystems", product))
    paths["plans_dir"] = str(ws.plans_dir)
    paths["work_dir"] = str(ws.build_root)
    return {**cfg, "paths": paths}


def describe_llm_setup(pcfg: Dict[str, Any], resolver: Any) -> None:
    """Показывает применённые профили и защиту по контексту."""
    if not getattr(resolver, "enabled", False):
        console.print("[dim]Профили LLM отключены — параметры запросов исходные[/dim]")
        return
    names = ", ".join(sorted(resolver.profiles))
    n_ctx = resolver.n_ctx
    ctx_note = f"n_ctx={n_ctx}" if n_ctx else "n_ctx не задан (защита по контексту выключена)"
    console.print(f"[dim]Профили LLM: {names}; {ctx_note}, "
                  f"запас {resolver.reserve} ток.[/dim]")
    if not n_ctx:
        console.print("[yellow]⚠ llm.n_ctx не задан — узнайте значение через "
                      "python llm_probe.py и внесите в config.yaml[/yellow]")


def describe_run(telemetry: Any, run_tag: Optional[str]) -> None:
    """Печатает идентичность прогона: по ней журнал сопоставляется с консолью."""
    info = telemetry.run_summary()
    parts = [f"прогон {info['run_id']}"]
    if info.get("product"):
        parts.append(f"продукт {info['product']}")
    if run_tag:
        parts.append(f"метка «{run_tag}»")
    console.print(f"[bold]{' | '.join(parts)}[/bold]")


def report_completeness(dossier: Dossier, required: List[str],
                        note: str = "") -> List[str]:
    """
    Явное объявление пробелов перед планированием.
    Возвращает перечень непокрытых разделов.
    """
    gaps = dossier.missing(required) if required else []
    if not gaps:
        if required:
            console.print("[green]✅ Досье полно по обязательным разделам продукта[/green]")
        return []
    console.print("\n[yellow]⚠ Досье неполно — не собирались разделы:[/yellow]")
    for k in gaps:
        console.print(f"  • {SECTION_LABELS.get(k, k)}", markup=False)
    console.print("[yellow]  По этим разделам утверждения об отсутствии чего-либо "
                  "недостоверны: данных нет, а не «проверено — нет».[/yellow]")
    console.print("[yellow]  Для обновления: --reexplore[/yellow]")
    if note:
        console.print(f"[dim]{note}[/dim]")
    return gaps


# ── запуск одного продукта ───────────────────────────────────

async def run_product(product_key: str, cfg: Dict[str, Any],
                      profiles: Dict[str, ProductProfile], ws: Workspace,
                      stop_event: asyncio.Event,
                      reexplore: bool = False, force: bool = False,
                      force_sections: Optional[List[str]] = None,
                      skip_assemble: bool = False,
                      dry_run: bool = False,
                      llm_profile_override: Optional[str] = None,
                      no_llm_profiles: bool = False,
                      run_tag: Optional[str] = None) -> Dict[str, Any]:
    result: Dict[str, Any] = {"product": product_key, "ok": False, "detail": ""}
    _t0 = _time.monotonic()
    profile = profiles[product_key]
    repo = ws.repo
    required_facts = product_required_facts(profile)

    for msg in ws.prepare_product(product_key):
        console.print(f"[yellow]⚠ Кэш: {msg}[/yellow]")

    pcfg = product_config(cfg, ws, product_key)
    if no_llm_profiles:
        pcfg = {**pcfg, "llm": {**(pcfg.get("llm") or {}), "profiles_enabled": False}}

    dossier_path = ws.dossier(product_key)
    plan_path = ws.plan(product_key)
    workdir = ws.build_dir(product_key)

    llm = LLMClient(pcfg, console=console, stop_event=stop_event)

    # Идентичность прогона попадает в каждую запись журнала
    telemetry = install_telemetry(llm, pcfg, ws.root / "llm_calls.jsonl",
                                  product=product_key, run_tag=run_tag)
    resolver = install_profiles(llm, pcfg, telemetry=telemetry, products=profiles)
    # Телеметрия знает, применён ли профиль фактически
    telemetry.bind_resolver(resolver)
    resolver.set_context(product=product_key, override=llm_profile_override)

    describe_run(telemetry, run_tag)
    describe_llm_setup(pcfg, resolver)
    result["run_id"] = telemetry.run_id

    try:
        probe = await llm.probe()
        if not probe.get("reachable"):
            result["detail"] = f"LLM недоступен: {probe.get('error', '?')}"
            console.print(f"[red]❌ {result['detail']}[/red]")
            return result

        # ── Досье ────────────────────────────────────────────
        if reexplore or not dossier_path.is_file():
            console.print(f"\n[bold]🔍 Исследование репозитория ({product_key})...[/bold]")
            if required_facts:
                labels = ", ".join(SECTION_LABELS.get(k, k) for k in required_facts)
                console.print(f"[dim]Обязательные разделы досье: {labels}[/dim]")
            with CallContext(telemetry, resolver, kind="tool_call"):
                # Единая фабрика инструментов — read_docs включён автоматически
                ex = Explorer(pcfg, llm, build_tools(pcfg),
                              repo_path=str(repo), stop_event=stop_event)
                # Требования продукта передаются исследователю
                res = await ex.run(load_prompt(profile.explore_task),
                                   required_facts=required_facts or None)
            if not res.usable:
                result["detail"] = f"исследование не дало пригодного досье: {res.status}"
                console.print(f"[red]❌ {result['detail']}[/red]")
                return result
            dossier = res.dossier
            # Детерминированный перечень выходных артефактов продукта
            dossier.fill_product_outputs(profile, workdir)
            dossier.save(dossier_path)
            force = True
            console.print(f"[green]Досье: {dossier.summary()}[/green]")
            if getattr(res, "prescanned", 0):
                console.print(f"[dim]Предскан AST: модулей {res.prescanned} "
                              f"(шаги агента на analyze_python не потрачены)[/dim]")
            if getattr(res, "completion_rounds", 0):
                console.print(f"[dim]Добор обязательных разделов: "
                              f"{res.completion_rounds}[/dim]")
            result["missing_facts"] = report_completeness(
                dossier, required_facts, res.completeness_note())
            result["dossier_complete"] = not result["missing_facts"]
        else:
            dossier = Dossier.load(dossier_path)
            # Даже для кэшированного досье актуализируем перечень выходов
            dossier.fill_product_outputs(profile, workdir)
            fresh = check_freshness(dossier, repo, dossier_path)
            if fresh.known and fresh.stale:
                console.print(f"[yellow]⚠ {fresh.message()}[/yellow]")
                console.print("[yellow]  Используйте --reexplore для обновления[/yellow]")
            result["missing_facts"] = report_completeness(dossier, required_facts)
            result["dossier_complete"] = not result["missing_facts"]

        # ── Карта подсистем ──────────────────────────────────
        if not dossier.subsystems.subsystems or force:
            with CallContext(telemetry, resolver, kind="subsystems"):
                mapper = SubsystemMapper(llm, pcfg,
                                         log_path=ws.log("subsystems", product_key))
                dossier.subsystems = await mapper.map(dossier)
            dossier.save(dossier_path)

        # ── План ─────────────────────────────────────────────
        if plan_path.is_file() and not force:
            plan = Plan.load(plan_path)
            console.print(f"[dim]План из кэша: {plan.fingerprint} ({plan.source})[/dim]")
        else:
            with CallContext(telemetry, resolver, kind="plan"):
                plan = await Planner(llm, pcfg).plan(profile, dossier)
            plan.save(plan_path)

        if dry_run:
            console.print(f"\n[bold]📋 План ({len(plan.sections)} секций):[/bold]")
            for i, s in enumerate(plan.sections, 1):
                extras = []
                if s.mermaid:
                    extras.append(f"mermaid={s.mermaid}")
                if s.citations:
                    extras.append("citations")
                if s.tables:
                    extras.append(f"tables={s.tables}")
                prof_name = "по умолчанию"
                try:
                    resolver.set_context(role=s.role)
                    prof_name = resolver.resolve("section").name
                except Exception:
                    pass
                finally:
                    resolver.clear_role()
                extras.append(f"profile={prof_name}")
                console.print(f"  {i}. [{s.role}] {s.title} "
                              f"needs={s.needs} {' '.join(extras)}", markup=False)
            result.update(ok=True, detail="dry-run", status="dry-run")
            return result

        # ── Секции ───────────────────────────────────────────
        builder = SectionBuilder(llm, pcfg, workdir, stop_event=stop_event)
        builder.profile_resolver = resolver
        builder.telemetry = telemetry
        with CallContext(telemetry, resolver, kind="section"):
            manifest = await builder.build(
                profile, plan, dossier, force=force, force_sections=force_sections)

        # ── Сборка ───────────────────────────────────────────
        if skip_assemble:
            result.update(ok=status_text(manifest.status) in ("full", "partial"),
                          status=status_text(manifest.status), detail="skip-assemble")
        else:
            report = Assembler(pcfg).assemble(profile, plan, manifest, workdir, dossier, repo)
            result.update(ok=report.ok, path=str(report.path), chars=report.chars,
                          sections_done=report.sections_done,
                          sections_total=report.sections_total,
                          has_mermaid=report.has_mermaid,
                          status=status_text(report.status))
            if product_generates_docx(profile):
                md_path = report.path
                docx_path = md_path.with_suffix(".docx")
                conv = convert_md_to_docx(md_path, docx_path, title=profile.title,
                                          requisites=pcfg.get("requisites", {}))
                result["docx_path"] = str(conv.path)
                result["docx_ok"] = conv.ok
                if conv.ok:
                    console.print(f"[green]📑 DOCX: {conv.path} "
                                  f"(заголовков {conv.headings}, таблиц {conv.tables}, "
                                  f"пометок [УТОЧНИТЬ] {conv.placeholders})[/green]")
                else:
                    console.print(f"[red]❌ DOCX не собран: {conv.detail}[/red]")
            else:
                result["docx_ok"] = False
                console.print(f"[dim]📑 DOCX не формируется: режим «{product_key}» "
                              f"выдаёт только Markdown (generate_docx: false)[/dim]")

        result["retry_stages"] = manifest.stats().get("retry_stages", {})
        return result

    except KeyboardInterrupt:
        result["detail"] = "прервано пользователем"
        return result
    except ProfileError as e:
        result["detail"] = f"профили LLM: {e}"
        console.print(f"[red]❌ {result['detail']}[/red]")
        return result
    except Exception as e:
        result["detail"] = f"{type(e).__name__}: {e}"
        console.print(f"[red]❌ Ошибка: {result['detail']}[/red]")
        return result
    finally:
        _t_fin = _time.monotonic()
        console.print("[dim]🔧 Финализация прогона[/dim]")

        console.print("[dim]  🔧 Сброс обёрток профилей...[/dim]")
        _t1 = _time.monotonic()
        restore_profiles(resolver)
        console.print(f"[dim]     ✅ профили сброшены за {_time.monotonic() - _t1:.2f} с[/dim]")

        console.print("[dim]  🔧 Финализация телеметрии...[/dim]")
        _t2 = _time.monotonic()
        telemetry.restore()
        console.print(f"[dim]     ✅ телеметрия финализирована за "
                      f"{_time.monotonic() - _t2:.2f} с[/dim]")

        # Счётчики снимаются ПОСЛЕ снятия обёртки
        summary = telemetry.run_summary()
        result["llm_calls"] = summary["calls"]
        result["llm_failures"] = summary["failures"]
        result["profiles_applied"] = resolver.applied
        result["profiles_by_name"] = dict(resolver.by_profile)
        result["budget_clamped"] = resolver.clamped_count

        console.print("[dim]  🔧 Закрытие httpx-клиента...[/dim]")
        _t3 = _time.monotonic()
        try:
            await asyncio.wait_for(llm.aclose(), timeout=10)
            console.print(f"[dim]     ✅ клиент закрыт за {_time.monotonic() - _t3:.2f} с[/dim]")
        except asyncio.TimeoutError:
            console.print("[red]     ⚠ клиент не закрылся за 10 с — пропуск[/red]")
        except Exception as e:
            console.print(f"[yellow]     ⚠ закрытие клиента: "
                          f"{type(e).__name__}: {e}[/yellow]")

        console.print(f"[dim]✅ Финализация завершена "
                      f"(всего {_time.monotonic() - _t_fin:.2f} с; "
                      f"прогон {_time.monotonic() - _t0:.1f} с)[/dim]")


# ── главный цикл ─────────────────────────────────────────────

async def main_async(args: argparse.Namespace) -> int:
    cfg_path = Path(args.config)
    if not cfg_path.is_file():
        console.print(f"[red]Конфиг не найден: {cfg_path}[/red]")
        return 1
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}

    errors = validate_config(cfg)
    if errors:
        console.print("[red]Ошибки в config.yaml:[/red]")
        for e in errors:
            console.print(f"  • {e}")
        return 1

    profiles_path = Path(args.profiles)
    if not profiles_path.is_file():
        console.print(f"[red]Профили не найдены: {profiles_path}[/red]")
        return 1
    try:
        profiles = load_profiles(str(profiles_path))
    except Exception as e:
        console.print(f"[red]Ошибка загрузки профилей: {e}[/red]")
        return 1

    errors = validate_product_profiles(profiles, cfg)
    if errors:
        console.print("[red]Ошибки в профилях продуктов:[/red]")
        for e in errors:
            console.print(f"  • {e}")
        return 1

    # Свои выводы исключаются по пути; каталог docs остаётся видимым
    out_dir = output_dir_of(cfg)
    excluded = register_own_outputs(profiles, out_dir)
    console.print(f"[dim]Собственные выводы исключены из анализа: "
                  f"{', '.join(excluded) or 'нет'}[/dim]")

    if args.list_products:
        console.print(format_menu(profiles))
        return 0

    repo = Path(args.repo_path).resolve()
    if not repo.is_dir():
        console.print(f"[red]Репозиторий не найден: {repo}[/red]")
        return 1

    try:
        product_keys = resolve_products(profiles, requested=args.product,
                                        interactive=sys.stdin.isatty())
    except SelectionError as e:
        console.print(f"[red]{e}[/red]")
        return 1

    if args.llm_profile:
        try:
            known = load_llm_profiles(cfg)
        except ProfileError as e:
            console.print(f"[red]{e}[/red]")
            return 1
        if args.llm_profile not in known:
            console.print(f"[red]Профиль LLM '{args.llm_profile}' не объявлен. "
                          f"Доступны: {', '.join(sorted(known))}[/red]")
            return 1

    var_dir = Path(args.var_dir or cfg.get("paths", {}).get("var_dir", DEFAULT_VAR_DIR))
    for msg in migrate_legacy(var_dir, repo):
        console.print(f"[dim]Перенос кэша: {msg}[/dim]")

    ws = Workspace.for_repo(repo, var_dir)
    ws.ensure()

    console.print(f"[bold]Репозиторий:[/bold] {repo}")
    console.print(f"[bold]Кэш:[/bold] {ws.root}")
    console.print(f"[bold]Режимы:[/bold] {', '.join(product_keys)}")
    if args.llm_profile:
        console.print(f"[bold]Профиль LLM (принудительно):[/bold] {args.llm_profile}")
    if args.run_tag:
        console.print(f"[bold]Метка прогона:[/bold] {args.run_tag}")

    stop_event = asyncio.Event()
    loop = asyncio.get_running_loop()
    _stop_count = 0

    def _request_stop():
        nonlocal _stop_count
        _stop_count += 1
        if _stop_count == 1:
            stop_event.set()
            console.print("\n[yellow]⚠ Ctrl+C #1: завершаю текущую операцию. "
                          "Нажмите Ctrl+C ещё раз для принудительного выхода.[/yellow]")
        else:
            console.print("\n[red]⚠ Ctrl+C #2: принудительное завершение[/red]")
            import os
            os._exit(130)

    try:
        loop.add_signal_handler(signal.SIGINT, _request_stop)
    except (NotImplementedError, RuntimeError):
        def _sync_handler(signum, frame):
            loop.call_soon_threadsafe(_request_stop)
        try:
            signal.signal(signal.SIGINT, _sync_handler)
        except (ValueError, OSError):
            pass

    results: List[Dict[str, Any]] = []
    for key in product_keys:
        console.print(f"\n{'=' * 60}")
        console.print(f"📦 Продукт: {profiles[key].title}")
        console.print(f"{'=' * 60}")
        r = await run_product(
            key, cfg, profiles, ws, stop_event,
            reexplore=args.reexplore, force=args.force,
            force_sections=args.force_section,
            skip_assemble=args.skip_assemble, dry_run=args.dry_run,
            llm_profile_override=args.llm_profile,
            no_llm_profiles=args.no_llm_profiles,
            run_tag=args.run_tag)
        results.append(r)
        if stop_event.is_set():
            console.print("[yellow]Остановка по запросу пользователя[/yellow]")
            break

    console.print(f"\n{'=' * 60}")
    console.print("[bold]📊 ИТОГ[/bold]")
    console.print(f"{'=' * 60}")
    all_ok = True
    for r in results:
        status = status_text(r.get("status"))
        if r["ok"]:
            mark = status_mark(status)
            label = status.upper() if status else "OK"
            extra_parts = []
            if "path" in r:
                extra_parts.append(str(r["path"]))
            if r.get("docx_ok"):
                extra_parts.append(str(r["docx_path"]))
            if r.get("detail") == "dry-run":
                extra_parts.append("(dry-run)")
            extra = " → " + ", ".join(extra_parts) if extra_parts else ""
            console.print(f"  {mark} {r['product']} [{label}]{extra}", markup=False)
            stats = []
            if r.get("run_id"):
                stats.append(f"прогон {r['run_id']}")
            if r.get("llm_calls"):
                stats.append(f"вызовов LLM: {r['llm_calls']}")
            if r.get("llm_failures"):
                stats.append(f"провалов: {r['llm_failures']}")
            if r.get("budget_clamped"):
                stats.append(f"ограничений бюджета: {r['budget_clamped']}")
            if stats:
                console.print(f"     [dim]{'; '.join(stats)}[/dim]")
            by_profile = r.get("profiles_by_name") or {}
            if by_profile:
                parts = ", ".join(f"{k}: {v}" for k, v in sorted(by_profile.items()))
                console.print(f"     [dim]профили: {parts}[/dim]")
            stages = r.get("retry_stages") or {}
            notable = {k: v for k, v in stages.items() if k != "initial"}
            if notable:
                parts = ", ".join(f"{k}: {v}" for k, v in sorted(notable.items()))
                console.print(f"     [dim]ступени повторов: {parts}[/dim]")
            # Полнота свидетельств видна в итоге, а не только в логе
            gaps = r.get("missing_facts") or []
            if gaps:
                labels = ", ".join(SECTION_LABELS.get(k, k) for k in gaps)
                console.print(f"     [yellow]⚠ досье неполно: {labels}[/yellow]")
        else:
            all_ok = False
            run_note = f" (прогон {r['run_id']})" if r.get("run_id") else ""
            console.print(f"  ❌ {r['product']}{run_note}: {r.get('detail', '?')}",
                          markup=False)

    console.print(f"[dim]Кэш: {ws.root}[/dim]")
    journal = ws.root / "llm_calls.jsonl"
    console.print(f"[dim]Журнал вызовов: {journal}[/dim]")
    last_run = next((r.get("run_id") for r in reversed(results) if r.get("run_id")), None)
    if last_run:
        console.print(f"[dim]Сводка этого прогона: "
                      f"python llm_report.py {repo} --run {last_run}[/dim]")
    console.print(f"[dim]Все прогоны: python llm_report.py {repo} --list-runs[/dim]")
    return 0 if all_ok else 1


def main():
    parser = argparse.ArgumentParser(
        description="Генератор документации и код-ревью для Python-репозиториев")
    parser.add_argument("repo_path", nargs="?", default=".",
                        help="Путь к анализируемому репозиторию (по умолчанию: .)")
    parser.add_argument("--product", nargs="+", default=None, metavar="KEY",
                        help="Один или несколько режимов; без указания — интерактивный выбор")
    parser.add_argument("--list-products", action="store_true",
                        help="Показать перечень режимов и выйти")
    parser.add_argument("--reexplore", action="store_true",
                        help="Пересобрать досье и план")
    parser.add_argument("--force", action="store_true",
                        help="Перегенерировать все секции заново")
    parser.add_argument("--force-section", action="append", default=None, metavar="ID",
                        help="Перегенерировать указанную секцию (можно повторять)")
    parser.add_argument("--skip-assemble", action="store_true",
                        help="Только секции, без сборки итогового файла")
    parser.add_argument("--dry-run", action="store_true",
                        help="Показать план без генерации")
    parser.add_argument("--llm-profile", default=None, metavar="NAME",
                        help="Принудительный профиль LLM для всех вызовов (отладка, A/B)")
    parser.add_argument("--no-llm-profiles", action="store_true",
                        help="Не применять профили LLM: параметры запросов исходные")
    parser.add_argument("--run-tag", default=None, metavar="NAME",
                        help="Метка прогона в журнале (для сравнения A/B)")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--profiles", default="profiles.yaml")
    parser.add_argument("--var-dir", default=None,
                        help="Каталог кэша (по умолчанию: paths.var_dir или var)")
    args = parser.parse_args()
    try:
        sys.exit(asyncio.run(main_async(args)))
    except KeyboardInterrupt:
        console.print("\n[yellow]Прервано пользователем[/yellow]")
        sys.exit(130)


if __name__ == "__main__":
    main()
