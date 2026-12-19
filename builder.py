"""
builder.py — генерация секций.

Порядок генерации топологический по depends_on ролей; порядок в документе
задаётся планом. Выжимки готовых секций передаются ролям, которые от них
зависят: перечень берётся из depends_on, а не из списка имён ролей.

Лестница повторов:
  initial → thinking_off / validation_retry / truncation_retry / degen_retry → TODO.
Ступень фиксируется в манифесте.

Ступень degen_retry: при дегенерации потока выполняется одна попытка с
повышенной температурой и repeat_penalty. Профиль и бюджет не меняются.
Параметры читаются из config.yaml (builder.degen_retry).

Ступень восстановления передаёт call_override=profile_override, а не override=:
профиль восстановления действует только на один вызов и не протекает на все
последующие секции сборки.

Детерминированный линтер:
  Перед валидацией тело секции проходит через strip_meta_leaks (validation.py),
  который вырезает завершающие абзацы с мета-утечками — фразами, где модель
  комментирует полноту предоставленных ей фактов. Если мета-утечка осталась в
  середине текста, секция отклоняется и уходит в validation_retry с подсказкой.

Требования к объёму передаются модели явно: шаблон секции вставляется как
текст без рендеринга, поэтому число из {{min_chars}} до модели не доходит.
В промпт подставляется тот же минимум, который проверяет валидатор.
"""
from __future__ import annotations

import asyncio
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, List, Optional

from rich.console import Console

from dossier import Dossier
from llm import LLMClient, StopReason
from manifest import BuildStatus, Manifest, RetryStage, SectionRecord, SectionStatus
from planner import Plan
from profiles import ProductProfile, SectionSpec, generation_order
from validation import normalize_body, validate_section, strip_meta_leaks, META_LEAK_HINT

console = Console()

# Значения по умолчанию для ступени degen_retry (если не заданы в конфиге)
DEFAULT_DEGEN_TEMPERATURE_ADD = 0.15
DEFAULT_DEGEN_REPEAT_PENALTY = 1.3
DEFAULT_DEGEN_MAX_TEMPERATURE = 1.0


class SectionBuilder:
    def __init__(self, llm: LLMClient, config: Dict[str, Any],
                 workdir: Path, stop_event: Optional[asyncio.Event] = None):
        self.llm = llm
        self.config = config
        self.workdir = Path(workdir)
        self.stop_event = stop_event
        self.retries = int(config.get("builder", {}).get("retries", 2))
        self.digest_max_chars = int(config.get("builder", {}).get(
            "digest_max_chars", 1200))
        self.orientation_chars = int(config.get("builder", {}).get(
            "orientation_chars", 900))
        self.chunks_per_file = int(config.get("builder", {}).get(
            "chunks_per_file", 2))
        self.section_max_chars = 6000

        # Параметры ступени degen_retry из конфига
        degen_cfg = config.get("builder", {}).get("degen_retry", {}) or {}
        self.degen_temperature_add = float(degen_cfg.get(
            "temperature_add", DEFAULT_DEGEN_TEMPERATURE_ADD))
        self.degen_repeat_penalty = float(degen_cfg.get(
            "repeat_penalty", DEFAULT_DEGEN_REPEAT_PENALTY))
        self.degen_max_temperature = float(degen_cfg.get(
            "max_temperature", DEFAULT_DEGEN_MAX_TEMPERATURE))

        # Устанавливаются оркестратором перед build()
        self.profile_resolver: Any = None
        self.telemetry: Any = None

    async def build(self, profile: ProductProfile, plan: Plan,
                    dossier: Dossier, force: bool = False,
                    force_sections: Optional[List[str]] = None) -> Manifest:
        self.section_max_chars = profile.section_max_chars
        manifest_path = self.workdir / "manifest.json"
        manifest = self._load_or_create(manifest_path, profile, plan)

        if force:
            for rec in manifest.sections:
                rec.status = SectionStatus.TODO
                rec.file = None
                rec.attempts = 0
                rec.chars = 0
                rec.detail = ""
                rec.retry_stage = RetryStage.INITIAL

        if force_sections:
            for sid in force_sections:
                rec = manifest.record(sid)
                if rec:
                    rec.status = SectionStatus.TODO
                    rec.file = None
                    rec.attempts = 0
                    rec.chars = 0
                    rec.detail = ""
                    rec.retry_stage = RetryStage.INITIAL

        ordered = generation_order(plan.sections, profile)
        done_bodies: Dict[str, str] = {}
        for rec in manifest.sections:
            if rec.status == SectionStatus.DONE and rec.file:
                p = self.workdir / rec.file
                if p.is_file():
                    done_bodies[rec.id] = p.read_text(encoding="utf-8")

        total = len(ordered)
        console.print(f"\nПорядок генерации (по зависимостям ролей): "
                      f"{', '.join(s.role for s in ordered)}\n")

        for idx, spec in enumerate(ordered, 1):
            rec = manifest.record(spec.id)
            if rec is None:
                continue
            console.print(f"({idx}/{total}) {spec.title}", markup=False)
            if rec.status == SectionStatus.DONE:
                console.print(f"   ⏭  готово (resume)")
                continue

            if self.stop_event and self.stop_event.is_set():
                break

            body, attempts, final_stage = await self._generate_section(
                spec, profile, dossier, done_bodies, manifest.plan_fingerprint)
            fname = f"sections/{spec.id}.md"
            fpath = self.workdir / fname
            fpath.parent.mkdir(parents=True, exist_ok=True)
            fpath.write_text(body, encoding="utf-8")

            if body.strip() and not body.startswith("> **TODO:**"):
                rec.status = SectionStatus.DONE
                rec.file = fname
                rec.chars = len(body)
                rec.attempts = attempts
                rec.detail = ""
                rec.retry_stage = final_stage
                done_bodies[rec.id] = body
                console.print(f"   ✅ готово ({len(body)} симв., попыток: {attempts}, "
                              f"ступень: {final_stage.value})")
            else:
                rec.status = SectionStatus.TODO
                rec.file = fname
                rec.chars = len(body)
                rec.attempts = attempts
                rec.retry_stage = RetryStage.TODO
                rec.detail = (body.replace("> **TODO:** ", "")
                              if body.startswith("> **TODO:**") else "пустое тело")
                console.print(f"   ⚠ TODO-заглушка: {rec.detail}", markup=False)

            manifest.save(manifest_path)

        todo_ids = [r.id for r in manifest.sections
                    if r.status != SectionStatus.DONE]
        generated = sum(1 for r in manifest.sections
                        if r.status == SectionStatus.DONE)
        if not todo_ids:
            manifest.status = BuildStatus.FULL
        elif generated > 0:
            manifest.status = BuildStatus.PARTIAL
        else:
            manifest.status = BuildStatus.EMPTY
        manifest.save(manifest_path)

        stats = manifest.stats()
        console.print(f"\nСборка секций: {manifest.status.upper()} {stats}")
        return manifest

    # ── генерация одной секции ───────────────────────────────

    async def _generate_section(self, spec: SectionSpec, profile: ProductProfile,
                                dossier: Dossier, done_bodies: Dict[str, str],
                                plan_fingerprint: str) -> tuple:
        """
        Возвращает (body, attempts, final_stage).

        Лестница повторов:
          1. initial (до retries+1 попыток)
          2. thinking_off (1 попытка, call_override профиля, без подсказки)
          3. validation_retry (до retries попыток, с подсказкой)
          4. truncation_retry (1 попытка, с подсказкой «короче»)
          5. degen_retry (1 попытка, t° +add, repeat_penalty override)
        """
        policy = profile.policy(spec.role)
        needs = spec.needs or policy.needs
        min_chars = max(spec.min_chars, policy.min_chars)
        citations = spec.citations or policy.citations

        effective_spec = replace(spec, min_chars=min_chars, citations=citations)

        focus_files = self._extract_focus_files(spec.goal)
        context = dossier.for_section(
            needs, max_chars=self.section_max_chars,
            focus_files=focus_files, orientation_chars=self.orientation_chars,
            chunks_per_file=self.chunks_per_file)
        digest = self._problems_digest(done_bodies, spec, policy)
        style = self._load_prompt(profile.style_prompt)
        section_tpl = self._load_prompt(profile.section_prompt)

        # effective_spec, а не spec: минимум в промпте должен совпадать
        # с минимумом, который проверяет валидатор.
        user_prompt = self._build_user_prompt(
            effective_spec, profile, context, digest, section_tpl, citations)

        messages: List[Dict[str, str]] = [
            {"role": "system", "content": style},
            {"role": "user", "content": user_prompt},
        ]

        total_attempts = 0
        last_detail = ""

        # ── Ступень 1: INITIAL ───────────────────────────────
        stage = RetryStage.INITIAL
        max_initial = self.retries + 1
        for attempt in range(1, max_initial + 1):
            if self.stop_event and self.stop_event.is_set():
                return "", total_attempts, stage

            total_attempts += 1
            res = await self._call_llm(messages, spec.role, stage)
            if res is None:
                last_detail = "ответ не получен"
                continue

            body = self._normalize(res, spec)

            # Дегенерация → переход на degen_retry
            if res.stop_reason == StopReason.DEGENERATED:
                last_detail = f"дегенерация ({res.detail})"
                console.print(f"   ⚠ попытка {total_attempts} [{stage.value}]: "
                              f"{last_detail} → переход на degen_retry", markup=False)
                stage = RetryStage.DEGEN_RETRY
                break

            # Пустая обрезка → проверка размышления
            if res.stop_reason == StopReason.TRUNCATED and not body.strip():
                current_profile = self._get_current_profile(spec)
                if current_profile is not None and not current_profile.thinking:
                    # Размышление уже выключено — ступень не поможет
                    last_detail = (f"пустая обрезка ({res.detail}); "
                                   f"размышление выключено, "
                                   f"бюджет={current_profile.max_tokens}")
                    console.print(f"   ⚠ попытка {total_attempts} [{stage.value}]: "
                                  f"{last_detail} → TODO", markup=False)
                    return self._make_todo(last_detail), total_attempts, RetryStage.TODO

                # Размышление включено — переход на thinking_off
                last_detail = f"пустая обрезка ({res.detail})"
                console.print(f"   ⚠ попытка {total_attempts} [{stage.value}]: "
                              f"{last_detail} → переход на thinking_off", markup=False)
                stage = RetryStage.THINKING_OFF
                break

            # Непустая обрезка
            if res.stop_reason == StopReason.TRUNCATED and body.strip():
                trimmed = self._trim_to_complete(body)
                if trimmed and len(trimmed) >= min_chars:
                    body = trimmed
                    console.print(f"   ⚠ обрезано по бюджету токенов, "
                                  f"отброшено {len(res.text) - len(trimmed)} симв.")
                    vr = validate_section(body, effective_spec, dossier,
                                          "truncated_trimmed")
                    self._print_warnings(vr)
                    if not vr.errors:
                        return body, total_attempts, stage
                    last_detail = "; ".join(vr.errors)
                    stage = RetryStage.VALIDATION_RETRY
                    messages = self._add_retry_message(
                        messages, res.text, self._retry_hint(vr.errors))
                    break
                else:
                    last_detail = (f"обрезка: после обрезки "
                                   f"{len(trimmed or '')} < {min_chars}")
                    console.print(f"   ⚠ попытка {total_attempts} [{stage.value}]: "
                                  f"{last_detail} → переход на truncation_retry",
                                  markup=False)
                    stage = RetryStage.TRUNCATION_RETRY
                    break

            # Ошибка генерации (не DONE, не TRUNCATED, не DEGENERATED)
            if res.stop_reason != StopReason.DONE:
                last_detail = f"генерация не завершена: {res.stop_reason.value}"
                if res.detail:
                    last_detail += f"; {res.detail}"
                console.print(f"   ✗ попытка {total_attempts} [{stage.value}]: "
                              f"{last_detail}", markup=False)
                continue

            if not body.strip():
                last_detail = "пустое тело секции"
                console.print(f"   ✗ попытка {total_attempts} [{stage.value}]: "
                              f"{last_detail}", markup=False)
                continue

            vr = validate_section(body, effective_spec, dossier,
                                  res.stop_reason.value)
            self._print_warnings(vr)
            if not vr.errors:
                return body, total_attempts, stage

            for p in vr.errors:
                console.print(f"   ✗ попытка {total_attempts} [{stage.value}]: {p}",
                              markup=False)
            last_detail = "; ".join(vr.errors)
            stage = RetryStage.VALIDATION_RETRY
            messages = self._add_retry_message(
                messages, res.text, self._retry_hint(vr.errors))
            break

        # ── Ступень 2: THINKING_OFF ──────────────────────────
        if stage == RetryStage.THINKING_OFF:
            if self.stop_event and self.stop_event.is_set():
                return "", total_attempts, stage

            total_attempts += 1

            # Использовать recovery_profile, а не structured
            current_profile = self._get_current_profile(spec)
            recovery_name = "structured"  # fallback
            if current_profile is not None:
                recovery = self.profile_resolver.resolve_recovery_profile(current_profile)
                if recovery is not None:
                    recovery_name = recovery.name
                    console.print(f"   ↻ попытка {total_attempts} [{stage.value}]: "
                                  f"повтор с recovery-профилем {recovery.name} "
                                  f"(бюджет={recovery.max_tokens}, t°={recovery.temperature}, "
                                  f"thinking=false)", markup=False)
                else:
                    console.print(f"   ↻ попытка {total_attempts} [{stage.value}]: "
                                  f"повтор с fallback structured "
                                  f"(recovery_profile не задан)", markup=False)
            else:
                console.print(f"   ↻ попытка {total_attempts} [{stage.value}]: "
                              f"повтор с fallback structured "
                              f"(резолвер недоступен)", markup=False)

            res = await self._call_llm(messages, spec.role, stage,
                                       call_profile_override=recovery_name)
            if res is not None:
                body = self._normalize(res, spec)
                status_for_validation = res.stop_reason.value
                acceptable = True

                if res.stop_reason == StopReason.TRUNCATED:
                    trimmed = self._trim_to_complete(body)
                    if trimmed and len(trimmed) >= min_chars:
                        body = trimmed
                        status_for_validation = "truncated_trimmed"
                    else:
                        acceptable = False
                        last_detail = (f"thinking_off: после обрезки "
                                       f"{len(trimmed or '')} < {min_chars}")

                if acceptable and body.strip() and res.stop_reason in (
                        StopReason.DONE, StopReason.TRUNCATED):
                    vr = validate_section(body, effective_spec, dossier,
                                          status_for_validation)
                    self._print_warnings(vr)
                    if not vr.errors:
                        return body, total_attempts, stage
                    last_detail = "; ".join(vr.errors)
                elif acceptable:
                    last_detail = f"thinking_off: {res.stop_reason.value}"
                    if res.detail:
                        last_detail += f"; {res.detail}"

            return self._make_todo(last_detail), total_attempts, RetryStage.TODO

        # ── Ступень 3: VALIDATION_RETRY ──────────────────────
        if stage == RetryStage.VALIDATION_RETRY:
            for attempt in range(1, self.retries + 1):
                if self.stop_event and self.stop_event.is_set():
                    return "", total_attempts, stage

                total_attempts += 1
                console.print(f"   ↻ попытка {total_attempts} [{stage.value}]: "
                              f"исправление замечаний ({attempt}/{self.retries})",
                              markup=False)

                res = await self._call_llm(messages, spec.role, stage)
                if res is None:
                    continue

                body = self._normalize(res, spec)
                status_for_validation = res.stop_reason.value

                if res.stop_reason == StopReason.TRUNCATED and body.strip():
                    trimmed = self._trim_to_complete(body)
                    if trimmed and len(trimmed) >= min_chars:
                        body = trimmed
                        status_for_validation = "truncated_trimmed"

                if res.stop_reason not in (StopReason.DONE, StopReason.TRUNCATED):
                    last_detail = f"validation_retry: {res.stop_reason.value}"
                    console.print(f"   ✗ попытка {total_attempts} [{stage.value}]: "
                                  f"{last_detail}", markup=False)
                    continue

                if not body.strip():
                    last_detail = "validation_retry: пустое тело"
                    console.print(f"   ✗ попытка {total_attempts} [{stage.value}]: "
                                  f"{last_detail}", markup=False)
                    continue

                vr = validate_section(body, effective_spec, dossier,
                                      status_for_validation)
                self._print_warnings(vr)
                if not vr.errors:
                    return body, total_attempts, stage

                for p in vr.errors:
                    console.print(f"   ✗ попытка {total_attempts} [{stage.value}]: {p}",
                                  markup=False)
                last_detail = "; ".join(vr.errors)
                messages = self._add_retry_message(
                    messages, res.text, self._retry_hint(vr.errors))

            return self._make_todo(last_detail), total_attempts, RetryStage.TODO

        # ── Ступень 4: TRUNCATION_RETRY ──────────────────────
        if stage == RetryStage.TRUNCATION_RETRY:
            if self.stop_event and self.stop_event.is_set():
                return "", total_attempts, stage

            total_attempts += 1
            console.print(f"   ↻ попытка {total_attempts} [{stage.value}]: "
                          f"повтор с требованием сократить объём", markup=False)

            truncation_hint = (
                "ТЕКСТ БЫЛ ОБОРВАН ИЗ-ЗА ПРЕВЫШЕНИЯ БЮДЖЕТА ТОКЕНОВ. "
                "НАПИШИ СУЩЕСТВЕННО КОРОЧЕ: сократи объём минимум вдвое, "
                "убери повторы и избыточные детали, сохрани ключевые факты.")
            messages = self._add_retry_message(messages, "", truncation_hint)

            res = await self._call_llm(messages, spec.role, stage)
            if res is not None:
                body = self._normalize(res, spec)
                status_for_validation = res.stop_reason.value
                acceptable = True

                if res.stop_reason == StopReason.TRUNCATED:
                    trimmed = self._trim_to_complete(body)
                    if trimmed and len(trimmed) >= min_chars:
                        body = trimmed
                        status_for_validation = "truncated_trimmed"
                    else:
                        acceptable = False
                        last_detail = (f"truncation_retry: после обрезки "
                                       f"{len(trimmed or '')} < {min_chars}")

                if acceptable and body.strip() and res.stop_reason in (
                        StopReason.DONE, StopReason.TRUNCATED):
                    vr = validate_section(body, effective_spec, dossier,
                                          status_for_validation)
                    self._print_warnings(vr)
                    if not vr.errors:
                        return body, total_attempts, stage
                    last_detail = "; ".join(vr.errors)
                elif acceptable:
                    last_detail = f"truncation_retry: {res.stop_reason.value}"
                    if res.detail:
                        last_detail += f"; {res.detail}"

            return self._make_todo(last_detail), total_attempts, RetryStage.TODO

        # ── Ступень 5: DEGEN_RETRY ───────────────────────────
        if stage == RetryStage.DEGEN_RETRY:
            if self.stop_event and self.stop_event.is_set():
                return "", total_attempts, stage

            total_attempts += 1

            # Вычисляем override-параметры сэмплирования
            base_temp = float(self.config.get("llm", {}).get("temperature", 0.2))
            new_temp = min(base_temp + self.degen_temperature_add,
                           self.degen_max_temperature)
            new_rp = self.degen_repeat_penalty

            console.print(f"   ↻ попытка {total_attempts} [{stage.value}]: "
                          f"t°={new_temp:.2f} (было {base_temp:.2f}), "
                          f"repeat_penalty={new_rp}", markup=False)

            res = await self._call_llm(
                messages, spec.role, stage,
                temperature_override=new_temp,
                repeat_penalty_override=new_rp)

            if res is not None:
                body = self._normalize(res, spec)

                # Успех на degen_retry
                if res.stop_reason == StopReason.DONE and body.strip():
                    vr = validate_section(body, effective_spec, dossier,
                                          res.stop_reason.value)
                    self._print_warnings(vr)
                    if not vr.errors:
                        return body, total_attempts, stage
                    last_detail = "; ".join(vr.errors)
                elif res.stop_reason == StopReason.TRUNCATED and body.strip():
                    trimmed = self._trim_to_complete(body)
                    if trimmed and len(trimmed) >= min_chars:
                        body = trimmed
                        vr = validate_section(body, effective_spec, dossier,
                                              "truncated_trimmed")
                        self._print_warnings(vr)
                        if not vr.errors:
                            return body, total_attempts, stage
                        last_detail = "; ".join(vr.errors)
                    else:
                        last_detail = (f"degen_retry: после обрезки "
                                       f"{len(trimmed or '')} < {min_chars}")
                else:
                    # Повторная дегенерация или другой отказ → TODO
                    last_detail = f"degen_retry: {res.stop_reason.value}"
                    if res.detail:
                        last_detail += f"; {res.detail}"
            else:
                last_detail = "degen_retry: ответ не получен"

            return self._make_todo(last_detail), total_attempts, RetryStage.TODO

        # ── Исчерпание initial без перехода ──────────────────
        return self._make_todo(last_detail), total_attempts, RetryStage.TODO

    # ── вызов LLM с управлением контекстом ───────────────────

    async def _call_llm(self, messages: List[Dict[str, str]],
                        role: str, stage: RetryStage,
                        call_profile_override: Optional[str] = None,
                        temperature_override: Optional[float] = None,
                        repeat_penalty_override: Optional[float] = None) -> Any:
        """
        Вызывает llm.complete с установкой контекста роли и опциональными
        override параметров.

        call_profile_override — одноразовый override профиля (ступень thinking_off).
        temperature_override, repeat_penalty_override — override параметров
        сэмплирования (ступень degen_retry). Не влияют на профиль.

        После clear_role() в finally одноразовые принуждения снимаются.
        """
        if self.profile_resolver is not None:
            self.profile_resolver.set_context(
                role=role, call_override=call_profile_override)
        if self.telemetry is not None and hasattr(self.telemetry, "set_context"):
            prof_name = None
            if self.profile_resolver is not None:
                try:
                    prof_name = self.profile_resolver.resolve("section").name
                except Exception:
                    pass
            forced_scope = ""
            if hasattr(self.profile_resolver, "forced_scope"):
                forced_scope = self.profile_resolver.forced_scope()
            self.telemetry.set_context(kind="section", profile=prof_name,
                                       forced=bool(forced_scope))
        try:
            return await self.llm.complete(
                messages, kind="section",
                temperature_override=temperature_override,
                repeat_penalty_override=repeat_penalty_override,
                call_profile_override=call_profile_override)
        finally:
            if self.profile_resolver is not None:
                self.profile_resolver.clear_role()

    def _get_current_profile(self, spec: SectionSpec) -> Any:
        """Возвращает профиль для текущей роли через резолвер."""
        if self.profile_resolver is None:
            return None
        try:
            self.profile_resolver.set_context(role=spec.role)
            return self.profile_resolver.resolve("section")
        except Exception:
            return None
        finally:
            self.profile_resolver.clear_role()

    # ── вспомогательное ──────────────────────────────────────

    @staticmethod
    def _normalize(res: Any, spec: SectionSpec) -> str:
        if not res.text:
            return ""
        body = normalize_body(
            res.text, spec.title,
            heading_base_level=getattr(spec, "heading_base_level", 3))
        # Вырезаем завершающие абзацы с мета-утечками, чтобы не тратить
        # повторный вызов модели на их удаление.
        body, stripped = strip_meta_leaks(body)
        if stripped:
            console.print(f"   [dim]вырезано абзацев с мета-утечками: {stripped}[/dim]")
        return body

    @staticmethod
    def _print_warnings(vr: Any) -> None:
        for w in getattr(vr, "warnings", []) or []:
            console.print(f"   предупреждения: {w}", markup=False)

    @staticmethod
    def _add_retry_message(messages: List[Dict[str, str]],
                           assistant_text: str, hint: str) -> List[Dict[str, str]]:
        out = list(messages)
        if assistant_text:
            out.append({"role": "assistant", "content": assistant_text})
        out.append({"role": "user", "content": hint})
        return out

    @staticmethod
    def _make_todo(detail: str) -> str:
        return f"> **TODO:** {detail}" if detail else "> Секция не была сгенерирована."

    @staticmethod
    def _build_user_prompt(spec: SectionSpec, profile: ProductProfile,
                           context: str, digest: str, template: str,
                           citations: bool) -> str:
        parts = [
            f"ПРОДУКТ: {profile.title}",
            f"СЕКЦИЯ: {spec.title}",
            f"РОЛЬ: {spec.role}",
            f"МИНИМАЛЬНЫЙ ОБЪЁМ: {spec.min_chars} символов связного текста",
        ]
        if spec.goal:
            parts.append(f"ЦЕЛЬ: {spec.goal}")
        if citations:
            parts.append("ТРЕБОВАНИЕ: каждая проблема должна содержать ссылку на код "
                         "(file.py:строка или file.py, строки N–M).")
        if digest:
            parts.append("ВЫЖИМКИ ГОТОВЫХ СЕКЦИЙ (опирайся, не пересказывай):\n"
                         + digest)
        parts.append(f"ФАКТЫ О РЕПОЗИТОРИИ:\n{context}")
        if template:
            parts.append(f"ШАБЛОН ОТВЕТА:\n{template}")
        return "\n\n".join(parts)

    def _problems_digest(self, done_bodies: Dict[str, str],
                         spec: SectionSpec, policy: Any) -> str:
        """
        Выжимки готовых секций для ролей, которые от них зависят.

        Перечень зависимостей берётся из depends_on плана или политики роли,
        а не из жёсткого списка имён: новые роли review и doc подключаются
        без правки этого метода. Отбор точный по идентификаторам секций;
        если идентификаторы не совпали с ролями, берутся все готовые секции
        (в топологическом порядке они уже включают зависимости).
        """
        deps = list(getattr(spec, "depends_on", None)
                    or getattr(policy, "depends_on", None) or [])
        if not deps:
            return ""

        picked = {sid: body for sid, body in done_bodies.items() if sid in deps}
        if not picked:
            picked = dict(done_bodies)

        lines = []
        for sid, body in picked.items():
            text = body.strip()
            if not text or text.startswith("> **TODO:**"):
                continue
            excerpt = text[:self.digest_max_chars]
            if len(text) > self.digest_max_chars:
                excerpt += "…"
            lines.append(f"--- {sid} ---\n{excerpt}")
        return "\n\n".join(lines)

    @staticmethod
    def _extract_focus_files(goal: str) -> List[str]:
        if not goal:
            return []
        files = []
        for part in goal.replace(",", " ").replace(";", " ").split():
            if "." in part and "/" not in part and len(part) < 80:
                files.append(part)
        return files

    @staticmethod
    def _focus_files(spec: SectionSpec, dossier: Any = None) -> List[str]:
        """Совместимость с тестами: сигнатура (spec, dossier)."""
        return SectionBuilder._extract_focus_files(getattr(spec, "goal", ""))

    @staticmethod
    def _load_prompt(path: str) -> str:
        if not path:
            return ""
        p = Path(path)
        if not p.is_file():
            return ""
        return p.read_text(encoding="utf-8").strip()

    @staticmethod
    def _retry_hint(problems: List[str]) -> str:
        hints = []
        for p in problems:
            low = p.lower()
            if "ссылк" in low or "цитат" in low:
                hints.append("добавь ссылки на конкретные файлы и строки кода")
            elif "мета-утечка" in low:
                hints.append(META_LEAK_HINT)
            elif "короч" in low or "минимум" in low or "объём" in low:
                hints.append("увеличь объём текста")
            elif "повтор" in low or "дословн" in low:
                hints.append("переформулируй, избегай дословных повторов")
            elif "json" in low or "@@" in low:
                hints.append("убери технические артефакты из текста")
            else:
                hints.append("исправь замечание")
        unique = list(dict.fromkeys(hints))
        return ("ИСПРАВЬ СЛЕДУЮЩИЕ ЗАМЕЧАНИЯ И НАПИШИ СЕКЦИЮ ЗАНОВО:\n- "
                + "\n- ".join(unique))

    @staticmethod
    def _trim_to_complete(text: str) -> str:
        if not text:
            return ""
        paragraphs = text.split("\n\n")
        good = []
        for p in paragraphs:
            stripped = p.strip()
            if not stripped:
                continue
            if stripped.startswith("```") and not stripped.endswith("```"):
                break
            good.append(p)
        return "\n\n".join(good).strip()

    @staticmethod
    def _load_or_create(manifest_path: Path, profile: ProductProfile,
                        plan: Plan) -> Manifest:
        if manifest_path.is_file():
            m = Manifest.load(manifest_path)
            if m.plan_fingerprint == plan.fingerprint:
                return m
            console.print("[yellow]⚠ План изменился (fingerprint) — сборка заново[/yellow]")
        records = [SectionRecord(id=s.id, title=s.title, role=s.role,
                                 status=SectionStatus.TODO)
                   for s in plan.sections]
        return Manifest(product=profile.key, repo_path=".",
                        output_file=profile.output_file,
                        plan_fingerprint=plan.fingerprint,
                        status=BuildStatus.EMPTY, sections=records)
