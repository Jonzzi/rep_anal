"""
assembler.py — сборка итогового документа из секций (этап 12).

Поддерживает два режима:
  - Плоский (без каркаса): порядок секций = порядок плана. Для doc и review.
  - Каркасный (с document_outline): обход дерева узлов, нумерация разделов,
    заглушки для отсутствующих обязательных разделов, приложение.
    Для soft_descr и будущих продуктов ГОСТ.

Содержание в Markdown не генерируется. В DOCX (этап 14) будет автособираемое
оглавление полем Word.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from rich.console import Console

from dossier import Dossier
from manifest import BuildStatus, Manifest
from mermaid import generate_class_diagram
from planner import Plan
from profiles import OutlineNode, ProductProfile
from tables import build_tables

console = Console()


@dataclass
class AssemblyReport:
    path: Path
    status: str
    sections_total: int
    sections_done: int
    sections_todo: int
    has_mermaid: bool = False
    chars: int = 0
    detail: str = ""

    @property
    def ok(self) -> bool:
        return self.status in (BuildStatus.FULL, BuildStatus.PARTIAL) and self.chars > 0


class Assembler:
    def __init__(self, config: Dict[str, Any]):
        self.config = config

    def assemble(self, profile: ProductProfile, plan: Plan, manifest: Manifest,
                 workdir: Path, dossier: Dossier, repo_path: Path) -> AssemblyReport:
        out_dir = repo_path / "docs"
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / profile.output_file

        stats = manifest.stats()
        todo_ids = manifest.todo_ids()

        parts: List[str] = []

        # ── Шапка ────────────────────────────────────────────
        parts.append(f"# {profile.title}\n")
        meta_lines = [
            f"- **Репозиторий:** `{repo_path}`",
            f"- **Дата:** {datetime.now().strftime('%Y-%m-%d %H:%M')}",
            f"- **Статус:** {manifest.status.upper()}",
            f"- **Секций:** {stats['done']}/{stats['sections_total']} готово",
            f"- **План:** `{plan.fingerprint}` ({plan.source})",
        ]
        parts.append("\n".join(meta_lines) + "\n")

        # Баннер при partial
        if manifest.status == BuildStatus.PARTIAL and todo_ids:
            parts.append("> ⚠️ **Отчёт неполный.** Следующие секции требуют доработки "
                         f"или повторного запуска: {', '.join(todo_ids)}.\n")

        # ── Сборка ───────────────────────────────────────────
        if profile.document_outline:
            self._assemble_outline(parts, profile, plan, manifest, workdir, dossier)
        else:
            self._assemble_flat(parts, profile, plan, manifest, workdir, dossier)

        # ── Подвал ───────────────────────────────────────────
        parts.append("\n\n---\n")
        parts.append(f"*Сгенерировано автоматически. Статус: {manifest.status.upper()}, "
                     f"попыток: {stats['attempts_total']}, "
                     f"объём: {stats['chars_total']} символов.*")

        content = "\n".join(parts)
        out_path.write_text(content, encoding="utf-8")

        report = AssemblyReport(
            path=out_path, status=manifest.status,
            sections_total=stats['sections_total'],
            sections_done=stats["done"], sections_todo=len(todo_ids),
            has_mermaid=self._has_mermaid(plan),
            chars=len(content))
        color = "green" if manifest.status == BuildStatus.FULL else "yellow"
        console.print(f"[{color}]📄 {out_path} ({report.chars} симв., "
                      f"{report.sections_done}/{report.sections_total} секций, "
                      f"mermaid={'да' if report.has_mermaid else 'нет'})[/{color}]")
        return report

    # ── Плоская сборка (doc, review) ─────────────────────────

    def _assemble_flat(self, parts: List[str], profile: ProductProfile,
                       plan: Plan, manifest: Manifest, workdir: Path,
                       dossier: Dossier) -> None:
        mermaid_block = ""
        mermaid_section_id: Optional[str] = None
        for spec in plan.sections:
            if spec.mermaid == "class_diagram":
                mermaid_section_id = spec.id
                if not mermaid_block:
                    mermaid_block = generate_class_diagram(dossier.all_classes())
                break

        for spec in plan.sections:
            rec = manifest.record(spec.id)
            body = self._read_section(workdir, rec)
            if body is None:
                body = f"> Секция «{spec.title}» не была сгенерирована."

            parts.append(f"\n## {spec.title}\n")
            parts.append(body)

            if spec.id == mermaid_section_id and mermaid_block:
                parts.append("\n\n### Диаграмма классов\n")
                parts.append(mermaid_block)

            if spec.tables:
                block = build_tables(spec.tables, dossier)
                if block:
                    parts.append("\n\n" + block)

    # ── Каркасная сборка (soft_descr, ГОСТ) ──────────────────

    def _assemble_outline(self, parts: List[str], profile: ProductProfile,
                          plan: Plan, manifest: Manifest, workdir: Path,
                          dossier: Dossier) -> None:
        # Индекс секций по ролям для быстрого поиска
        role_to_specs: Dict[str, List] = {}
        for spec in plan.sections:
            role_to_specs.setdefault(spec.role, []).append(spec)

        # Реквизиты для раздела «Общие сведения»
        requisites = self.config.get("requisites", {})

        # Обход каркаса
        appendix_parts: List[str] = []
        for node in profile.document_outline:
            self._render_node(parts, node, profile, plan, manifest, workdir,
                              dossier, role_to_specs, requisites, appendix_parts)

        # Приложение в конце
        if appendix_parts:
            parts.append("\n\n---\n")
            parts.extend(appendix_parts)

    def _render_node(self, parts: List[str], node: OutlineNode,
                     profile: ProductProfile, plan: Plan, manifest: Manifest,
                     workdir: Path, dossier: Dossier,
                     role_to_specs: Dict[str, List],
                     requisites: Dict[str, str],
                     appendix_parts: List[str]) -> None:
        target = appendix_parts if node.is_appendix else parts
        prefix = "#" * node.heading_level

        if node.is_appendix:
            target.append(f"\n{prefix} Приложение {node.number}. {node.title}\n")
        else:
            target.append(f"\n{prefix} {node.number} {node.title}\n")

        # Листовой узел с ролью → контент секции
        if node.role and not node.children:
            specs = role_to_specs.get(node.role, [])
            if specs:
                spec = specs[0]
                rec = manifest.record(spec.id)
                body = self._read_section(workdir, rec)
                if body is None:
                    body = (f"> Раздел «{node.title}» не был сгенерирован. "
                            f"Требуется доработка или повторный запуск.")
                target.append(body)

                if spec.tables:
                    block = build_tables(spec.tables, dossier)
                    if block:
                        target.append("\n\n" + block)

                if spec.mermaid == "class_diagram":
                    block = generate_class_diagram(dossier.all_classes())
                    if block:
                        target.append("\n\n### Диаграмма классов\n")
                        target.append(block)
            else:
                target.append(f"> Раздел «{node.title}» не был сгенерирован. "
                              f"Требуется доработка или повторный запуск.")

        # ← НОВОЕ: узел с таблицами, но без роли (например, приложение)
        elif not node.role and node.tables:
            block = build_tables(node.tables, dossier)
            if block:
                target.append("\n\n" + block)

        # Специальная обработка раздела «Общие сведения» — реквизиты
        if node.role == "general_info" or node.number == "1":
            self._render_requisites(target, requisites, dossier)

        # Рекурсивный обход дочерних узлов
        for child in node.children:
            self._render_node(target if not child.is_appendix else appendix_parts,
                              child, profile, plan, manifest, workdir,
                              dossier, role_to_specs, requisites, appendix_parts)

    def _render_requisites(self, parts: List[str], requisites: Dict[str, str],
                           dossier: Dossier) -> None:
        """Реквизиты раздела «Общие сведения» по ГОСТ 19.402-78 п. 4."""
        designation = requisites.get("designation", "[УТОЧНИТЬ]")
        name = requisites.get("name", "[УТОЧНИТЬ]")
        org = requisites.get("organization", "[УТОЧНИТЬ]")

        # Языки программирования из фактов
        languages = set()
        for mod in dossier.modules.values():
            languages.add("Python")
        lang_str = ", ".join(sorted(languages)) if languages else "[УТОЧНИТЬ]"

        # Необходимое ПО из зависимостей
        deps_list = []
        for fname, deps in dossier.deps.items():
            deps_list.extend(deps)
        sw_str = "; ".join(sorted(set(deps_list))) if deps_list else "[УТОЧНИТЬ]"

        parts.append(f"\n**Обозначение программы:** {designation}")
        parts.append(f"**Наименование программы:** {name}")
        parts.append(f"**Организация-разработчик:** {org}")
        parts.append(f"**Языки программирования:** {lang_str}")
        parts.append(f"**Необходимое программное обеспечение:** {sw_str}\n")

    @staticmethod
    def _has_mermaid(plan: Plan) -> bool:
        return any(s.mermaid == "class_diagram" for s in plan.sections)

    @staticmethod
    def _read_section(workdir: Path, rec) -> Optional[str]:
        if rec is None or not rec.file:
            return None
        p = workdir / rec.file
        if not p.is_file():
            return None
        return p.read_text(encoding="utf-8").strip()
