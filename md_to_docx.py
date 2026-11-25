"""
md_to_docx.py — конвертация Markdown в DOCX по ГОСТ 19.105-78 (этап 14).

Оформление: Arial 12 пт, интервал 1,5, поля 30/10/20/20 мм, абзацный отступ 1,25 см,
выравнивание по ширине. Заголовки Heading 1–3 необходимы для автособираемого оглавления.
Оглавление вставляется полем Word; при открытии документа принудительно обновляется.
Аннотация генерируется автоматически из первых абзацев разделов.

Поддерживаемое подмножество Markdown:
  - заголовки # / ## / ###
  - абзацы, списки (маркированные и нумерованные)
  - таблицы с сеткой и выделенной шапкой (через mdit-py-plugins)
  - ограждённые блоки кода (```)
  - inline-код, полужирный, курсив, ссылки
  - цитаты (blockquote)
  - пометки [УТОЧНИТЬ]

Изображения и HTML-вставки не поддерживаются.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn, nsdecls
from docx.oxml.parser import parse_xml
from docx.shared import Cm, Mm, Pt, RGBColor
from docx.table import Table
from docx.text.paragraph import Paragraph
from docx.text.run import Run
from markdown_it import MarkdownIt


# ── единицы и константы ──────────────────────────────────────

MAIN_FONT = "Arial"
MAIN_SIZE = Pt(12)
CODE_FONT = "Courier New"
CODE_SIZE = Pt(10)
PARAGRAPH_INDENT = Cm(1.25)
LINE_SPACING = 1.5
MARGINS = {"top": Mm(20), "bottom": Mm(20), "left": Mm(30), "right": Mm(10)}

PLACEHOLDER_RX = re.compile(r"\[УТОЧНИТЬ\]", re.IGNORECASE)


# ── статистика ───────────────────────────────────────────────

@dataclass
class ConversionReport:
    path: Path
    headings: int = 0
    paragraphs: int = 0
    tables: int = 0
    code_blocks: int = 0
    lists: int = 0
    placeholders: int = 0
    annotations: int = 0
    has_toc: bool = False
    ok: bool = False
    detail: str = ""


# ── основной конвертер ───────────────────────────────────────

class MdToDocxConverter:
    def __init__(self, title: str = "", requisites: Optional[Dict[str, str]] = None):
        self.title = title
        self.requisites = requisites or {}
        self._md = MarkdownIt("commonmark", {"html": False, "linkify": False,
                                             "typographer": False})
        self._md.enable("table")   # ← встроенное правило markdown-it-py
        self._list_stack: List[dict] = []

    def convert(self, md_path: Path, docx_path: Path) -> ConversionReport:
        md_path = Path(md_path)
        docx_path = Path(docx_path)
        report = ConversionReport(path=docx_path)
        try:
            md_text = md_path.read_text(encoding="utf-8")
        except OSError as e:
            report.detail = f"не удалось прочитать MD: {e}"
            return report

        doc = Document()
        self._setup_page(doc)
        self._setup_styles(doc)

        # Порядок: заголовок + TOC → аннотация → основной текст
        self._inject_toc(doc, report)
        self._inject_annotation(doc, md_text, report)

        tokens = self._md.parse(md_text)
        self._walk_tokens(doc, tokens, report)

        self._enable_update_fields(doc)
        self._set_document_title(doc)
        self._highlight_placeholders(doc, report)

        try:
            docx_path.parent.mkdir(parents=True, exist_ok=True)
            doc.save(docx_path)
        except OSError as e:
            report.detail = f"не удалось сохранить DOCX: {e}"
            return report

        report.ok = True
        return report

    # ── настройка страницы и стилей ──────────────────────────

    @staticmethod
    def _setup_page(doc: Document) -> None:
        section = doc.sections[0]
        section.page_height = Mm(297)
        section.page_width = Mm(210)
        section.top_margin = MARGINS["top"]
        section.bottom_margin = MARGINS["bottom"]
        section.left_margin = MARGINS["left"]
        section.right_margin = MARGINS["right"]

    def _setup_styles(self, doc: Document) -> None:
        """Настраивает стандартные стили под требования ГОСТ."""
        # Normal
        normal = doc.styles["Normal"]
        normal.font.name = MAIN_FONT
        normal.font.size = MAIN_SIZE
        normal.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        normal.paragraph_format.line_spacing = LINE_SPACING
        normal.paragraph_format.first_line_indent = PARAGRAPH_INDENT
        normal.paragraph_format.space_after = Pt(6)

        # Заголовки
        for level in (1, 2, 3):
            name = f"Heading {level}"
            style = doc.styles[name]
            style.font.name = MAIN_FONT
            style.font.size = Pt({1: 16, 2: 14, 3: 12}[level])
            style.font.bold = True
            style.font.color.rgb = RGBColor(0, 0, 0)
            style.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT
            style.paragraph_format.line_spacing = LINE_SPACING
            style.paragraph_format.first_line_indent = Cm(0)
            style.paragraph_format.space_before = Pt(12)
            style.paragraph_format.space_after = Pt(6)
            style.paragraph_format.keep_with_next = True

        # Стиль для кода
        try:
            code_style = doc.styles.add_style("CodeBlock", 1)
        except ValueError:
            code_style = doc.styles["CodeBlock"]
        code_style.font.name = CODE_FONT
        code_style.font.size = CODE_SIZE
        code_style.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT
        code_style.paragraph_format.line_spacing = 1.0
        code_style.paragraph_format.first_line_indent = Cm(0)
        code_style.paragraph_format.left_indent = Cm(1.0)
        code_style.paragraph_format.space_after = Pt(3)

        # Стиль для цитат
        try:
            quote_style = doc.styles.add_style("BlockQuote", 1)
        except ValueError:
            quote_style = doc.styles["BlockQuote"]
        quote_style.font.name = MAIN_FONT
        quote_style.font.size = MAIN_SIZE
        quote_style.font.italic = True
        quote_style.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        quote_style.paragraph_format.line_spacing = LINE_SPACING
        quote_style.paragraph_format.first_line_indent = Cm(0)
        quote_style.paragraph_format.left_indent = Cm(1.5)
        quote_style.paragraph_format.space_after = Pt(6)

    def _set_document_title(self, doc: Document) -> None:
        if not self.title:
            return
        props = doc.core_properties
        props.title = self.title
        props.author = self.requisites.get("organization", "")

    # ── оглавление ───────────────────────────────────────────

    def _inject_toc(self, doc: Document, report: ConversionReport) -> None:
        """Вставляет поле оглавления в начало документа."""
        if not self.title:
            return

        # Заголовок документа (H1) — только если его нет в Markdown
        # Проверяем, есть ли # в начале текста
        # Если нет — добавляем
        # Но проще: всегда добавляем заголовок, а в Markdown его убираем при генерации
        # Для простоты: добавляем заголовок здесь
        doc.add_paragraph(self.title, style="Heading 1")

        # TOC-поле с заглушкой
        p = doc.add_paragraph(style="Normal")
        p.paragraph_format.first_line_indent = Cm(0)
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        r = p.add_run("Оглавление")
        r.font.bold = True
        r.font.size = MAIN_SIZE

        toc_p = doc.add_paragraph(style="Normal")
        toc_p.paragraph_format.first_line_indent = Cm(0)
        toc_p.alignment = WD_ALIGN_PARAGRAPH.LEFT

        # Поле TOC: TOC \o "1-3" \h \z \u
        fld_begin = parse_xml(
            f'<w:r {nsdecls("w")}>'
            '  <w:rPr><w:noProof/></w:rPr>'
            '  <w:fldChar w:fldCharType="begin"/>'
            '</w:r>'
        )
        fld_instr = parse_xml(
            f'<w:r {nsdecls("w")}>'
            '  <w:rPr><w:noProof/></w:rPr>'
            '  <w:instrText xml:space="preserve"> TOC \\o "1-3" \\h \\z \\u </w:instrText>'
            '</w:r>'
        )
        fld_separate = parse_xml(
            f'<w:r {nsdecls("w")}>'
            '  <w:rPr><w:noProof/></w:rPr>'
            '  <w:fldChar w:fldCharType="separate"/>'
            '</w:r>'
        )
        fld_end = parse_xml(
            f'<w:r {nsdecls("w")}>'
            '  <w:rPr><w:noProof/></w:rPr>'
            '  <w:fldChar w:fldCharType="end"/>'
            '</w:r>'
        )
        toc_p._p.append(fld_begin)
        toc_p._p.append(fld_instr)
        toc_p._p.append(fld_separate)

        # Текстовая заглушка между separate и end
        placeholder_run = OxmlElement("w:r")
        r_pr = OxmlElement("w:rPr")
        placeholder_run.append(r_pr)
        t = OxmlElement("w:t")
        t.set(qn("xml:space"), "preserve")
        t.text = "[Обновите оглавление в Word: ПКМ → Обновить поле]"
        placeholder_run.append(t)
        toc_p._p.append(placeholder_run)

        toc_p._p.append(fld_end)

        report.has_toc = True

    # ── аннотация ────────────────────────────────────────────

    def _inject_annotation(self, doc: Document, md_text: str,
                           report: ConversionReport) -> None:
        """
        Генерирует аннотацию из первых абзацев разделов H2.
        Вставляет заголовок "Аннотация" (H1) и один абзац с кратким описанием.
        """
        tokens = self._md.parse(md_text)
        annotations = []

        i = 0
        while i < len(tokens):
            tok = tokens[i]
            if tok.type == "heading_open" and tok.tag == "h2":
                # Ищем следующий paragraph после заголовка
                j = i + 1
                while j < len(tokens):
                    if tokens[j].type == "paragraph_open":
                        # Берём inline-содержимое параграфа
                        inline_tok = None
                        for k in range(j + 1, len(tokens)):
                            if tokens[k].type == "inline":
                                inline_tok = tokens[k]
                                break
                            if tokens[k].type == "paragraph_close":
                                break
                        if inline_tok:
                            text = self._collect_inline_text(inline_tok).strip()
                            if text:
                                # Берём первое предложение (до точки)
                                first_sent = text.split('.')[0].strip()
                                if first_sent and len(first_sent) > 20:
                                    annotations.append(first_sent + '.')
                        break
                    if tokens[j].type in ("heading_close", "heading_open"):
                        break
                    j += 1
            i += 1

        if not annotations:
            return

        # Заголовок "Аннотация" (H1)
        doc.add_paragraph("Аннотация", style="Heading 1")

        # Абзац аннотации
        p = doc.add_paragraph(style="Normal")
        p.paragraph_format.first_line_indent = PARAGRAPH_INDENT
        p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        full_text = " ".join(annotations)
        p.add_run(full_text)

        report.annotations = len(annotations)

        # Разрыв страницы после аннотации
        doc.add_page_break()

    # ── обход токенов ────────────────────────────────────────

    def _walk_tokens(self, doc: Document, tokens: List, report: ConversionReport,
                     quote: bool = False) -> None:
        i = 0
        n = len(tokens)
        while i < n:
            i = self._handle_token(doc, tokens, i, n, report, quote)

    def _handle_token(self, doc: Document, tokens: List, i: int, n: int,
                      report: ConversionReport, quote: bool = False) -> int:
        tok = tokens[i]
        t = tok.type

        if t == "heading_open":
            return self._render_heading(doc, tokens, i, n, report)
        if t == "paragraph_open":
            return self._render_paragraph(doc, tokens, i, n, report, quote)
        if t == "bullet_list_open":
            return self._render_list(doc, tokens, i, n, report, "ul")
        if t == "ordered_list_open":
            return self._render_list(doc, tokens, i, n, report, "ol")
        if t == "table_open":
            return self._render_table(doc, tokens, i, n, report)
        if t == "fence":
            return self._render_code_block(doc, tok, report)
        if t == "blockquote_open":
            return self._render_blockquote(doc, tokens, i, n, report)
        if t.endswith("_close") or t in ("hr", "softbreak", "hardbreak"):
            return i + 1
        return i + 1

    def _render_heading(self, doc: Document, tokens: List, i: int, n: int,
                        report: ConversionReport) -> int:
        open_tok = tokens[i]
        level = int(open_tok.tag[1]) if open_tok.tag and open_tok.tag.startswith("h") else 2
        level = min(max(level, 1), 3)

        # Следующий токен — inline с содержимым, затем heading_close
        content = ""
        j = i + 1
        while j < n:
            if tokens[j].type == "inline":
                content = self._collect_inline_text(tokens[j])
                j += 1
                break
            j += 1
        while j < n and tokens[j].type != "heading_close":
            j += 1

        p = doc.add_paragraph(content, style=f"Heading {level}")
        report.headings += 1
        return j + 1

    def _render_paragraph(self, doc: Document, tokens: List, i: int, n: int,
                          report: ConversionReport, quote: bool = False) -> int:
        style = "BlockQuote" if quote else "Normal"
        p = doc.add_paragraph(style=style)
        j = i + 1
        while j < n:
            if tokens[j].type == "inline":
                self._apply_inline(p, tokens[j])
                j += 1
                break
            if tokens[j].type == "paragraph_close":
                break
            j += 1
        while j < n and tokens[j].type != "paragraph_close":
            j += 1
        report.paragraphs += 1
        return j + 1

    def _render_list(self, doc: Document, tokens: List, i: int, n: int,
                     report: ConversionReport, kind: str) -> int:
        self._list_stack.append({"kind": kind, "counter": 0, "level": len(self._list_stack)})
        j = i + 1
        while j < n:
            tok = tokens[j]
            if tok.type == "list_item_open":
                self._list_stack[-1]["counter"] += 1
                j = self._render_list_item(doc, tokens, j, n, report)
                continue
            if tok.type in ("bullet_list_close", "ordered_list_close"):
                break
            j += 1
        self._list_stack.pop()
        report.lists += 1
        return j + 1

    def _render_list_item(self, doc: Document, tokens: List, i: int, n: int,
                          report: ConversionReport) -> int:
        state = self._list_stack[-1]
        marker = "•" if state["kind"] == "ul" else f"{state['counter']}."
        indent_level = state["level"] - 1

        p = doc.add_paragraph(style="Normal")
        p.paragraph_format.first_line_indent = Cm(0)
        p.paragraph_format.left_indent = Cm(1.5 + indent_level * 0.75)
        p.paragraph_format.space_after = Pt(3)
        p.add_run(marker + " ")

        j = i + 1
        depth = 1
        while j < n and depth > 0:
            tok = tokens[j]
            if tok.type == "list_item_close":
                depth -= 1
                j += 1
                continue
            if tok.type == "list_item_open":
                depth += 1
            if tok.type == "paragraph_open":
                j += 1
                continue
            if tok.type == "inline":
                self._apply_inline(p, tok)
            elif tok.type in ("bullet_list_open", "ordered_list_open"):
                sub_kind = "ul" if tok.type == "bullet_list_open" else "ol"
                j = self._render_list(doc, tokens, j, n, report, sub_kind)
                report.lists -= 1
                continue
            j += 1
        return j

    def _render_table(self, doc: Document, tokens: List, i: int, n: int,
                      report: ConversionReport) -> int:
        rows_data: List[List[List]] = []
        in_header = False
        in_body = False
        current_row: List[List] = []
        current_cell: List = []
        cell_is_header = False

        j = i + 1
        while j < n:
            tok = tokens[j]
            t = tok.type
            if t == "table_close":
                break
            if t == "thead_open":
                in_header = True
            elif t == "thead_close":
                in_header = False
            elif t == "tbody_open":
                in_body = True
            elif t == "tbody_close":
                in_body = False
            elif t == "tr_open":
                current_row = []
                cell_is_header = in_header
            elif t == "tr_close":
                rows_data.append((current_row, cell_is_header))
            elif t in ("th_open", "td_open"):
                current_cell = []
            elif t in ("th_close", "td_close"):
                current_row.append(current_cell)
            elif t == "inline":
                runs = self._collect_inline_runs(tok)
                current_cell.extend(runs)
            j += 1

        if not rows_data:
            return j + 1

        n_cols = max(len(r) for r, _ in rows_data)
        table = doc.add_table(rows=0, cols=n_cols)
        self._apply_table_style(table)

        for row_data, is_header in rows_data:
            row = table.add_row()
            for c in range(n_cols):
                cell = row.cells[c]
                cell.text = ""
                p = cell.paragraphs[0]
                p.paragraph_format.first_line_indent = Cm(0)
                p.paragraph_format.space_after = Pt(0)
                p.paragraph_format.space_before = Pt(0)
                if c < len(row_data):
                    for run_spec in row_data[c]:
                        r = p.add_run(run_spec["text"])
                        r.font.name = MAIN_FONT
                        r.font.size = Pt(10)
                        if run_spec.get("bold"):
                            r.font.bold = True
                        if run_spec.get("italic"):
                            r.font.italic = True
                        if run_spec.get("code"):
                            r.font.name = CODE_FONT
                if is_header:
                    self._shade_cell(cell, "D9E2F3")
                    for p2 in cell.paragraphs:
                        for r in p2.runs:
                            r.font.bold = True

        report.tables += 1
        return j + 1

    def _render_code_block(self, doc: Document, tok, report: ConversionReport) -> int:
        lines = tok.content.splitlines() or [""]
        for line in lines:
            p = doc.add_paragraph(style="CodeBlock")
            if line.strip():
                p.add_run(line)
            else:
                p.add_run(" ")
        report.code_blocks += 1
        return 1

    def _render_blockquote(self, doc: Document, tokens: List, i: int, n: int,
                           report: ConversionReport) -> int:
        j = i + 1
        depth = 1
        while j < n and depth > 0:
            tok = tokens[j]
            if tok.type == "blockquote_open":
                depth += 1
            elif tok.type == "blockquote_close":
                depth -= 1
                j += 1
                break
            elif tok.type == "paragraph_open":
                j = self._render_paragraph(doc, tokens, j, n, report, quote=True)
                continue
            j += 1
        return j

    # ── inline-разметка ──────────────────────────────────────

    @staticmethod
    def _collect_inline_text(inline_tok) -> str:
        """Извлекает плоский текст из inline-токена."""
        if not inline_tok.children:
            return inline_tok.content or ""
        parts = []
        for ch in inline_tok.children:
            if ch.type in ("text", "code_inline"):
                parts.append(ch.content)
            elif ch.type == "softbreak":
                parts.append(" ")
        return "".join(parts)

    @staticmethod
    def _collect_inline_runs(inline_tok) -> List[Dict[str, Any]]:
        """Собирает Run'ы с их начертанием для таблиц."""
        runs: List[Dict[str, Any]] = []
        if not inline_tok.children:
            if inline_tok.content:
                runs.append({"text": inline_tok.content})
            return runs

        stack: List[Dict[str, bool]] = [{}]
        for ch in inline_tok.children:
            if ch.type == "strong_open":
                stack.append({**stack[-1], "bold": True})
            elif ch.type == "strong_close":
                if len(stack) > 1:
                    stack.pop()
            elif ch.type == "em_open":
                stack.append({**stack[-1], "italic": True})
            elif ch.type == "em_close":
                if len(stack) > 1:
                    stack.pop()
            elif ch.type == "code_inline":
                runs.append({**stack[-1], "text": ch.content, "code": True})
            elif ch.type == "text":
                runs.append({**stack[-1], "text": ch.content})
            elif ch.type == "softbreak":
                runs.append({**stack[-1], "text": " "})
        return [r for r in runs if r.get("text")]

    def _apply_inline(self, p: Paragraph, inline_tok) -> None:
        """Применяет inline-разметку к параграфу."""
        runs = self._collect_inline_runs(inline_tok)
        for r in runs:
            run = p.add_run(r["text"])
            run.font.name = CODE_FONT if r.get("code") else MAIN_FONT
            run.font.size = CODE_SIZE if r.get("code") else MAIN_SIZE
            if r.get("bold"):
                run.font.bold = True
            if r.get("italic"):
                run.font.italic = True

    # ── оформление ───────────────────────────────────────────

    @staticmethod
    def _shade_cell(cell, color_hex: str) -> None:
        tc_pr = cell._tc.get_or_add_tcPr()
        shading = parse_xml(
            f'<w:shd {nsdecls("w")} w:fill="{color_hex}" w:val="clear"/>'
        )
        tc_pr.append(shading)

    @staticmethod
    def _apply_table_style(table: Table) -> None:
        """Добавляет сетку и компактные отступы."""
        tbl = table._tbl
        tbl_pr = tbl.tblPr if tbl.tblPr is not None else OxmlElement("w:tblPr")
        borders = parse_xml(
            f'<w:tblBorders {nsdecls("w")}>'
            '  <w:top w:val="single" w:sz="4" w:space="0" w:color="000000"/>'
            '  <w:left w:val="single" w:sz="4" w:space="0" w:color="000000"/>'
            '  <w:bottom w:val="single" w:sz="4" w:space="0" w:color="000000"/>'
            '  <w:right w:val="single" w:sz="4" w:space="0" w:color="000000"/>'
            '  <w:insideH w:val="single" w:sz="4" w:space="0" w:color="000000"/>'
            '  <w:insideV w:val="single" w:sz="4" w:space="0" w:color="000000"/>'
            '</w:tblBorders>'
        )
        tbl_pr.append(borders)
        width = parse_xml(f'<w:tblW {nsdecls("w")} w:w="5000" w:type="pct"/>')
        tbl_pr.append(width)

    @staticmethod
    def _enable_update_fields(doc: Document) -> None:
        """Принудительное обновление полей при открытии документа."""
        settings = doc.settings.element
        uf = OxmlElement("w:updateFields")
        uf.set(qn("w:val"), "true")
        settings.append(uf)

    # ── выделение пометок [УТОЧНИТЬ] ─────────────────────────

    def _highlight_placeholders(self, doc: Document, report: ConversionReport) -> None:
        for p in doc.paragraphs:
            self._highlight_in_paragraph(p, report)
        for table in doc.tables:
            for row in table.rows:
                for cell in row.cells:
                    for p in cell.paragraphs:
                        self._highlight_in_paragraph(p, report)

    def _highlight_in_paragraph(self, p: Paragraph, report: ConversionReport) -> None:
        """Заменяет Run, содержащие [УТОЧНИТЬ], на набор Run с выделением."""
        runs = list(p.runs)
        new_runs: List[tuple] = []
        for run in runs:
            text = run.text or ""
            if not PLACEHOLDER_RX.search(text):
                new_runs.append((text, False, run))
                continue
            parts = PLACEHOLDER_RX.split(text)
            markers = PLACEHOLDER_RX.findall(text)
            for idx, part in enumerate(parts):
                if part:
                    new_runs.append((part, False, run))
                if idx < len(markers):
                    new_runs.append((markers[idx], True, run))
                    report.placeholders += 1

        if not any(ph for _, ph, _ in new_runs):
            return

        p.clear()
        for text, is_placeholder, original in new_runs:
            r = p.add_run(text)
            r.font.name = CODE_FONT if getattr(original.font, "name", MAIN_FONT) == CODE_FONT \
                else MAIN_FONT
            r.font.size = original.font.size or MAIN_SIZE
            r.font.bold = original.font.bold
            r.font.italic = original.font.italic
            if is_placeholder:
                r.font.bold = True
                r.font.italic = True
                r.font.color.rgb = RGBColor(0xC0, 0x00, 0x00)


# ── публичная точка входа ────────────────────────────────────

def convert_md_to_docx(md_path: Path, docx_path: Path,
                       title: str = "",
                       requisites: Optional[Dict[str, str]] = None) -> ConversionReport:
    """Конвертирует Markdown в DOCX. Возвращает отчёт о результатах."""
    converter = MdToDocxConverter(title=title, requisites=requisites or {})
    return converter.convert(md_path, docx_path)
