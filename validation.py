"""
validation.py — детерминированные ворота секции (этап 4.4).

- Ссылки распознаются во всех естественных markdown-формах, включая inline-code.
- JSON-эвристики ловят протечку данных, а не упоминание синтаксиса в тексте.
- Категоричное утверждение об отсутствии, противоречащее инвентарю, — ошибка;
  без опоры на инвентарь — предупреждение.
- extract_problems / problems_digest: детерминированный перечень проблем
  из тела секции для передачи в контекст зависимых секций (summary, recs).
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from fnmatch import fnmatch
from typing import List, Optional, Set

from dossier import Dossier
from profiles import SectionSpec

# ── ссылки на код ────────────────────────────────────────────

CITATION_RX = re.compile(
    r"[`\"']?(?P<path>[\w./\\-]+\.[A-Za-z0-9]{1,6})[`\"']?"
    r"\s*(?::\s*(?P<line_colon>\d+)"
    r"|[,(]?\s*(?:строк[аиые]?|стр\.?|lines?)\s*\.?\s*(?P<line_word>\d+))",
    re.IGNORECASE,
)
CITATION_HINT = ("нет ссылок на код; используй формат `file.py:120` "
                 "или `file.py`, строки 120–140")

# ── маркеры и структуры текста ───────────────────────────────

LEAKED_TAIL_RX = re.compile(r"(?:^|\n)@@JSON@@\s*\{[^\n]*\}\s*$")
HEADING_RX = re.compile(r"^(#{1,6})\s+(.*)$")
FENCE_RX = re.compile(r"^\s*```")
PARAGRAPH_END_RX = re.compile(r"\n\s*\n")
SENTENCE_END_RX = re.compile(r"[.!?…](?:[\"'`)\]]*)\s")

# ── дисциплина отсутствия ────────────────────────────────────

ABSENCE_RX = re.compile(
    r"(?:отсутству\w*|нет|не\s+существу\w*|не\s+обнаружен\w*)\s+"
    r"(?:файл\w*|каталог\w*|директори\w*|тест\w*|модул\w*|конфигураци\w*|скрипт\w*)",
    re.IGNORECASE)
TOKEN_RX = re.compile(r"[\w*./\\-]+\.[A-Za-z0-9]{1,6}|[\w-]+/")

# ── извлечение проблем (для context digest) ──────────────────

PROBLEM_TITLE_RX = re.compile(r"^\s*\*\*(?P<title>[^*]{4,160})\*\*\s*$", re.MULTILINE)
PROBLEM_FILE_RX = re.compile(
    r"^\s*[-*]?\s*\*{0,2}Файл\*{0,2}\s*:?\s*(?P<loc>.+)$", re.MULTILINE)


@dataclass
class ValidationResult:
    errors: List[str]
    warnings: List[str]

    @property
    def ok(self) -> bool:
        return not self.errors


# ── нормализация ─────────────────────────────────────────────

def normalize_body(text: str, section_title: str,
                   heading_base_level: int = 3) -> str:
    """
    Канонизация тела секции:
      - снимает обрамляющий fence всего ответа;
      - удаляет протёкший машинный хвост @@JSON@@{...};
      - убирает собственный заголовок секции;
      - приводит уровни заголовков к heading_base_level как минимуму.
    """
    t = text.strip()

    m = re.match(r"^```(?:markdown|md)?\s*\n(.*?)\n```$", t, re.DOTALL)
    if m:
        t = m.group(1).strip()

    t = LEAKED_TAIL_RX.sub("", t).strip()

    lines = t.splitlines()
    while lines and not lines[0].strip():
        lines.pop(0)
    if lines:
        hm = HEADING_RX.match(lines[0].strip())
        if hm:
            tn = re.sub(r"[^\w\s]", "", hm.group(2)).strip().lower()
            sn = re.sub(r"[^\w\s]", "", section_title).strip().lower()
            if tn == sn or tn.startswith(sn[:25]):
                lines.pop(0)
                while lines and not lines[0].strip():
                    lines.pop(0)

    levels, in_fence = [], False
    for ln in lines:
        if FENCE_RX.match(ln):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        hm = HEADING_RX.match(ln.strip())
        if hm:
            levels.append(len(hm.group(1)))
    shift = (heading_base_level - min(levels)) if levels else 0
    if shift:
        out, in_fence = [], False
        for ln in lines:
            if FENCE_RX.match(ln):
                in_fence = not in_fence
                out.append(ln)
                continue
            hm = HEADING_RX.match(ln.strip())
            if hm and not in_fence:
                new_level = max(1, min(6, len(hm.group(1)) + shift))
                out.append("#" * new_level + " " + hm.group(2))
            else:
                out.append(ln)
        lines = out

    return "\n".join(lines).strip()

def trim_to_complete(body: str) -> str:
    """
    Детерминированно обрезает текст до последней завершённой границы.
    Приоритет: абзац → предложение → строка. Незакрытый code-fence отбрасывается целиком.
    """
    t = body.rstrip()
    if not t:
        return ""

    lines = t.splitlines()
    fence_idx = [i for i, ln in enumerate(lines) if FENCE_RX.match(ln)]
    if len(fence_idx) % 2:
        t = "\n".join(lines[:fence_idx[-1]]).rstrip()
        if not t:
            return ""

    paras = list(PARAGRAPH_END_RX.finditer(t))
    if paras:
        cand = t[:paras[-1].start()].rstrip()
        if len(cand) >= max(200, int(len(t) * 0.5)):
            return cand

    sents = list(SENTENCE_END_RX.finditer(t))
    if sents:
        cand = t[:sents[-1].end()].rstrip()
        if len(cand) >= max(200, int(len(t) * 0.5)):
            return cand

    lines = t.splitlines()
    if len(lines) > 1:
        return "\n".join(lines[:-1]).rstrip()
    return t


# ── валидация ────────────────────────────────────────────────

def validate_section(body: str, spec: SectionSpec, dossier: Dossier,
                     stop_reason: str, known_files: Optional[Set[str]] = None
                     ) -> ValidationResult:
    errors: List[str] = []
    warnings: List[str] = []

    if stop_reason not in ("done", "truncated_trimmed"):
        errors.append(f"генерация не завершена нормально: {stop_reason}")
    if not body.strip():
        errors.append("пустое тело секции")
        return ValidationResult(errors, warnings)

    if len(body) < spec.min_chars:
        errors.append(f"объём {len(body)} < минимума {spec.min_chars}")

    files = known_files if known_files is not None else dossier.known_files()

    # Цитаты
    if spec.citations:
        matches = list(CITATION_RX.finditer(body))
        if not matches:
            errors.append(CITATION_HINT)
        else:
            unknown, implausible = [], []
            for m in matches:
                path = m.group("path").replace("\\", "/")
                line = int(m.group("line_colon") or m.group("line_word"))
                matched = _match_file(path, files)
                if matched is None:
                    unknown.append(path)
                    continue
                loc = _known_loc(dossier, matched)
                if loc and line > loc:
                    implausible.append(f"{path}:{line} (в файле {loc} строк)")
            if unknown:
                warnings.append("ссылки на неизвестные файлы: "
                                + ", ".join(sorted(set(unknown))[:5]))
            if implausible:
                warnings.append("номера строк вне диапазона: "
                                + ", ".join(implausible[:5]))

    # Дисциплина отсутствия
    inv_errors, inv_warnings = _check_absence(body, dossier, files)
    errors += inv_errors
    warnings += inv_warnings

    # Повторы
    tail = body[-120:]
    if len(body) > 1200 and body.count(tail) >= 3:
        errors.append("дословные повторы в теле секции")

    # JSON-протечка
    stripped = body.lstrip()
    if stripped.startswith("{"):
        try:
            if isinstance(json.loads(stripped), dict):
                errors.append("тело секции является JSON-объектом вместо текста")
        except json.JSONDecodeError:
            pass
    if LEAKED_TAIL_RX.search(body):
        errors.append("протёк машинный хвост наблюдения @@JSON@@")

    # Незакрытый fence
    if sum(1 for ln in body.splitlines() if FENCE_RX.match(ln)) % 2:
        warnings.append("незакрытый code-fence (возможная truncation)")

    return ValidationResult(errors, warnings)


def _check_absence(body: str, dossier: Dossier, files: Set[str]):
    errors: List[str] = []
    warnings: List[str] = []
    dirs = {d.rstrip("/").rsplit("/", 1)[-1] for d in dossier.listed_dirs()}
    bases = {f.rsplit("/", 1)[-1] for f in files}

    for m in ABSENCE_RX.finditer(body):
        window = body[max(0, m.start() - 60): m.end() + 180]
        tokens = [t for t in TOKEN_RX.findall(window) if not t.startswith("@@")]
        if not tokens:
            continue
        contradicted = []
        for t in tokens:
            name = t.replace("\\", "/").rstrip("/")
            base = name.rsplit("/", 1)[-1]
            if "*" in base:
                hits = sorted(b for b in bases if fnmatch(b, base))
                if hits:
                    contradicted.append(f"{t} → есть {', '.join(hits[:3])}")
            elif t.endswith("/"):
                if base in dirs or base in bases:
                    contradicted.append(f"{t} → каталог/файл присутствует")
            elif base in bases:
                contradicted.append(f"{t} → файл присутствует")
        if contradicted:
            errors.append("утверждение об отсутствии противоречит инвентарю: "
                          + "; ".join(contradicted[:3]))
        else:
            warnings.append("утверждение об отсутствии не подтверждено инвентарём — "
                            "сформулируй как «данных недостаточно»")
    return errors, warnings


# ── извлечение проблем для context digest ────────────────────

def extract_problems(body: str) -> List[dict]:
    """
    Детерминированно извлекает перечень проблем из тела секции.
    Формат блока задан промптом: заголовок **Категория | Название**, затем строка Файл:.
    Возвращает [{"title": ..., "loc": ...}] в порядке следования.
    """
    titles = list(PROBLEM_TITLE_RX.finditer(body))
    if not titles:
        return []
    files = list(PROBLEM_FILE_RX.finditer(body))
    out: List[dict] = []
    for i, m in enumerate(titles):
        start = m.end()
        end = titles[i + 1].start() if i + 1 < len(titles) else len(body)
        loc = ""
        for f in files:
            if start <= f.start() < end:
                loc = f.group("loc").strip().strip("`")
                break
        title = m.group("title").strip()
        if len(title) < 8:
            continue
        out.append({"title": title, "loc": loc})
    return out


def problems_digest(body: str, limit: int = 12) -> str:
    """Перечень проблем с локациями для контекста зависимых секций."""
    items = extract_problems(body)
    if not items:
        return ""
    lines = [f"проблем найдено: {len(items)}"]
    for p in items[:limit]:
        loc = f" [{p['loc']}]" if p["loc"] else ""
        lines.append(f"  • {p['title']}{loc}")
    if len(items) > limit:
        lines.append(f"  … и ещё {len(items) - limit}")
    return "\n".join(lines)


# ── вспомогательное ──────────────────────────────────────────

def dossier_files(dossier: Dossier) -> Set[str]:
    return dossier.known_files()


def _match_file(path: str, files: Set[str]) -> Optional[str]:
    base = path.rsplit("/", 1)[-1]
    for f in files:
        if f == path or f.endswith("/" + path) or f.rsplit("/", 1)[-1] == base:
            return f
    return None


def _known_loc(dossier: Dossier, path: str) -> int:
    mod = dossier.modules.get(path)
    if mod:
        return mod.loc
    for e in dossier.excerpts:
        if e.path == path and e.end:
            return max(e.end, 0)
    return 0


def digest(body: str, limit: int = 220) -> str:
    flat = re.sub(r"\s+", " ", body).strip()
    return flat[:limit] + ("…" if len(flat) > limit else "")
