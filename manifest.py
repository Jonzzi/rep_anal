"""
manifest.py — состояние сборки документа (этап 4 + P3).

Manifest фиксирует: какой план собирался, какие секции готовы, сколько попыток
потрачено, каков итоговый статус. Позволяет возобновлять сборку после прерывания
и отслеживать прогресс формирования документации.

P3: добавлено поле retry_stage в SectionRecord для фиксации ступени лестницы
повторов. Значения: initial, thinking_off, validation_retry, truncation_retry,
todo. Старые манифесты без этого поля читаются как initial.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional


class BuildStatus(str, Enum):
    FULL = "full"
    PARTIAL = "partial"
    EMPTY = "empty"


class RetryStage(str, Enum):
    """Ступень лестницы повторов (этап P3)."""
    INITIAL = "initial"
    THINKING_OFF = "thinking_off"
    VALIDATION_RETRY = "validation_retry"
    TRUNCATION_RETRY = "truncation_retry"
    TODO = "todo"
    DEGEN_RETRY = "degen_retry"


class SectionStatus(str, Enum):
    DONE = "done"
    TODO = "todo"
    SKIPPED = "skipped"


@dataclass
class SectionRecord:
    id: str
    title: str
    role: str
    status: SectionStatus = SectionStatus.TODO
    file: Optional[str] = None
    attempts: int = 0
    chars: int = 0
    detail: str = ""
    retry_stage: RetryStage = RetryStage.INITIAL  # P3: ступень лестницы повторов

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["status"] = self.status.value
        d["retry_stage"] = self.retry_stage.value  # P3: сериализация
        return d

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "SectionRecord":
        # P3: миграция старых манифестов без retry_stage
        stage_raw = d.get("retry_stage", "initial")
        try:
            stage = RetryStage(stage_raw)
        except ValueError:
            stage = RetryStage.INITIAL

        return cls(
            id=str(d["id"]),
            title=str(d.get("title", "")),
            role=str(d.get("role", "generic")),
            status=SectionStatus(d.get("status", "todo")),
            file=d.get("file"),
            attempts=int(d.get("attempts", 0)),
            chars=int(d.get("chars", 0)),
            detail=str(d.get("detail", "")),
            retry_stage=stage,
        )


@dataclass
class Manifest:
    product: str
    repo_path: str
    output_file: str
    plan_fingerprint: str
    status: BuildStatus = BuildStatus.EMPTY
    sections: List[SectionRecord] = field(default_factory=list)

    def record(self, section_id: str) -> Optional[SectionRecord]:
        for r in self.sections:
            if r.id == section_id:
                return r
        return None

    def todo_ids(self) -> List[str]:
        return [r.id for r in self.sections if r.status != SectionStatus.DONE]

    def stats(self) -> Dict[str, Any]:
        done = sum(1 for r in self.sections if r.status == SectionStatus.DONE)
        todo = sum(1 for r in self.sections if r.status == SectionStatus.TODO)
        skipped = sum(1 for r in self.sections if r.status == SectionStatus.SKIPPED)
        total_attempts = sum(r.attempts for r in self.sections)
        total_chars = sum(r.chars for r in self.sections)
        # P3: статистика по ступеням повторов
        stages: Dict[str, int] = {}
        for r in self.sections:
            s = r.retry_stage.value
            stages[s] = stages.get(s, 0) + 1
        return {
            "sections_total": len(self.sections),
            "done": done,
            "todo": todo,
            "skipped": skipped,
            "attempts_total": total_attempts,
            "chars_total": total_chars,
            "retry_stages": stages,
        }

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "product": self.product,
            "repo_path": self.repo_path,
            "output_file": self.output_file,
            "plan_fingerprint": self.plan_fingerprint,
            "status": self.status.value,
            "sections": [s.to_dict() for s in self.sections],
        }
        path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "Manifest":
        raw = json.loads(path.read_text(encoding="utf-8"))
        sections = [SectionRecord.from_dict(s) for s in raw.get("sections", [])]
        return cls(
            product=str(raw.get("product", "")),
            repo_path=str(raw.get("repo_path", ".")),
            output_file=str(raw.get("output_file", "")),
            plan_fingerprint=str(raw.get("plan_fingerprint", "")),
            status=BuildStatus(raw.get("status", "empty")),
            sections=sections,
        )

    @staticmethod
    def compute_fingerprint(plan_sections: List[Any]) -> str:
        """Хэш от структуры плана для детекции изменений."""
        parts = []
        for s in plan_sections:
            sid = getattr(s, "id", "") or str(s.get("id", ""))
            role = getattr(s, "role", "") or str(s.get("role", ""))
            title = getattr(s, "title", "") or str(s.get("title", ""))
            parts.append(f"{sid}|{role}|{title}")
        blob = "\n".join(parts)
        return hashlib.sha256(blob.encode()).hexdigest()[:16]
