"""
workspace.py — изоляция кэша по анализируемым репозиториям (этап 7).

Кэш каждого репозитория живёт в отдельном пространстве:
    var/<имя-каталога>-<8 символов хэша абсолютного пути>/
        workspace.json          — принадлежность пространства
        dossier_<product>.json
        plans/<product>.json
        build/<product>/        — манифест, секции, журнал сборки
        logs/                   — журналы исследования и планирования
        quarantine/             — отклонённые артефакты

Принадлежность сверяется по записанному repo_path; чужие или повреждённые
артефакты перемещаются в карантин, а не используются молча.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

DEFAULT_VAR_DIR = "var"
LEGACY_RESERVED = {"plans", "build", "logs", "quarantine"}


def _key(path: Path | str) -> str:
    """Нормализованный ключ репозитория (устойчив к регистру и разделителям)."""
    p = Path(path).resolve()
    return os.path.normcase(str(p)).replace("\\", "/").rstrip("/") or "/"


def repo_slug(repo: Path | str) -> str:
    p = Path(repo).resolve()
    digest = hashlib.sha1(_key(p).encode("utf-8")).hexdigest()[:8]
    name = re.sub(r"[^A-Za-z0-9_.-]+", "-", p.name).strip("-._") or "repo"
    return f"{name[:40]}-{digest}"


def _read_json(path: Path) -> Optional[Dict[str, Any]]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        return None


def artifact_repo_path(path: Path) -> Optional[str]:
    """Сырой repo_path из артефакта (досье, манифест, метаданные)."""
    data = _read_json(path)
    if not data:
        return None
    value = data.get("repo_path")
    return str(value) if value else None


@dataclass
class Workspace:
    repo: Path
    root: Path

    @classmethod
    def for_repo(cls, repo: Path | str, var_dir: Path | str = DEFAULT_VAR_DIR) -> "Workspace":
        r = Path(repo).resolve()
        return cls(repo=r, root=Path(var_dir) / repo_slug(r))

    # ── пути ─────────────────────────────────────────────────

    @property
    def meta_path(self) -> Path:
        return self.root / "workspace.json"

    @property
    def plans_dir(self) -> Path:
        return self.root / "plans"

    @property
    def build_root(self) -> Path:
        return self.root / "build"

    @property
    def logs_dir(self) -> Path:
        return self.root / "logs"

    @property
    def quarantine_dir(self) -> Path:
        return self.root / "quarantine"

    def dossier(self, product: str) -> Path:
        return self.root / f"dossier_{product}.json"

    def plan(self, product: str) -> Path:
        return self.plans_dir / f"{product}.json"

    def build_dir(self, product: str) -> Path:
        return self.build_root / product

    def manifest(self, product: str) -> Path:
        return self.build_dir(product) / "manifest.json"

    def log(self, kind: str, product: str) -> Path:
        return self.logs_dir / f"{kind}_{product}.log"

    # ── обслуживание ─────────────────────────────────────────

    def ensure(self) -> None:
        for d in (self.root, self.plans_dir, self.build_root,
                  self.logs_dir, self.quarantine_dir):
            d.mkdir(parents=True, exist_ok=True)
        if not self.meta_path.is_file():
            self._write_meta()

    def _write_meta(self) -> None:
        self.meta_path.write_text(json.dumps({
            "repo_path": str(self.repo),
            "repo_key": _key(self.repo),
            "slug": self.root.name,
            "created_at": datetime.now().isoformat(timespec="seconds"),
        }, ensure_ascii=False, indent=2), encoding="utf-8")

    def quarantine(self, path: Path) -> Path:
        self.quarantine_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        target = self.quarantine_dir / f"{path.name}.{stamp}"
        n = 1
        while target.exists():
            target = self.quarantine_dir / f"{path.name}.{stamp}-{n}"
            n += 1
        shutil.move(str(path), str(target))
        return target

    def prepare_product(self, product: str) -> List[str]:
        """
        Готовит пространство продукта к работе.
        Возвращает список сообщений о выполненных действиях (пустой — всё чисто).
        """
        self.ensure()
        report: List[str] = []
        mine = _key(self.repo)

        # Принадлежность самого пространства
        recorded = artifact_repo_path(self.meta_path)
        if recorded and _key(recorded) != mine:
            q = self.quarantine(self.meta_path)
            self._write_meta()
            report.append(f"метаданные пространства относились к {recorded} → {q.name}")

        # Досье
        dossier = self.dossier(product)
        dossier_rejected = False
        if dossier.is_file():
            if _read_json(dossier) is None:
                q = self.quarantine(dossier)
                dossier_rejected = True
                report.append(f"досье повреждено → карантин {q.name}")
            else:
                owner = artifact_repo_path(dossier)
                if owner and _key(owner) != mine:
                    q = self.quarantine(dossier)
                    dossier_rejected = True
                    report.append(f"досье относилось к {owner} → карантин {q.name}")

        # План неразрывно связан с досье
        plan = self.plan(product)
        if dossier_rejected and plan.is_file():
            q = self.quarantine(plan)
            report.append(f"план отклонён вместе с досье → карантин {q.name}")

        # Сборка (манифест + секции)
        bdir = self.build_dir(product)
        manifest = self.manifest(product)
        if manifest.is_file():
            data = _read_json(manifest)
            owner = artifact_repo_path(manifest)
            if data is None:
                q = self.quarantine(bdir)
                report.append(f"манифест повреждён → сборка в карантин {q.name}")
            elif owner and _key(owner) != mine:
                q = self.quarantine(bdir)
                report.append(f"сборка относилась к {owner} → карантин {q.name}")

        return report


# ── перенос прежнего (глобального) кэша ──────────────────────

def migrate_legacy(var_dir: Path | str, current_repo: Path | str) -> List[str]:
    """
    Переносит артефакты старой глобальной раскладки в пространства их владельцев.
    Владелец определяется по repo_path в досье, затем в манифесте; если сведений
    нет — артефакты относятся к текущему репозиторию. Идемпотентно.
    """
    var = Path(var_dir)
    if not var.is_dir():
        return []

    cur = Path(current_repo).resolve()
    legacy_plans = var / "plans"
    legacy_build = var / "build"

    products = set()
    for p in var.glob("dossier_*.json"):
        products.add(p.stem[len("dossier_"):])
    if legacy_plans.is_dir():
        for p in legacy_plans.glob("*.json"):
            products.add(p.stem)
    if legacy_build.is_dir():
        for p in legacy_build.iterdir():
            if p.is_dir():
                products.add(p.name)

    report: List[str] = []
    for product in sorted(products):
        dossier = var / f"dossier_{product}.json"
        plan = legacy_plans / f"{product}.json"
        bdir = legacy_build / product

        owner_raw = artifact_repo_path(dossier) or artifact_repo_path(bdir / "manifest.json")
        owner_repo = Path(owner_raw).resolve() if owner_raw else cur

        ws = Workspace.for_repo(owner_repo, var)
        ws.ensure()

        moved = False
        for src, dst in ((dossier, ws.dossier(product)),
                         (plan, ws.plan(product)),
                         (bdir, ws.build_dir(product))):
            if not src.exists():
                continue
            if dst.exists():
                q = ws.quarantine(src)
                report.append(f"{product}: {src.name} → карантин {q.name} "
                              f"(в пространстве {ws.root.name} уже есть)")
            else:
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(src), str(dst))
                report.append(f"{product}: {src.name} → {ws.root.name}/")
            moved = True
        if moved and owner_raw and _key(owner_repo) != _key(cur):
            report.append(f"{product}: владелец — {owner_repo}")

    # Уборка опустевших каталогов старой раскладки
    for d in (legacy_plans, legacy_build):
        if d.is_dir() and not any(d.iterdir()):
            try:
                d.rmdir()
            except OSError:
                pass

    return report

