# -*- coding: utf-8 -*-
"""本地会话记录：每次“新建对话”对应一份 JSON 快照。

Chainlit 未启用数据层时，新建对话会清空当前页面；这里把会话关键事件、
上传图像和关联 case 保存到 ``frontend_runtime/sessions``，供首页历史列表
只读打开。只记录前端展示所需的最小信息，不复制 case 内的推理产物。
"""
from __future__ import annotations

import hashlib
import json
import logging
import re
import threading
import time
import uuid
from datetime import datetime
from pathlib import Path

SESSION_SCHEMA = "tcm-frontend-session/v1"
SESSION_ROOT = Path(__file__).resolve().parents[1] / "frontend_runtime" / "sessions"
# 左侧栏读取的会话清单；由会话写入时同步更新。
MANIFEST_PATH = Path(__file__).resolve().parents[1] / "public" / "sessions.json"
# 已删除会话的墓碑：阻止后台看护把文件写回，也阻止旧 case 再次导入。
DELETED_PATH = SESSION_ROOT / "_deleted.json"
_SESSION_ID = re.compile(r"[A-Za-z0-9_-]{1,80}")
_MAX_EVENTS = 300
_MAX_TITLE = 40
_DELETED = set()
_DELETED_LOCK = threading.Lock()

STATUS_LABELS = {
    "new": "新建",
    "waiting_upload": "等待上传",
    "waiting_tag": "等待样品代号",
    "running": "运行中",
    "completed": "已完成",
    "failed": "失败",
    "cancelled": "已取消",
    "interrupted": "已中断",
}


def status_label(value):
    return STATUS_LABELS.get(str(value or ""), str(value or "未知"))


def valid_id(value):
    return bool(_SESSION_ID.fullmatch(str(value or "").strip()))


def _read_json(path):
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        return {}
    return data if isinstance(data, dict) else {}


def _write_json(path, data):
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(target)

logger = logging.getLogger(__name__)


def _now():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def format_time(value):
    """把 ISO 时间显示成 ``MM-DD HH:MM``；非法值原样返回。"""
    try:
        return datetime.fromisoformat(str(value)).strftime("%m-%d %H:%M")
    except (TypeError, ValueError):
        return str(value or "")


def to_timestamp(value):
    """把 ISO 时间转成排序用时间戳；非法值返回 0。"""
    try:
        return datetime.fromisoformat(str(value)).timestamp()
    except (TypeError, ValueError):
        return 0.0


def _defaults(data, session_id):
    data.setdefault("schema", SESSION_SCHEMA)
    data.setdefault("id", session_id)
    data.setdefault("created_at", _now())
    data.setdefault("updated_at", data["created_at"])
    data.setdefault("title", "新会话")
    data.setdefault("title_locked", False)
    data.setdefault("subject", None)
    data.setdefault("status", "new")
    data.setdefault("views", [])
    data.setdefault("upload_count", 0)
    data.setdefault("runs", [])
    data.setdefault("events", [])
    return data


def _read(path):
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        return None
    if not isinstance(data, dict) or data.get("schema") != SESSION_SCHEMA:
        return None
    return _defaults(data, Path(path).stem)


def _has_content(data):
    return bool(data.get("events") or data.get("runs") or data.get("views"))


def _display_title(data):
    title = str(data.get("title") or "").strip()
    if title and title != "新会话":
        return title
    for event in data.get("events") or []:
        if isinstance(event, dict) and event.get("kind") == "user":
            text = str(event.get("text") or "").strip().replace("\n", " ")
            if text:
                return text[:24] + ("…" if len(text) > 24 else "")
    if data.get("status") == "cancelled":
        return "已取消会话"
    return "未命名会话"


def _deleted_state():
    data = _read_json(DELETED_PATH) if DELETED_PATH.is_file() else {}
    ids = {str(item) for item in data.get("session_ids") or []}
    roots = {str(item) for item in data.get("case_roots") or []}
    return ids, roots


def mark_deleted(session_id, case_roots=()):
    """记录已删除会话；阻止后台看护写回，并阻止旧 case 再次导入。"""
    with _DELETED_LOCK:
        _DELETED.add(str(session_id))
        ids, roots = _deleted_state()
        ids.add(str(session_id))
        for root in case_roots or ():
            try:
                roots.add(str(Path(root).resolve()))
            except OSError:
                roots.add(str(root))
        _write_json(DELETED_PATH, {
            "session_ids": sorted(ids),
            "case_roots": sorted(roots),
        })


def deleted_case(case_root):
    """case 是否属于已删除会话，避免 ensure_legacy 重新导入。"""
    try:
        resolved = str(Path(case_root).resolve())
    except OSError:
        resolved = str(case_root)
    return resolved in _deleted_state()[1]


class SessionStore:
    """一个对话会话的 JSON 存储；写入失败只记日志，不阻断聊天。"""

    def __init__(self, session_id=None, root=None):
        raw = str(session_id or "").strip()
        if not _SESSION_ID.fullmatch(raw):
            stamp = time.strftime("%Y%m%d-%H%M%S")
            raw = f"{stamp}-{uuid.uuid4().hex[:6]}"
        self.id = raw
        self.root = Path(root) if root else SESSION_ROOT
        self.path = self.root / f"{self.id}.json"
        self._lock = threading.Lock()
        loaded = _read(self.path)
        self.data = loaded if loaded else _defaults({
            "schema": SESSION_SCHEMA,
            "id": self.id,
            "created_at": _now(),
            "updated_at": _now(),
            "title": "新会话",
            "status": "new",
        }, self.id)

    @classmethod
    def create(cls, root=None):
        stamp = time.strftime("%Y%m%d-%H%M%S")
        return cls(f"{stamp}-{uuid.uuid4().hex[:6]}", root=root)

    def _write(self):
        if self.id in _DELETED:
            return
        self.data["updated_at"] = _now()
        try:
            self.root.mkdir(parents=True, exist_ok=True)
            temporary = self.path.with_suffix(".tmp")
            temporary.write_text(
                json.dumps(self.data, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            temporary.replace(self.path)
            if self.root.resolve() == SESSION_ROOT.resolve():
                export_manifest(self.root)
        except OSError as exc:
            logger.warning("会话记录写入失败：%s", exc)

    def update(self, **fields):
        with self._lock:
            for key, value in fields.items():
                if value is not None:
                    self.data[key] = value
            self._write()

    def rename(self, title):
        """用户手动重命名；后续上传/代号不再覆盖名称。"""
        title = str(title or "").strip()
        if not title or len(title) > _MAX_TITLE:
            raise ValueError(f"会话名称需为 1-{_MAX_TITLE} 个字符")
        self.update(title=title, title_locked=True)
        return title

    def event(self, kind, text, **extra):
        text = str(text or "").strip()
        if not text:
            return
        with self._lock:
            events = self.data.setdefault("events", [])
            events.append({"kind": kind, "text": text, "at": _now(), **extra})
            del events[:-_MAX_EVENTS]
            self._write()

    def set_upload_count(self, count):
        try:
            count = int(count or 0)
        except (TypeError, ValueError):
            return
        if count <= 0:
            return
        title = str(self.data.get("title") or "")
        fields = {"upload_count": count}
        if (not self.data.get("title_locked")
                and (not title or title == "新会话" or re.fullmatch(r"\d+ 张图像", title))):
            fields["title"] = f"{count} 张图像"
        self.update(**fields)

    def set_views(self, rows, upload_dir=None):
        views = [{
            "index": row.get("index"),
            "view": row.get("view"),
            "name": row.get("name"),
            "sha256": row.get("sha256"),
            "preview": row.get("preview"),
            "path": (str(Path(upload_dir) / row["view"])
                     if upload_dir and row.get("view") else None),
        } for row in rows or []]
        fields = {"views": views, "upload_count": len(views)}
        subject = str(self.data.get("subject") or "").strip()
        title = str(self.data.get("title") or "")
        if not self.data.get("title_locked"):
            if subject:
                fields["title"] = f"{subject} · {len(views)} 张" if views else subject
            elif not title or title == "新会话" or re.fullmatch(r"\d+ 张图像", title):
                fields["title"] = f"{len(views)} 张图像" if views else title
        self.update(**fields)

    def set_subject(self, subject):
        subject = str(subject or "").strip()
        if not subject:
            return
        count = len(self.data.get("views") or []) or int(self.data.get("upload_count") or 0)
        fields = {"subject": subject}
        if not self.data.get("title_locked"):
            fields["title"] = f"{subject} · {count} 张" if count else subject
        self.update(**fields)

    def add_run(self, case_root, subject=None):
        path = str(Path(case_root))
        with self._lock:
            runs = self.data.setdefault("runs", [])
            if any(row.get("case_root") == path for row in runs if isinstance(row, dict)):
                return
            runs.append({
                "case_root": path,
                "subject": subject or self.data.get("subject"),
                "started_at": _now(),
                "status": "running",
            })
            self._write()

    def finish_run(self, case_root, status):
        path = str(Path(case_root)) if case_root else ""
        with self._lock:
            changed = False
            for row in self.data.get("runs") or []:
                if isinstance(row, dict) and row.get("case_root") == path:
                    row["status"] = status
                    row["ended_at"] = _now()
                    changed = True
            if changed:
                self._write()

    @property
    def has_content(self):
        return _has_content(self.data)

    @property
    def title(self):
        return _display_title(self.data)

    @classmethod
    def load(cls, path, root=None):
        """读取历史会话；路径必须位于会话目录内。"""
        base = (Path(root) if root else SESSION_ROOT).resolve()
        target = Path(str(path))
        try:
            resolved = target.resolve()
            resolved.relative_to(base)
        except (OSError, ValueError) as exc:
            raise ValueError("会话路径不在记录目录内") from exc
        data = _read(resolved)
        if data is None:
            raise FileNotFoundError("会话记录不存在或格式不合法")
        data["path"] = str(resolved)
        data["title"] = _display_title(data)
        return data

    @classmethod
    def list_recent(cls, limit=8, exclude=(), root=None):
        """按更新时间倒序列出有内容的会话。"""
        base = Path(root) if root else SESSION_ROOT
        if not base.is_dir():
            return []
        excluded = {str(Path(item).resolve()) for item in exclude if item}
        rows = []
        for path in base.glob("*.json"):
            try:
                resolved = str(path.resolve())
            except OSError:
                continue
            if resolved in excluded:
                continue
            data = _read(path)
            if not data or not _has_content(data):
                continue
            rows.append({
                "path": resolved,
                "id": data.get("id") or path.stem,
                "title": _display_title(data),
                "subject": data.get("subject"),
                "status": data.get("status"),
                "updated_at": data.get("updated_at"),
                "created_at": data.get("created_at"),
                "views": data.get("views") or [],
                "upload_count": data.get("upload_count") or 0,
                "runs": data.get("runs") or [],
                "events": data.get("events") or [],
            })
        rows.sort(key=lambda row: to_timestamp(row.get("updated_at")), reverse=True)
        return rows[:limit]


def export_manifest(root=None, path=None, limit=100):
    """写左侧栏使用的会话清单；仅包含有内容的会话。"""
    base = Path(root) if root else SESSION_ROOT
    target = Path(path) if path else (
        MANIFEST_PATH if base.resolve() == SESSION_ROOT.resolve() else base / "sessions.json"
    )
    rows = SessionStore.list_recent(limit=limit, root=base)
    payload = {
        "schema": "tcm-frontend-sessions/v1",
        "updated_at": _now(),
        "sessions": [{
            "id": row["id"],
            "title": row["title"],
            "status": row.get("status"),
            "status_label": status_label(row.get("status")),
            "updated_at": row.get("updated_at"),
            "display_time": format_time(row.get("updated_at")),
            "upload_count": row.get("upload_count") or 0,
            "running": row.get("status") == "running",
        } for row in rows],
    }
    try:
        _write_json(target, payload)
    except OSError as exc:
        logger.warning("会话清单写入失败：%s", exc)


def ensure_legacy(output_root, root=None, limit=50):
    """把还没有会话记录的已完成 case 导入为历史会话。"""
    base = Path(root) if root else SESSION_ROOT
    output_root = Path(output_root)
    if not output_root.is_dir():
        return 0

    referenced = set()
    if base.is_dir():
        for path in base.glob("*.json"):
            data = _read(path)
            for run in (data or {}).get("runs") or []:
                case_root = run.get("case_root") if isinstance(run, dict) else None
                if case_root:
                    try:
                        referenced.add(str(Path(case_root).resolve()))
                    except OSError:
                        referenced.add(str(case_root))

    cases = []
    for item in output_root.iterdir():
        if not item.is_dir() or item.name.startswith(("_", ".")):
            continue
        try:
            has_report = any(item.glob("runs/*/report.md"))
            mtime = item.stat().st_mtime
        except OSError:
            continue
        if has_report:
            cases.append((mtime, item))
    cases.sort(key=lambda row: row[0], reverse=True)

    imported = 0
    for mtime, case in cases:
        if imported >= limit:
            break
        try:
            resolved = str(case.resolve())
        except OSError:
            resolved = str(case)
        if resolved in referenced or deleted_case(case):
            continue
        session_id = "legacy-" + hashlib.sha1(resolved.encode("utf-8")).hexdigest()[:12]
        target = base / f"{session_id}.json"
        if target.exists():
            continue

        status = _read_json(case / "interface_status.json")
        proof = _read_json(case / "input_proof.json")
        subject = str(status.get("subject") or case.name)
        started = status.get("started_at") or datetime.fromtimestamp(mtime).astimezone().isoformat(timespec="seconds")
        updated = datetime.fromtimestamp(mtime).astimezone().isoformat(timespec="seconds")
        views = []
        for index, view in enumerate(proof.get("views") or [], 1):
            if not isinstance(view, dict) or not view.get("view"):
                continue
            name = str(view["view"])
            views.append({
                "index": index,
                "view": name,
                "name": name,
                "sha256": view.get("sha256"),
                "preview": None,
                "path": str(case / name),
            })
        data = {
            "schema": SESSION_SCHEMA,
            "id": session_id,
            "created_at": started,
            "updated_at": updated,
            "title": f"{subject} · {format_time(started)}",
            "subject": subject,
            "status": "completed",
            "upload_count": len(views),
            "views": views,
            "runs": [{
                "case_root": resolved,
                "subject": subject,
                "started_at": started,
                "ended_at": updated,
                "status": "completed",
            }],
            "events": [{
                "kind": "assistant",
                "text": "该会话由历史运行导入。",
                "at": updated,
            }],
        }
        try:
            _write_json(target, data)
        except OSError as exc:
            logger.warning("导入历史会话失败：%s", exc)
            continue
        referenced.add(resolved)
        imported += 1

    if imported:
        export_manifest(base)
    return imported
