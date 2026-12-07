"""Chainlit 入口：上传显微图 → 实跑（含环境检查）→ 轮询渲染 → 判别报告。

用法（在项目根执行）::

    chainlit run frontend/app.py -w

前端只读后端产物并调用 ``multi-view`` 命令行，不修改推理、计分与证据机制。
运行中的取消只终止前端持有的子进程进程树；case 终态由后端自行记录。
"""
from __future__ import annotations

import asyncio
import hashlib
import logging
import os
import sys
import time
import uuid
from http.cookies import SimpleCookie
from pathlib import Path
from urllib.parse import quote

from fastapi import Body, HTTPException
from fastapi.responses import FileResponse

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import chainlit as cl

from frontend import artifacts, inputs, presentation, sessions
from frontend.runner import BackendRunner

try:  # 项目根即 paths 模块所在目录；导入失败也不影响只读会话查看。
    import paths
except Exception:  # noqa: BLE001 - 前端不依赖后端可导入性
    paths = None

PROJECT_ROOT = Path(getattr(paths, "PROJECT_ROOT", str(ROOT))).resolve()
DEFAULT_OUTPUT_ROOT = Path(getattr(paths, "RUN_RESULTS", str(PROJECT_ROOT / "运行结果"))).resolve()
# Chainlit 上传文件写入 <APP_ROOT>/.files/<session>，且只做单层 mkdir；
# 该目录被清理或首次运行时，父目录不存在会让上传接口直接报 FileNotFoundError。
APP_ROOT = Path(os.environ.get("CHAINLIT_APP_ROOT") or os.getcwd()).resolve()


def _ensure_upload_dir():
    """Chainlit 上传只做单层 mkdir；目录被清理后需在下次上传前重建父目录。"""
    (APP_ROOT / ".files").mkdir(parents=True, exist_ok=True)


_ensure_upload_dir()
UPLOAD_ROOT = PROJECT_ROOT / "frontend_runtime" / "uploads"
POLL_SECONDS = 1.0
STATUS_UPDATE_SECONDS = 4.0
# 会话页判断“运行已停止”的无活动阈值；活跃运行会持续更新 case 文件，不会误收尾。
IDLE_RECONCILE_SECONDS = 120
MAX_FILES = 10
MAX_SIZE_MB = 25
ORPHAN_GRACE_SECONDS = 8.0
DEFAULT_RUN_TIMEOUT = 3600.0
logger = logging.getLogger(__name__)
# 会话 id → 后端进程；页面切换后进程仍由后台看护任务接着运行。
ACTIVE_RUNS = {}
BACKGROUND_TASKS = set()
_LEGACY_SCANNED = set()
_IMAGE_MIME = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".bmp": "image/bmp",
    ".tif": "image/tiff",
    ".tiff": "image/tiff",
}
THUMB_ROOT = PROJECT_ROOT / "frontend_runtime" / "thumbs"
THUMB_WIDTH = 960
# 只有本进程生成过 URL 的图片才能通过 /thumb 读取，避免暴露任意本地文件。
_THUMB_ALLOWED = set()


def _thumb_url(path, width=THUMB_WIDTH):
    """把本地图片转成受控的缩略图 URL；不支持的类型返回空串。"""
    try:
        target = Path(str(path)).expanduser().resolve()
    except (OSError, ValueError):
        return ""
    if not target.is_file() or target.suffix.lower() not in _IMAGE_MIME:
        return ""
    _THUMB_ALLOWED.add(str(target))
    return f"/thumb?path={quote(str(target), safe='')}&w={width}"


def _thumb_cache_path(target, width):
    stat = target.stat()
    digest = hashlib.sha256(
        f"{target}|{stat.st_mtime_ns}|{stat.st_size}|{width}".encode("utf-8")
    ).hexdigest()
    return THUMB_ROOT / f"{digest}.jpg"


def _make_thumb(source, target, width):
    """生成不宽于 ``width`` 的 JPEG 缩略图；原图已足够小则返回 False。"""
    from PIL import Image, ImageOps

    with Image.open(source) as image:
        image = ImageOps.exif_transpose(image)
        if image.width <= width and source.stat().st_size <= 400 * 1024:
            return False
        if image.width > width:
            image.thumbnail((width, width * 4), Image.LANCZOS)
        if image.mode in ("RGBA", "LA", "P"):
            rgba = image.convert("RGBA")
            background = Image.new("RGB", rgba.size, (255, 255, 255))
            background.paste(rgba, mask=rgba.split()[-1])
            image = background
        else:
            image = image.convert("RGB")
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_name(f"{target.stem}.{uuid.uuid4().hex}.tmp.jpg")
        image.save(temporary, "JPEG", quality=82, optimize=True)
        temporary.replace(target)
    return True


async def _serve_thumb(path: str = "", w: int = THUMB_WIDTH):
    """提供展示用缩略图，并允许浏览器跨页面刷新缓存。"""
    try:
        target = Path(path).expanduser().resolve()
        width = min(max(int(w or THUMB_WIDTH), 64), 1600)
    except (OSError, TypeError, ValueError):
        raise HTTPException(status_code=404)
    mime = _IMAGE_MIME.get(target.suffix.lower())
    if not mime or not target.is_file() or str(target) not in _THUMB_ALLOWED:
        raise HTTPException(status_code=404)
    cached = _thumb_cache_path(target, width)
    try:
        if not cached.is_file() or cached.stat().st_mtime_ns < target.stat().st_mtime_ns:
            created = await asyncio.to_thread(_make_thumb, target, cached, width)
            if not created:
                return FileResponse(target, media_type=mime,
                                    headers={"Cache-Control": "public, max-age=86400"})
    except Exception:  # noqa: BLE001 - 缺少 Pillow 或图片损坏时回退原图
        logger.warning("缩略图生成失败：%s", target, exc_info=True)
        return FileResponse(target, media_type=mime)
    return FileResponse(cached, media_type="image/jpeg",
                        headers={"Cache-Control": "public, max-age=86400"})


def _image_element(path, name):
    """内嵌图片优先使用缩略图，原图仅在缩略图不可用时回退。"""
    url = _thumb_url(path)
    if url:
        return cl.Image(url=url, name=name, display="inline")
    return cl.Image(path=str(path), name=name, display="inline")



async def _serve_crop(path: str = ""):
    """提供 case 内的输入裁图，供工具步骤用 Markdown 图片内嵌展示。

    只允许读取 ``workflow/ops`` 下的图片，避免把任意本地文件暴露成 URL。
    """
    try:
        target = Path(path).expanduser().resolve()
    except (OSError, ValueError):
        raise HTTPException(status_code=404)
    mime = _IMAGE_MIME.get(target.suffix.lower())
    if (not mime or not target.is_file()
            or "workflow" not in target.parts or "ops" not in target.parts):
        raise HTTPException(status_code=404)
    return FileResponse(target, media_type=mime)


async def _rename_session(session_id: str, payload: dict = Body(...)):
    """重命名左侧会话；只改会话记录，不影响 case 产物。"""
    if not sessions.valid_id(session_id):
        raise HTTPException(status_code=400, detail="无效的会话标识")
    title = str((payload or {}).get("title") or "").strip()
    if not title or len(title) > 40:
        raise HTTPException(status_code=400, detail="会话名称需为 1-40 个字符")
    path = sessions.SESSION_ROOT / f"{session_id}.json"
    if not path.is_file():
        raise HTTPException(status_code=404, detail="会话不存在")
    store = sessions.SessionStore(session_id)
    store.rename(title)
    sessions.export_manifest()
    return {"ok": True, "id": session_id, "title": title}


async def _delete_session(session_id: str):
    """删除会话记录；运行中的会话先终止，运行结果目录保留。"""
    if not sessions.valid_id(session_id):
        raise HTTPException(status_code=400, detail="无效的会话标识")
    path = sessions.SESSION_ROOT / f"{session_id}.json"
    if not path.is_file():
        raise HTTPException(status_code=404, detail="会话不存在")
    store = sessions.SessionStore(session_id)
    roots = [row.get("case_root") for row in store.data.get("runs") or []
             if isinstance(row, dict) and row.get("case_root")]
    runner = ACTIVE_RUNS.get(session_id)
    if runner is not None:
        try:
            await runner.terminate()
        except Exception:  # noqa: BLE001 - 终止失败仍继续删除记录
            logger.warning("删除会话时终止运行失败：%s", session_id, exc_info=True)
    sessions.mark_deleted(session_id, roots)
    try:
        path.unlink(missing_ok=True)
    except OSError as exc:
        raise HTTPException(status_code=500, detail=f"删除失败：{exc}")
    sessions.export_manifest()
    return {"ok": True, "id": session_id}


# Chainlit 的兜底路由会吞掉后注册的路径，这些路由需插到路由表最前面。
cl.server.app.add_api_route("/crop", _serve_crop, methods=["GET"])
cl.server.app.router.routes.insert(0, cl.server.app.router.routes.pop())
cl.server.app.add_api_route("/thumb", _serve_thumb, methods=["GET"])
cl.server.app.router.routes.insert(0, cl.server.app.router.routes.pop())
cl.server.app.add_api_route("/sessions/{session_id}/rename", _rename_session, methods=["POST"])
cl.server.app.router.routes.insert(0, cl.server.app.router.routes.pop())
cl.server.app.add_api_route("/sessions/{session_id}", _delete_session, methods=["DELETE"])
cl.server.app.router.routes.insert(0, cl.server.app.router.routes.pop())


def _detect_a_python():
    """按约定位置自动定位 A 解释器，避免要求用户手填。

    顺序：环境变量 ``TCM_A_PYTHON`` → Linux/Windows 的 vision venv。
    只有都不存在时才返回空串，由调用方提示用户。
    """
    for value in (os.environ.get("TCM_A_PYTHON", ""),
                  str(PROJECT_ROOT / ".venv/vision/bin/python"),
                  str(PROJECT_ROOT / ".venv/vision/Scripts/python.exe")):
        if not value:
            continue
        path = Path(value).expanduser()
        if not path.is_absolute():
            path = PROJECT_ROOT / path
        if path.is_file():
            return str(path)
    return ""


DEFAULT_SETTINGS = {
    "a_python": _detect_a_python(),
    "agent_python": sys.executable,
    "output_root": str(DEFAULT_OUTPUT_ROOT),
    "run_timeout": str(int(DEFAULT_RUN_TIMEOUT)),
}


def _resolve(value):
    """空值返回 ``None``；相对路径按项目根解析（与后端 ``project_path`` 一致）。"""
    text = str(value or "").strip()
    if not text:
        return None
    path = Path(text).expanduser()
    return path if path.is_absolute() else (PROJECT_ROOT / path)


def _settings():
    value = cl.user_session.get("settings")
    if not isinstance(value, dict):
        value = dict(DEFAULT_SETTINGS)
        cl.user_session.set("settings", value)
    return value


def _state():
    value = cl.user_session.get("state")
    if not isinstance(value, dict):
        value = {"emitted": set(), "running": False, "cancelled": False,
                 "runner": None, "case_root": None}
        cl.user_session.set("state", value)
    return value


def _output_root():
    return _resolve(_settings().get("output_root")) or DEFAULT_OUTPUT_ROOT


def _cookie_session_id():
    """读取侧栏写入的会话选择 cookie；不存在或非法时返回 ``None``。"""
    environ = getattr(cl.context.session, "environ", {}) or {}
    header = environ.get("HTTP_COOKIE")
    if not header:
        return None
    cookie = SimpleCookie()
    try:
        cookie.load(header)
    except Exception:  # noqa: BLE001 - 非法 cookie 不应阻断启动
        return None
    morsel = cookie.get("tcm_session")
    value = morsel.value.strip() if morsel else None
    return value if sessions.valid_id(value) else None


def _prepare_legacy():
    """首次使用时把没有会话记录的旧 case 导入为会话，并刷新侧栏清单。"""
    root = _output_root().resolve()
    key = str(root)
    if key not in _LEGACY_SCANNED:
        _LEGACY_SCANNED.add(key)
        try:
            sessions.ensure_legacy(root)
        except Exception as exc:  # noqa: BLE001 - 导入失败不阻断新会话
            logger.warning("导入历史会话失败：%s", exc)
    try:
        sessions.export_manifest()
    except Exception as exc:  # noqa: BLE001
        logger.warning("刷新会话清单失败：%s", exc)


def _session_owned():
    return bool(cl.user_session.get("session_owned", True))


def _cancel_session_watch():
    task = cl.user_session.get("session_watch_task")
    if task is not None and not task.done():
        task.cancel()


def _session_store():
    value = cl.user_session.get("session_store")
    return value if isinstance(value, sessions.SessionStore) else None


def _session_event(kind, text, **extra):
    store = _session_store()
    if store is None:
        return
    try:
        store.event(kind, text, **extra)
    except Exception as exc:  # noqa: BLE001 - 会话记录失败不阻断聊天
        logger.warning("写入会话事件失败：%s", exc)


def _session_status(status):
    store = _session_store()
    if store is None:
        return
    try:
        store.update(status=status)
    except Exception as exc:  # noqa: BLE001
        logger.warning("更新会话状态失败：%s", exc)


def _finish_session_run(case_root, status):
    store = _session_store()
    if store is None or not case_root:
        return
    try:
        store.finish_run(case_root, status)
    except Exception as exc:  # noqa: BLE001
        logger.warning("更新会话运行状态失败：%s", exc)


def _session_subject(subject):
    store = _session_store()
    if store is None:
        return
    try:
        store.set_subject(subject)
    except Exception as exc:  # noqa: BLE001
        logger.warning("更新会话样品失败：%s", exc)


def _session_views(rows, upload_dir):
    store = _session_store()
    if store is None:
        return
    try:
        store.set_views(rows, upload_dir)
    except Exception as exc:  # noqa: BLE001
        logger.warning("更新会话图像失败：%s", exc)


def _session_upload_count(count):
    store = _session_store()
    if store is None:
        return
    try:
        store.set_upload_count(count)
    except Exception as exc:  # noqa: BLE001
        logger.warning("更新会话图像数量失败：%s", exc)


def _record_session_run(case_root, subject, state):
    if not case_root or state.get("run_recorded"):
        return
    store = _session_store()
    if store is not None:
        try:
            store.add_run(case_root, subject)
        except Exception as exc:  # noqa: BLE001 - 记录失败不影响运行
            logger.warning("记录会话运行失败：%s", exc)
    state["run_recorded"] = True
    _session_event("assistant", f"case 已创建：`{Path(case_root).name}`")


def _existing_cases(output_root, kind, subject):
    """记录启动前已存在的同名 case，避免把上一次的目录当成本次结果。"""
    root = Path(output_root)
    if not root.is_dir():
        return set()
    prefix = f"{kind}{subject}_"
    return {item.name for item in root.iterdir() if item.is_dir() and item.name.startswith(prefix)}


def _action(name, payload, label):
    return cl.Action(name=name, payload=payload, label=label)


def _crop_markdown(path, label):
    """工具步骤内的输入裁图：标题 + Markdown 图片，位于结果文本之前。"""
    url = _thumb_url(path) or ("/crop?path=" + quote(str(path), safe=""))
    return f"**输入裁图** · {label}\n\n![输入裁图 · {label}]({url})"


def _answer(result):
    if not result:
        return ""
    if isinstance(result, dict):
        return str(result.get("output") or "").strip()
    return str(getattr(result, "output", "") or "").strip()


async def _emit_images(rows, emitted, settle):
    """按阶段/操作发送尚未展示的图片；同一操作的图片保持一组。"""
    for (stage, _operation), group in artifacts.group_images(rows, [], emitted):
        for start in range(0, len(group), 6):
            chunk = group[start:start + 6]
            elements = []
            for image in chunk:
                emitted.add(image["key"])
                if Path(image["path"]).is_file():
                    elements.append(_image_element(image["path"], image["name"]))
            caption = f"**{stage}**"
            label = artifacts.view_label(chunk)
            if label:
                caption += f" · {label}"
            caption += f" · {len(group)} 张"
            if len(group) > 6:
                caption += f"（第 {start // 6 + 1} 组）"
            if elements:
                await cl.Message(content=caption, elements=elements).send()
            await settle()


async def _watch_planning_stream(case_root, state):
    """实时读取后端规划增量，在最终思考落盘前先展示“模型思考”。"""
    step = None
    request = None
    shown = ""

    async def drop_step():
        nonlocal step
        if step is None:
            return
        if state.get("live_stream_step") is not step:
            step = None
            return
        state["live_stream_step"] = None
        try:
            await step.remove()
        except Exception:  # noqa: BLE001 - 页面已关闭时移除失败可忽略
            pass
        step = None

    try:
        while not state.get("cancelled"):
            if step is not None and state.get("live_stream_step") is not step:
                step = None
            run_dir = artifacts.find_run_dir(Path(case_root))
            stream = artifacts.planning_stream(run_dir) if run_dir else None
            if stream is not None:
                if stream["request"] != request:
                    await drop_step()
                    request = stream["request"]
                    shown = ""
                text = stream["reasoning"] or stream["content"]
                if text and not stream["done"]:
                    if step is None:
                        state["live_stream_step"] = cl.Step(
                            name="规划思考 · 正在生成", type="llm", default_open=True)
                        step = state["live_stream_step"]
                        prefix = ("**模型思考**\n\n" if stream["reasoning"]
                                  else "**模型输出**\n\n")
                        await step.stream_token(prefix + text)
                        shown = text
                    elif text.startswith(shown):
                        delta = text[len(shown):]
                        if delta:
                            await step.stream_token(delta)
                        shown = text
                    else:
                        shown = text
            await asyncio.sleep(0.12)
    except asyncio.CancelledError:
        await drop_step()
        raise
    except Exception as exc:  # noqa: BLE001 - 展示失败不影响后端运行
        logger.warning("规划流式展示失败：%s", exc)
    finally:
        await drop_step()


async def _stream_thought(step, thought):
    """后端只落盘完整思考文本；按前端节奏逐段更新步骤，模拟流式输出。"""
    if (not str(thought.get("text") or "").strip()
            and not str(thought.get("reasoning") or "").strip()):
        step.output = presentation.thought_markdown(thought)
        return
    text = presentation.thought_text(thought)
    meta = presentation.thought_meta(thought)
    duration = min(3.2, max(0.8, len(text) / 240))
    interval = 0.05
    updates = max(8, int(duration / interval))
    chunk = max(1, (len(text) + updates - 1) // updates)
    for end in range(chunk, len(text) + chunk, chunk):
        done = min(end, len(text))
        step.output = text[:done] + ("▍" if done < len(text) else "")
        await step.update()
        if done >= len(text):
            break
        await asyncio.sleep(interval)
    step.output = text + (f"\n\n---\n\n{meta}" if meta else "")


async def _emit_new(view, state, pause=0.0):
    """只追加尚未展示的步骤与图片，不重排既有内容。"""
    emitted = state["emitted"]

    async def settle():
        if pause:
            await asyncio.sleep(pause)

    if view["candidates"] and "candidates" not in emitted:
        async with cl.Step(name="候选提名 · A 三模型整图", type="retrieval",
                           default_open=True) as step:
            step.output = presentation.candidates_markdown(view["candidates"])
        emitted.add("candidates")
        await settle()

    operation_views = artifacts.view_labels_by_operation(view["images"])

    # 按“思考 → 对应工具 → 该工具产物”的顺序渲染；工具仍在执行时只保留
    # 当前“进行中”步骤，等它结束再输出步骤和结果，避免结果排到后续思考之后。
    timeline = artifacts.event_timeline(view["thoughts"], view["tools"])
    pending_thoughts = [f"thought:{event['thought']['index']}" for event in timeline
                        if event["kind"] == "thought"
                        and f"thought:{event['thought']['index']}" not in emitted]
    last_thought = pending_thoughts[-1] if pending_thoughts else None
    # 运行中逐轮模拟流式；已结束的历史回放直接展示完整文本，避免长会话重放过慢。
    running = (view.get("case") or {}).get("status") == "running"
    stream_thoughts = running and len(pending_thoughts) <= 2
    for event in timeline:
        if event["kind"] == "thought":
            thought = event["thought"]
            key = f"thought:{thought['index']}"
            if key in emitted:
                continue
            live_stream = state.get("live_stream_step")
            streamed = key == last_thought and live_stream is not None
            if streamed:
                state["live_stream_step"] = None
                try:
                    await live_stream.remove()
                except Exception:  # noqa: BLE001 - 流式步骤已移除时忽略
                    pass
            async with cl.Step(name=f"规划思考 · 第 {thought['index']} 轮", type="llm",
                               default_open=True) as step:
                if streamed:
                    step.output = presentation.thought_markdown(thought)
                elif (running and key == last_thought) or stream_thoughts:
                    await _stream_thought(step, thought)
                else:
                    step.output = presentation.thought_markdown(thought)
            emitted.add(key)
            await settle()
            continue
        tool = event["tool"]
        if tool.get("status") == "pending":
            break
        key = f"tool:{tool.get('key')}"
        if key in emitted:
            continue
        operation = tool.get("operation") or artifacts.operation_id(tool.get("key"))
        classification = tool.get("classification")
        observation = tool.get("observation")
        labels = operation_views.get(operation)
        if not labels:
            crop_id = ((classification or {}).get("crop_id")
                       or (observation or {}).get("crop_id"))
            label = artifacts.view_label([{"name": crop_id}]) if crop_id else ""
            labels = {label} if label else None
        suffix = f" · {next(iter(labels))}" if labels and len(labels) == 1 else ""
        rows = artifacts.images_for_tool(tool, view["images"])
        elements, groups = [], {}
        for image in rows:
            if image["key"] in emitted or not Path(image["path"]).is_file():
                continue
            emitted.add(image["key"])
            elements.append(_image_element(image["path"], image["name"]))
            groups[image["stage"]] = groups.get(image["stage"], 0) + 1
        input_image = None
        if isinstance(classification, dict):
            input_image = classification.get("crop_png")
        if isinstance(observation, dict):
            input_image = observation.get("crop_png") or input_image
        crop_id = ((classification or {}).get("crop_id")
                   or (observation or {}).get("crop_id"))
        output = presentation.tool_markdown(tool)
        if input_image and Path(input_image).is_file():
            output = _crop_markdown(input_image, crop_id or "裁剪图") + "\n\n" + output
        measure_rows = tool.get("measurements") or []
        if measure_rows:
            output += "\n\n" + presentation.measurements_markdown(measure_rows)
            for row in measure_rows:
                emitted.add(f"measure:{row.get('operation')}:{row.get('instance_id')}")
        if groups:
            output += "\n\n**产物**：" + "、".join(f"{stage} {count} 张"
                                                 for stage, count in groups.items())
        async with cl.Step(name=f"工具执行 · {tool.get('tool') or '未知'}{suffix}", type="tool",
                           elements=elements, default_open=True) as step:
            step.output = output
        emitted.add(key)
        await settle()

    pending = {row.get("operation") or artifacts.operation_id(row.get("key"))
               for row in view["tools"] if row.get("status") == "pending"}
    claimed, late = set(), []
    for tool in view["tools"]:
        rows = artifacts.images_for_tool(tool, view["images"])
        claimed.update(image["key"] for image in rows)
        if f"tool:{tool.get('key')}" in emitted:
            operation = tool.get("operation") or artifacts.operation_id(tool.get("key"))
            if operation not in pending:
                late.extend(image for image in rows if image["key"] not in emitted)
    completed = view["case"].get("status") in ("completed", "failed")
    since = state.setdefault("orphan_since", {})
    now = time.time()
    ready = list(late)
    for image in view["images"]:
        if image["key"] in emitted or image["key"] in claimed:
            continue
        if completed:
            ready.append(image)
            continue
        first = since.setdefault(image["key"], now)
        if now - first >= ORPHAN_GRACE_SECONDS:
            ready.append(image)
    live_keys = {image["key"] for image in view["images"]}
    for orphan_key in list(since):
        if orphan_key in emitted or orphan_key not in live_keys:
            since.pop(orphan_key, None)
    if ready:
        await _emit_images(ready, emitted, settle)

    remaining_measure = [
        row for row in view.get("measurements") or []
        if f"measure:{row.get('operation')}:{row.get('instance_id')}" not in emitted
    ]
    if remaining_measure:
        await cl.Message(content=presentation.measurements_markdown(remaining_measure)).send()
        for row in remaining_measure:
            emitted.add(f"measure:{row.get('operation')}:{row.get('instance_id')}")
        await settle()


async def _render_case(case_root, state, pause=0.0):
    view = artifacts.build_view(case_root)
    await _emit_new(view, state, pause=pause)
    if "report" not in state["emitted"]:
        report = view.get("report")
        if isinstance(report, dict) and report.get("available"):
            await cl.Message(content=presentation.report_markdown(view)).send()
            state["emitted"].add("report")
    return view


async def _start_chat_settings():
    try:
        await cl.ChatSettings([
            cl.input_widget.TextInput(id="a_python", label="A 解释器（留空自动检测 .venv/vision）",
                                      initial=DEFAULT_SETTINGS["a_python"],
                                      placeholder="默认 .venv/vision/bin/python"),
            cl.input_widget.TextInput(id="agent_python", label="后端解释器（运行 multi-view）",
                                      initial=DEFAULT_SETTINGS["agent_python"]),
            cl.input_widget.TextInput(id="output_root", label="输出根目录",
                                      initial=DEFAULT_SETTINGS["output_root"]),
            cl.input_widget.TextInput(id="run_timeout", label="单任务超时（秒）",
                                      initial=DEFAULT_SETTINGS["run_timeout"]),
        ]).send()
    except Exception:  # noqa: BLE001 - 设置面板不可用时改由提问获取
        pass


@cl.on_chat_start
async def on_chat_start():
    cl.user_session.set("settings", dict(DEFAULT_SETTINGS))
    cl.user_session.set("session_watch_task", None)
    _prepare_legacy()

    selected = _cookie_session_id()
    record = None
    if selected:
        try:
            record = sessions.SessionStore.load(sessions.SESSION_ROOT / f"{selected}.json")
        except (OSError, ValueError, FileNotFoundError):
            record = None
    if record is not None:
        cl.user_session.set("session_store", sessions.SessionStore(selected))
        cl.user_session.set("session_owned", False)
        await _start_chat_settings()
        logger.info("开始渲染历史会话：%s", selected)
        try:
            await _render_session(record, selected)
        except Exception:  # noqa: BLE001 - 记录异常，便于定位前端显示中断
            logger.exception("渲染历史会话失败：%s", selected)
            raise
        return

    cl.user_session.set("session_owned", True)
    try:
        cl.user_session.set("session_store", sessions.SessionStore.create())
    except OSError as exc:
        logger.warning("创建会话记录失败：%s", exc)
    state = _state()
    await cl.Message(content=presentation.intro_markdown()).send()
    await _start_chat_settings()
    # 进入新会话即弹出上传卡片，不需要用户先发一条消息。
    await _run_flow(state)


@cl.on_settings_update
async def on_settings_update(settings):
    current = _settings()
    for key in ("a_python", "agent_python", "output_root", "run_timeout"):
        if key in settings and settings[key] is not None:
            current[key] = str(settings[key]).strip()
    cl.user_session.set("settings", current)


@cl.on_chat_end
async def on_chat_end():
    store = _session_store()
    logger.info("页面会话结束：%s", getattr(store, "id", "") or "-")
    _cancel_session_watch()
    try:
        if not _session_owned():
            # 会话查看页只读，不修改会话状态，也不终止后台运行。
            return
        if store is not None and not store.has_content:
            try:
                store.path.unlink(missing_ok=True)
                sessions.export_manifest()
            except OSError:
                pass
        state = cl.user_session.get("state") or {}
        runner = state.get("runner") if isinstance(state, dict) else None
        if runner is not None and (store is None or store.id not in ACTIVE_RUNS):
            await runner.terminate()
        # 已登记的运行由后台看护任务继续，页面切换或关闭不会中断。
    except Exception:  # noqa: BLE001 - 会话关闭时尽力清理
        pass


async def _render_session(record, session_id, pause=0.01):
    """在主界面显示一条会话：摘要、图像、事件与关联运行。"""
    started = time.perf_counter()
    title = record.get("title") or "未命名会话"
    lines = [
        f"### 会话 · {title}",
        "",
        f"- 创建时间：{sessions.format_time(record.get('created_at')) or '—'}",
        f"- 更新时间：{sessions.format_time(record.get('updated_at')) or '—'}",
        f"- 状态：{sessions.status_label(record.get('status'))}",
    ]
    if record.get("subject"):
        lines.append(f"- 样品：{record['subject']}")
    views = record.get("views") or []
    runs = [run for run in record.get("runs") or [] if isinstance(run, dict)]
    upload_count = record.get("upload_count") or len(views)
    lines.append(f"- 图像：{upload_count} 张 ｜ 关联运行：{len(runs)} 次")
    await cl.Message(content="\n".join(lines)).send()

    elements = []
    for view in views:
        if not isinstance(view, dict):
            continue
        path = view.get("preview") or view.get("path")
        if not path or Path(str(path)).suffix.lower() in (".tif", ".tiff"):
            continue
        if Path(str(path)).is_file():
            elements.append(_image_element(path, view.get("view") or "图像"))
    if elements:
        await cl.Message(content=f"**已保存图像** · {len(elements)} 张",
                         elements=elements).send()
        if pause:
            await asyncio.sleep(pause)

    for event in (record.get("events") or [])[:100]:
        if not isinstance(event, dict):
            continue
        text = str(event.get("text") or "").strip()
        if not text:
            continue
        kind = event.get("kind")
        if kind == "user":
            content = f"**用户**：{text}"
        elif kind == "error":
            content = f"**错误**：{text}"
        else:
            content = text
        await cl.Message(content=content).send()
        if pause:
            await asyncio.sleep(pause)

    output_root = _output_root().resolve()
    rendered = set()
    has_running = bool(record.get("status") == "running")
    for index, run in enumerate(runs, 1):
        status = run.get("status")
        case_root = run.get("case_root")
        if status == "running":
            has_running = True
            continue
        subject = run.get("subject") or record.get("subject") or "未命名"
        await cl.Message(content=f"### 运行 {index} · {subject}（{sessions.status_label(status)}）").send()
        if pause:
            await asyncio.sleep(pause)
        if not case_root:
            await cl.Message(content="该运行没有记录 case 目录。").send()
            continue
        try:
            path = Path(str(case_root)).resolve()
            path.relative_to(output_root)
        except (OSError, ValueError):
            await cl.Message(content=f"case 目录不在当前输出根内：`{case_root}`").send()
            continue
        if not path.is_dir():
            await cl.Message(content=f"case 目录不存在：`{path}`").send()
            continue
        marker = str(path)
        if marker in rendered:
            continue
        view = await _render_case(path, {"emitted": set()}, pause=pause)
        rendered.add(marker)
        if not (view.get("report") or {}).get("available"):
            await cl.Message(content="该运行未生成判别报告，已展示现有推理过程。").send()

    if has_running:
        if session_id in ACTIVE_RUNS:
            await cl.Message(
                content="该会话仍在运行；关闭页面不会中断后端任务。",
                actions=[_action("stop_session", {"session_id": session_id},
                                 "停止此会话的运行")],
            ).send()
        cl.user_session.set(
            "session_watch_task",
            asyncio.create_task(_watch_session(session_id, rendered, pause=0.02)),
        )
    elif not runs:
        await cl.Message(content="该会话没有关联运行记录。").send()
    status = record.get("status")
    if not has_running and status in ("completed", "failed", "cancelled", "interrupted"):
        await cl.Message(content=f"**会话状态**：{sessions.status_label(status)}").send()
    logger.info("历史会话渲染完成：%s，%.1f 秒，%d 次运行",
                session_id, time.perf_counter() - started, len(runs))


async def _watch_session(session_id, rendered, pause=0.02):
    """在查看页持续同步仍在运行的会话；不写会话记录。"""
    states = {}
    status_message = await cl.Message(content="**会话进行中**，正在同步最新推理…").send()
    idle = 0
    last_activity = 0.0
    record = None
    try:
        while True:
            try:
                record = sessions.SessionStore.load(
                    sessions.SESSION_ROOT / f"{session_id}.json")
            except (OSError, ValueError, FileNotFoundError):
                break
            runs = [run for run in record.get("runs") or [] if isinstance(run, dict)]
            output_root = _output_root().resolve()
            last_case_status = None
            for index, run in enumerate(runs, 1):
                status = run.get("status")
                case_root = run.get("case_root")
                if not case_root:
                    continue
                try:
                    path = Path(str(case_root)).resolve()
                    path.relative_to(output_root)
                except (OSError, ValueError):
                    continue
                if not path.is_dir():
                    continue
                marker = str(path)
                if marker in rendered and status != "running":
                    continue
                if marker not in states:
                    states[marker] = {"emitted": set()}
                    subject = run.get("subject") or record.get("subject") or "未命名"
                    await cl.Message(
                        content=f"### 运行 {index} · {subject}（{sessions.status_label(status)}）"
                    ).send()
                view = await _render_case(path, states[marker], pause=pause)
                if status == "running":
                    try:
                        run_dir = artifacts.find_run_dir(path)
                        candidates = [path / "interface_status.json"]
                        if run_dir is not None:
                            candidates += [run_dir / "agent_trace.json",
                                           run_dir / "workflow" / "operations.json",
                                           run_dir / "planning_stream.jsonl"]
                            ops_dir = run_dir / "workflow" / "ops"
                            if ops_dir.is_dir():
                                candidates += [item / "stage.log" for item in ops_dir.iterdir()
                                               if (item / "stage.log").is_file()]
                        stamps = [item.stat().st_mtime for item in candidates if item.is_file()]
                        activity = max(stamps) if stamps else 0.0
                    except OSError:
                        activity = 0.0
                    if activity > last_activity:
                        last_activity = activity
                        idle = 0
                if status == "running" and states[marker].get("stream_task") is None:
                    task = asyncio.create_task(_watch_planning_stream(path, states[marker]))
                    states[marker]["stream_task"] = task
                    BACKGROUND_TASKS.add(task)
                    task.add_done_callback(BACKGROUND_TASKS.discard)
                last_case_status = (view.get("case") or {}).get("status")
                if status != "running" and last_case_status in ("completed", "failed", "cancelled"):
                    rendered.add(marker)
            status = record.get("status")
            if status not in ("running", "waiting_upload", "waiting_tag", "new"):
                break
            if status == "running" and session_id not in ACTIVE_RUNS:
                idle += 1
                if idle >= IDLE_RECONCILE_SECONDS:
                    final = ("completed" if last_case_status == "completed"
                             else ("failed" if last_case_status == "failed" else "interrupted"))
                    logger.warning(
                        "会话 %s 已 %s 秒无活动且无登记运行，按 %s 收尾；ACTIVE_RUNS=%s",
                        session_id, IDLE_RECONCILE_SECONDS, final, list(ACTIVE_RUNS))
                    try:
                        store = sessions.SessionStore(session_id)
                        for run in list(store.data.get("runs") or []):
                            if isinstance(run, dict) and run.get("status") == "running":
                                store.finish_run(run.get("case_root"), final)
                        store.update(status=final)
                    except Exception as exc:  # noqa: BLE001 - 对账失败不阻断查看
                        logger.warning("会话状态对账失败：%s", exc)
                    status_message.content = f"**会话状态**：{sessions.status_label(final)}"
                    await status_message.update()
                    return
            else:
                idle = 0
            await asyncio.sleep(1)
        if record is not None:
            status_message.content = f"**会话状态**：{sessions.status_label(record.get('status'))}"
            await status_message.update()
    except asyncio.CancelledError:
        raise
    except Exception:  # noqa: BLE001 - 页面同步失败时提示刷新，避免静默停更
        logger.exception("会话同步任务失败：%s", session_id)
        try:
            status_message.content = "**会话同步中断，请刷新页面**"
            await status_message.update()
        except Exception:  # noqa: BLE001 - 连接已断开时无法提示
            pass
    finally:
        for state in states.values():
            task = state.pop("stream_task", None)
            if task is not None:
                task.cancel()


@cl.action_callback("stop_session")
async def on_stop_session(action):
    payload = action.payload if isinstance(action.payload, dict) else {}
    session_id = str(payload.get("session_id") or "").strip()
    if not sessions.valid_id(session_id):
        await cl.Message(content="无效的会话标识。").send()
        return
    runner = ACTIVE_RUNS.get(session_id)
    if runner is None:
        await cl.Message(content="未找到该会话正在运行的后端进程。").send()
        return
    try:
        await runner.terminate()
    except Exception as exc:  # noqa: BLE001 - 停止失败要告知用户
        await cl.Message(content=f"停止运行失败：{exc}").send()
        return
    store = sessions.SessionStore(session_id)
    for run in list(store.data.get("runs") or []):
        if isinstance(run, dict) and run.get("status") == "running":
            store.finish_run(run.get("case_root"), "cancelled")
    store.update(status="cancelled")
    await cl.Message(content="已停止该会话的运行。").send()


@cl.on_stop
async def on_stop():
    """Chainlit 在用户点击输入框停止按钮时调用；消息 Action 在任务运行期间会被禁用。"""
    if not _session_owned():
        return
    _session_event("user", "停止当前任务")
    _session_status("cancelled")
    state = _state()
    state["cancelled"] = True
    store = _session_store()
    runner = state.get("runner") or (ACTIVE_RUNS.get(store.id) if store else None)
    if runner is not None:
        await runner.terminate()


@cl.on_message
async def on_message(message: cl.Message):
    state = _state()
    text = str(getattr(message, "content", "") or "").strip()
    if text:
        _session_event("user", text)
    if state.get("active"):
        await cl.Message(content="当前流程正在等待上传或运行，请按页面提示操作。").send()
        return
    await _run_flow(state)


async def _run_flow(state):
    """一次完整流程：上传 → 代号 → 实跑（含环境检查）；会话开始与重新发起共用。"""
    if state.get("active"):
        return
    store = _session_store()
    if (store is not None and store.data.get("status") == "running"
            and store.id in ACTIVE_RUNS):
        await cl.Message(content="当前会话仍在运行，请等待完成或先停止后再发起新运行。").send()
        return
    cl.user_session.set("session_owned", True)
    _cancel_session_watch()
    state["active"] = True
    state.update({"running": True, "cancelled": False, "emitted": set(),
                  "runner": None, "case_root": None, "run_recorded": False})
    try:
        await _start_flow(state)
    except asyncio.CancelledError:
        # Chainlit 的停止按钮先取消当前任务；这里确保后端进程树一并终止。
        runner = state.get("runner")
        store = _session_store()
        keep_running = (store is not None and runner is not None
                        and ACTIVE_RUNS.get(store.id) is runner)
        if runner is not None and not keep_running:
            await runner.terminate()
        if state.get("cancelled"):
            _session_status("cancelled")
        raise
    except Exception as exc:  # noqa: BLE001 - 前端异常不应悬挂任务状态
        logger.exception("前端流程异常：%s: %s", type(exc).__name__, exc)
        await cl.Message(content=f"前端处理异常：{type(exc).__name__}: {exc}").send()
    finally:
        state["running"] = False
        state["runner"] = None
        state["ask_task"] = None
        state["active"] = False


async def _start_flow(state):
    _ensure_upload_dir()
    # 上传等待单独成任务：查看历史会话时据此判断流程只是等待上传，而不是已在运行。
    ask_task = asyncio.create_task(cl.AskFileMessage(
        content="请上传同一样品的显微图像（可多张；上传顺序即视野顺序）",
        accept=["image/jpeg", "image/png", "image/tiff", "image/bmp"],
        max_files=MAX_FILES,
        max_size_mb=MAX_SIZE_MB,
        timeout=600,
    ).send())
    state["ask_task"] = ask_task
    try:
        files = await ask_task
    except asyncio.CancelledError:
        # 停止按钮取消的是外层任务，挂起的上传询问需一并取消，避免留下无人接收的卡片。
        ask_task.cancel()
        state["ask_task"] = None
        if state.get("cancelled"):
            await cl.Message(content="已取消上传等待。发送任意消息可重新开始。").send()
            return
        raise
    finally:
        state["ask_task"] = None
    if not files:
        _session_event("error", "未收到图片，已取消本次任务。")
        _session_status("cancelled")
        await cl.Message(content="未收到图片，已取消本次任务。").send()
        return

    sources = [(item.name, Path(item.path)) for item in files]
    _session_event("user", f"上传 {len(sources)} 张：{'、'.join(name for name, _ in sources)}")
    _session_upload_count(len(sources))
    _session_status("waiting_tag")
    errors = inputs.validate_selection([name for name, _ in sources])
    if errors:
        detail = "上传校验失败：\n" + "\n".join(f"- {item}" for item in errors)
        _session_event("error", detail)
        _session_status("cancelled")
        await cl.Message(content=detail).send()
        return

    subject = await _ask_tag("请输入样品代号（1-16 位中文/字母/数字/连字符），例如 S07", "测试对象")
    if subject is None:
        _session_status("cancelled")
        return
    _session_subject(subject)
    # 测试目的不影响鉴别，统一登记为默认用途，不再打断上传流程。
    purpose = "显微鉴别"

    config = await _resolve_config()
    if config is None:
        _session_event("error", "解释器或输出配置检查未通过，已取消本次任务。")
        _session_status("cancelled")
        return

    upload_dir = UPLOAD_ROOT / f"{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}"
    try:
        rows = inputs.stage_uploads(sources, upload_dir)
    except inputs.InputError as exc:
        _session_event("error", f"上传处理失败：{exc}")
        _session_status("cancelled")
        await cl.Message(content=f"上传处理失败：{exc}").send()
        return
    _session_views(rows, upload_dir)
    await cl.Message(
        content=presentation.manifest_markdown(rows, upload_dir),
        elements=[_image_element(row.get("preview") or upload_dir / row["view"], row["view"])
                  for row in rows],
    ).send()

    runner = BackendRunner(
        project_root=PROJECT_ROOT,
        agent_python=config["agent_python"],
        a_python=config["a_python"],
        output_root=config["output_root"],
        source_dir=upload_dir,
        subject=subject,
        purpose=purpose,
    )
    state["runner"] = runner

    await cl.Message(content="正在创建 case 并执行环境检查；通过后自动进入鉴别。"
                            "运行期间可点击输入框右侧的停止按钮取消。").send()
    _session_event("assistant", "正在创建 case 并执行环境检查；通过后自动进入鉴别。")
    _session_status("running")
    live_started = time.time()
    code, case_root, cancelled = await _run_live(
        runner, config, subject, live_started,
        _existing_cases(config["output_root"], "实测", subject), state)
    _record_session_run(case_root or state.get("case_root"), subject, state)
    if cancelled:
        _finish_session_run(case_root or state.get("case_root"), "cancelled")
        _session_event("assistant", "已取消：本次运行未完成，已渲染内容保留。")
        _session_status("cancelled")
        await cl.Message(content="已取消：本次运行未完成，已渲染内容保留；case 终态由后端记录。").send()
        return
    if code is None:
        _finish_session_run(case_root or state.get("case_root"), "failed")
        _session_event("error", "无法启动后端进程。")
        _session_status("failed")
        return
    if code != 0:
        _finish_session_run(case_root, "failed")
        _session_status("failed")
        doctor, _ = (artifacts.read_json_safe(Path(case_root) / "doctor.json")
                     if case_root else (None, None))
        if isinstance(doctor, dict) and doctor.get("ready") is False:
            _session_event("error", "环境预检未通过，未进入模型推理。")
            await cl.Message(content=presentation.doctor_markdown(doctor)).send()
            return
        tail = runner.stderr_text().strip()[-1500:]
        _session_event("error", f"后端进程退出码 {code}。")
        await cl.Message(content=f"后端进程退出码 {code}。" +
                                (f"\n\n```text\n{tail}\n```" if tail else "")).send()
    else:
        _finish_session_run(case_root, "completed")
        _session_status("completed")
        _session_event("assistant", "鉴别完成。")
    view = artifacts.build_view(case_root) if case_root else None
    if view is None:
        _session_event("error", "任务结束，但未发现本次 case 目录。")
        await cl.Message(content="任务结束，但未发现本次 case 目录。").send()
    elif not (view.get("report") or {}).get("available"):
        _session_event("error", "任务结束，但未找到判别报告。")
        await cl.Message(content="任务结束，但未找到判别报告；上方为已取得的过程信息。").send()


async def _ask_tag(prompt, label):
    """最多 3 次；容忍把提示语一起输入，例如“样品代号：S05”。"""
    _session_event("assistant", prompt)
    for attempt in range(3):
        question = prompt if attempt == 0 else f"{prompt}（请只输入代号本身，例如 S07）"
        result = await cl.AskUserMessage(content=question, timeout=300).send()
        value = _answer(result)
        _session_event("user", value or "（空）")
        error = inputs.validate_tag(label, value)
        if not error:
            return inputs.normalize_tag(value)
        _session_event("error", f"{error}；请重试（第 {attempt + 2}/3 次）。")
        await cl.Message(content=f"{error}；请重试（第 {attempt + 2}/3 次）。").send()
    _session_event("error", "未获得合法短标签，已取消本次上传。")
    await cl.Message(content="未获得合法短标签，已取消本次上传。").send()
    return None


async def _resolve_config():
    settings = _settings()
    a_python = str(settings.get("a_python") or "").strip() or _detect_a_python()
    if not a_python:
        prompt = ("未自动找到 A 解释器（默认查找 .venv/vision/bin/python）。"
                  "请填写路径；相对路径按项目根解析。")
        _session_event("assistant", prompt)
        result = await cl.AskUserMessage(content=prompt, timeout=600).send()
        a_python = _answer(result)
        _session_event("user", a_python or "（空）")
    a_path = _resolve(a_python)
    if a_path is None or not a_path.exists():
        _session_event("error", f"A 解释器不存在：{a_python or '（空）'}")
        await cl.Message(content=f"A 解释器不存在：`{a_python or '（空）'}`。"
                                "请在设置面板填写后重试。").send()
        return None
    agent_python = _resolve(settings.get("agent_python")) or Path(sys.executable)
    if not Path(agent_python).exists():
        _session_event("error", f"后端解释器不存在：{agent_python}")
        await cl.Message(content=f"后端解释器不存在：`{agent_python}`").send()
        return None
    settings["a_python"] = str(a_path)
    settings["agent_python"] = str(agent_python)
    cl.user_session.set("settings", settings)
    try:
        timeout = float(str(settings.get("run_timeout") or "").strip() or DEFAULT_RUN_TIMEOUT)
    except ValueError:
        timeout = DEFAULT_RUN_TIMEOUT
    if timeout <= 0:
        timeout = DEFAULT_RUN_TIMEOUT
    return {
        "a_python": str(a_path),
        "agent_python": str(agent_python),
        "output_root": _output_root(),
        "run_timeout": timeout,
    }


def _current_activity(view):
    """从工具账本里取当前未结束的动作，返回 ``(tool, 已运行秒数)`` 或 ``None``。"""
    return artifacts.current_activity(view)


async def _update_live_step(step, view, running=True, detail=None):
    """常驻步骤：显示当前动作与已运行秒数；空闲时说明正在等待下一轮规划。"""
    activity = _current_activity(view)
    if detail:
        step.name = detail
    elif activity:
        step.name = f"进行中 · {activity[0]}"
    if activity:
        step.output = f"**{activity[0]}** 执行中，已 {activity[1]:.0f} 秒"
    elif running:
        step.output = "等待下一轮规划…"
    else:
        step.output = "调查已结束"
    await step.update()


async def _watch_active_run(runner, session_id, config, subject, live_started, existing):
    """后台看护一次运行；页面切换或 websocket 断开后仍继续更新会话状态。"""
    store = sessions.SessionStore(session_id)
    case_root = None
    try:
        while runner.returncode is None:
            if case_root is None:
                case_root = artifacts.find_case_dir(
                    config["output_root"], "实测", subject,
                    since=live_started, exclude=existing)
                if case_root is not None:
                    store.add_run(case_root, subject)
            await asyncio.sleep(2)
        code = await runner.wait()
        if case_root is None:
            case_root = artifacts.find_case_dir(
                config["output_root"], "实测", subject,
                since=live_started, exclude=existing)
        if case_root is not None:
            store.add_run(case_root, subject)
        status = ("cancelled" if store.data.get("status") == "cancelled"
                  else ("completed" if code == 0 else "failed"))
        if case_root is not None:
            store.finish_run(case_root, status)
        store.update(status=status)
    except asyncio.CancelledError:
        raise
    except Exception as exc:  # noqa: BLE001 - 看护失败只记日志
        logger.warning("后台看护运行失败：%s", exc)
    finally:
        ACTIVE_RUNS.pop(session_id, None)


async def _run_live(runner, config, subject, live_started, existing, state):
    """启动实跑并轮询渲染；返回 ``(退出码, case 根, 是否取消)``。"""
    status_message = await cl.Message(content="正在创建 case 并启动鉴别…").send()
    try:
        await runner.start(dry_run=False)
    except Exception as exc:  # noqa: BLE001 - 启动失败要落到界面
        status_message.content = f"无法启动后端进程：{exc}"
        await status_message.update()
        return None, None, False

    store = _session_store()
    if store is not None:
        ACTIVE_RUNS[store.id] = runner
        task = asyncio.create_task(_watch_active_run(
            runner, store.id, config, subject, live_started, existing))
        BACKGROUND_TASKS.add(task)
        task.add_done_callback(BACKGROUND_TASKS.discard)

    live_step = cl.Step(name="进行中", type="tool", default_open=True)
    await live_step.send()
    case_root = None
    view = None
    last_update = 0.0
    try:
        while True:
            if state.get("cancelled"):
                break
            await asyncio.sleep(POLL_SECONDS)
            if case_root is None:
                case_root = artifacts.find_case_dir(config["output_root"], "实测", subject,
                                                    since=live_started, exclude=existing)
                state["case_root"] = str(case_root) if case_root else None
            if case_root is not None and not state.get("run_recorded"):
                _record_session_run(case_root, subject, state)
            if case_root is not None:
                view = await _render_case(case_root, state)
                if state.get("stream_task") is None:
                    task = asyncio.create_task(_watch_planning_stream(case_root, state))
                    state["stream_task"] = task
                    BACKGROUND_TASKS.add(task)
                    task.add_done_callback(BACKGROUND_TASKS.discard)
            await _update_live_step(live_step, view, running=True)
            now = time.time()
            if now - last_update >= STATUS_UPDATE_SECONDS:
                last_update = now
                content = presentation.status_markdown(view, now - live_started, running=True)
                if content != status_message.content:
                    status_message.content = content
                    await status_message.update()
            if runner.returncode is not None:
                break
            if now - live_started > config["run_timeout"]:
                await cl.Message(content=f"超过单任务超时（{int(config['run_timeout'])} 秒），正在停止进程树…").send()
                await runner.terminate()
                state["cancelled"] = True
                break

        code = await runner.wait()
        store = _session_store()
        cancelled = bool(state.get("cancelled")
                         or (store is not None and store.data.get("status") == "cancelled"))
        if not cancelled:
            if case_root is None:
                case_root = artifacts.find_case_dir(config["output_root"], "实测", subject,
                                                    since=live_started, exclude=existing)
            view = artifacts.build_view(case_root) if case_root else None
            if view is not None:
                await _render_case(case_root, state)
                status_message.content = presentation.status_markdown(view, time.time() - live_started,
                                                                      running=False)
                await status_message.update()
        return code, case_root, cancelled
    except asyncio.CancelledError:
        store = _session_store()
        keep_running = (store is not None and runner is not None
                        and ACTIVE_RUNS.get(store.id) is runner)
        if state.get("cancelled") or not keep_running:
            state["cancelled"] = True
            _finish_session_run(state.get("case_root"), "cancelled")
            _session_status("cancelled")
            if runner is not None:
                await runner.terminate()
        raise
    finally:
        stream_task = state.pop("stream_task", None)
        if stream_task is not None:
            stream_task.cancel()
        try:
            await _update_live_step(live_step, view, running=False,
                                    detail="进行中 · 已取消" if state.get("cancelled") else "进行中 · 已结束")
        except Exception:  # noqa: BLE001 - 收尾标记失败不应覆盖真实结果
            pass


if __name__ == "__main__":  # 便于直接 python frontend/app.py 自检导入
    print("请使用 chainlit run frontend/app.py -w 启动前端")
