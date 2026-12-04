"""只读解析 ``运行结果/<case>`` 与 ``runs/fusion_<id>`` 下的后端产物。

设计约束：
- 只读、幂等，不写入 case 目录；任何文件缺失或处于半写状态都返回 ``None``
  和原因，不抛异常，保证轮询渲染可以跳过本轮继续。
- 所有路径以 case 目录为根拼装，不采信产物里记录的绝对路径（历史运行来自
  其他机器，绝对路径可能不存在）。

主要定义：
- ``read_json_safe`` / ``read_text_safe``：容忍半写与缺失的读取。
- ``resolve_case_root``：从 CLI 输出的 run 目录回到 case 根。
- ``find_case_dir``：按命名规则找到本次新建的 case（后端只在结束时输出路径）。
- ``build_view``：汇总一次渲染所需的全部只读数据。
"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path

from frontend import measurements

RUN_DIR_PREFIX = "fusion_"
_IMAGE_LIMIT = 80
_VIEW_PATTERN = re.compile(r"(view[-_]?\d+)", re.IGNORECASE)
_OPERATION_ID_LENGTH = 16


def read_json_safe(path):
    """读取 JSON；缺失或半写时返回 ``(None, 原因)``。"""
    target = Path(path)
    try:
        with target.open("r", encoding="utf-8") as stream:
            return json.load(stream), None
    except FileNotFoundError:
        return None, "missing"
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        return None, f"半写或非法 JSON：{type(exc).__name__}"
    except OSError as exc:
        return None, f"读取失败：{exc}"


def read_text_safe(path):
    """读取文本；缺失或解码失败返回 ``(None, 原因)``。"""
    target = Path(path)
    try:
        return target.read_text(encoding="utf-8"), None
    except FileNotFoundError:
        return None, "missing"
    except (UnicodeDecodeError, OSError) as exc:
        return None, f"读取失败：{exc}"


def resolve_case_root(directory):
    """把 CLI 输出的目录统一成 case 根。

    ``multi-view`` 实跑结束时输出的是 ``<case>/runs/fusion_<id>``，预检输出的是
    ``<case>`` 本身。
    """
    path = Path(str(directory))
    if path.name.startswith(RUN_DIR_PREFIX) and path.parent.name == "runs":
        return path.parent.parent
    if path.name == "runs":
        return path.parent
    return path


def find_case_dir(output_root, kind, subject, since=None, exclude=(), tolerance=3.0):
    """按 ``<kind><subject>_M月D日HH时mm分ss秒`` 规则找本次新建的 case 目录。

    后端要等整次运行结束才输出目录，前端在运行期间只能按命名规则发现。
    ``since`` 为任务启动时间戳，早于它（含容差）的目录不参与匹配。
    """
    root = Path(output_root)
    if not root.is_dir():
        return None
    prefix = f"{kind}{subject}_"
    matches = []
    for item in root.iterdir():
        if not item.is_dir() or not item.name.startswith(prefix) or item.name in exclude:
            continue
        try:
            mtime = item.stat().st_mtime
        except OSError:
            continue
        if since is not None and mtime + tolerance < since:
            continue
        matches.append((mtime, item.name, item))
    if not matches:
        return None
    matches.sort(key=lambda row: (row[0], row[1]))
    return matches[-1][2]


def find_run_dir(case_root):
    """定位 case 下最新的 ``runs/fusion_<id>``；不可用时返回 ``None``。"""
    runs = Path(case_root) / "runs"
    if runs.is_dir():
        candidates = [d for d in runs.iterdir() if d.is_dir() and d.name.startswith(RUN_DIR_PREFIX)]
        if candidates:
            candidates.sort(key=lambda p: (p.stat().st_mtime, p.name))
            return candidates[-1]
    location, _ = read_json_safe(Path(case_root) / "run_location.json")
    if isinstance(location, dict) and location.get("directory"):
        recorded = Path(str(location["directory"]))
        if recorded.is_dir():
            return recorded
        # 历史运行记录的是其他机器的绝对路径，按目录名回退到本机 case 下查找。
        fallback = runs / recorded.name
        if fallback.is_dir():
            return fallback
    return None


def case_status(case_root):
    """读取 ``interface_status.json`` 的任务状态字段。"""
    data, error = read_json_safe(Path(case_root) / "interface_status.json")
    if not isinstance(data, dict):
        return {"status": None, "stage": None, "error_code": None}, error
    return {
        "status": data.get("status"),
        "stage": data.get("stage"),
        "error_code": data.get("error_code"),
        "kind": data.get("kind"),
        "subject": data.get("subject"),
        "purpose": data.get("purpose"),
        "view_count": data.get("view_count"),
        "started_at": data.get("started_at"),
        "dry_run": data.get("dry_run"),
    }, None


def a_candidates(run_dir):
    """A 三模型整图候选：同一视野内按标签取平均，再跨视野等权平均。"""
    data, error = read_json_safe(Path(run_dir) / "a_prediction.json")
    if not isinstance(data, dict):
        return [], error
    totals, counts = {}, {}
    for view in data.get("view_predictions") or []:
        if not isinstance(view, dict):
            continue
        for row in view.get("ranking") or []:
            if not isinstance(row, dict):
                continue
            label = row.get("label")
            if not isinstance(label, str) or not label:
                continue
            try:
                probability = float(row.get("probability") or 0.0)
            except (TypeError, ValueError):
                probability = 0.0
            totals[label] = totals.get(label, 0.0) + probability
            counts[label] = counts.get(label, 0) + 1
    if not totals:
        # 单图历史产物可能把平均榜放在顶层。
        for row in data.get("ranking") or []:
            if isinstance(row, dict) and isinstance(row.get("label"), str):
                totals[row["label"]] = float(row.get("probability") or 0.0)
                counts[row["label"]] = 1
    rows = [
        {"label": label, "probability": totals[label] / max(counts[label], 1), "views": counts[label]}
        for label in totals
    ]
    rows.sort(key=lambda row: row["probability"], reverse=True)
    return rows[:8], None


def thoughts(run_dir):
    """规划思考：``agent_trace.json`` 中 ``phase=thought`` 的事件，按发生顺序。"""
    data, error = read_json_safe(Path(run_dir) / "agent_trace.json")
    if not isinstance(data, dict):
        return [], error
    rows = []
    for event in data.get("events") or []:
        if not isinstance(event, dict) or event.get("phase") != "thought":
            continue
        advisory = event.get("stop_advisory") if isinstance(event.get("stop_advisory"), dict) else {}
        usage = event.get("usage") if isinstance(event.get("usage"), dict) else {}
        choice = event.get("execution_choice") if isinstance(event.get("execution_choice"), dict) else {}
        rows.append({
            "index": len(rows) + 1,
            "text": str(event.get("decision_summary") or "").strip(),
            "reasoning": str(event.get("reasoning_content") or "").strip(),
            "proposed_text": str(event.get("proposed_decision_summary") or "").strip(),
            "summary_source": event.get("decision_summary_source"),
            "tool": event.get("tool"),
            "action_id": event.get("action_id"),
            "physical_partner_ids": event.get("physical_partner_ids") or [],
            "decision_source": event.get("decision_source"),
            "execution_kind": choice.get("kind"),
            "stop_advisory": advisory.get("recommend"),
            "stop_reason_hint": advisory.get("why"),
            "total_tokens": usage.get("total_tokens"),
        })
    return rows, None


def planning_stream(run_dir):
    """读取规划流式增量（``planning_stream.jsonl``）；缺失或半写时返回 ``None``。"""
    if not run_dir:
        return None
    path = Path(run_dir) / "planning_stream.jsonl"
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return None
    reasoning, content = [], []
    request, done, error = None, False, None
    for line in lines:
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(row, dict):
            continue
        kind = row.get("type")
        if kind == "start":
            request = row.get("request_number")
            reasoning, content = [], []
            done, error = False, None
        elif kind == "reasoning":
            reasoning.append(str(row.get("delta") or ""))
        elif kind == "content":
            content.append(str(row.get("delta") or ""))
        elif kind == "done":
            done = True
        elif kind == "error":
            done = True
            error = row.get("reason")
    if request is None:
        return None
    return {"request": request, "reasoning": "".join(reasoning),
            "content": "".join(content), "done": done, "error": error}


def _scan_summary(run_dir, key):
    """``feature_scan`` 的补扫摘要；缺失或半写时返回 ``None``。"""
    path = Path(run_dir) / "workflow" / "ops" / operation_id(key) / "scan" / "scan_result.json"
    data, _ = read_json_safe(path)
    if not isinstance(data, dict):
        return None
    errors = data.get("errors") if isinstance(data.get("errors"), list) else []
    return {
        "feature_id": data.get("feature_id"),
        "count": data.get("count"),
        "tiles": len(data.get("tiles") or []),
        "planned_tiles": len(data.get("planned_tiles") or []),
        "partial": data.get("partial"),
        "errors": errors,
        "pilot": data.get("pilot"),
        "stopped": data.get("stopped"),
    }


def _classification_summary(run_dir, key):
    """``classify_target`` 的判别结果；缺失或半写时返回 ``None``。"""
    path = (Path(run_dir) / "workflow" / "ops" / operation_id(key)
            / "classification" / "classification.json")
    data, _ = read_json_safe(path)
    if not isinstance(data, dict):
        return None
    source = data.get("confidence_source") or data.get("source")
    if isinstance(source, str) and ("/" in source or "\\" in source):
        source = "glm"
    topk = data.get("cnn_topk") if isinstance(data.get("cnn_topk"), list) else []
    return {
        "label": data.get("label"),
        "raw_label": data.get("raw_label"),
        "feature_id": data.get("feature_id"),
        "confidence": data.get("confidence"),
        "confidence_score": data.get("confidence_score"),
        "confidence_source": source,
        "reason": data.get("reason"),
        "reject": data.get("reject"),
        "crop_id": data.get("crop_id"),
        "crop_png": data.get("crop_png"),
        "topk": [{"feature_id": row.get("feature_id"), "prob": row.get("prob")}
                 for row in topk[:3] if isinstance(row, dict)],
    }


def _observation_summary(run_dir, key):
    """``inspect_crop`` 的视觉观察结果；缺失或半写时返回 ``None``。"""
    path = Path(run_dir) / "workflow" / "ops" / operation_id(key) / "visual_observation.json"
    data, _ = read_json_safe(path)
    if not isinstance(data, dict):
        return None
    finding = str(data.get("finding") or "").strip()
    if not finding:
        return None
    worker, _ = read_json_safe(Path(run_dir) / "workflow" / "ops" / operation_id(key) / "worker.json")
    worker = worker if isinstance(worker, dict) else {}
    return {
        "status": data.get("status"),
        "finding": finding,
        "location": str(data.get("location") or "").strip(),
        "readability": data.get("readability"),
        "crop_id": worker.get("crop_id"),
        "crop_png": worker.get("crop_png"),
    }


def _measure_operation(entries, entry):
    """自动测量条目指向所属分割操作：优先实例 ID，其次 ``seg:`` 目标前缀。"""
    target = str(entry.get("target_id") or "")
    instance = entry.get("instance_id")
    for key, candidate in entries.items():
        if not isinstance(candidate, dict) or candidate.get("tool") != "segment_instance":
            continue
        if instance and candidate.get("instance_id") == instance:
            return operation_id(key)
        if target.startswith("seg:") and str(candidate.get("target_id") or "") == target[4:]:
            return operation_id(key)
    return None


def images_for_tool(tool, images):
    """一次工具调用对应的图片。

    测量结果通常归 ``measure_instances``；没有测量工具条目时，自动测量结果
    归所属 ``segment_instance``，避免叠加图脱离步骤出现在时间线末尾。
    """
    operation = tool.get("operation") or operation_id(tool.get("key"))
    rows = [image for image in images
            if operation_id(image.get("operation")) == operation]
    name = tool.get("tool")
    if name == "measure_instances":
        return [image for image in rows if image.get("stage") == "测量结果"]
    if name == "segment_instance":
        if tool.get("measurement_owner") == "segment":
            return rows
        return [image for image in rows if image.get("stage") != "测量结果"]
    return rows


def tools(run_dir):
    """工具执行：``workflow/operations.json`` 的阶段终态，耗时取自时间线。

    ``operations`` 的 ``action_id`` 是选择哈希，时间线用的是语义动作键，两者通常
    不相等；按“同一工具且结束时间最接近”回退匹配，容差 1 秒。
    """
    operations, error = read_json_safe(Path(run_dir) / "workflow" / "operations.json")
    timeline, _ = read_json_safe(Path(run_dir) / "workflow" / "action_timeline.json")
    actions = {}
    by_tool = {}
    if isinstance(timeline, dict):
        for row in (timeline.get("actions") or {}).values():
            if not isinstance(row, dict):
                continue
            if row.get("action_id"):
                actions[row["action_id"]] = row
            # 运行中的条目只有 started_at、没有 ended_at，也要能按工具回退匹配。
            if row.get("tool") and isinstance(row.get("started_at"), (int, float)):
                by_tool.setdefault(row["tool"], []).append(row)
    entries = operations.get("entries") if isinstance(operations, dict) else None
    # 测量结果既可能来自 measure_instances，也可能是分割后的自动测量；先全部读取，
    # 再按操作归属，避免没有测量工具条目时结果掉到时间线末尾。
    measure_rows = measurements.collect(run_dir)
    measure_tool_ops = set()
    if isinstance(entries, dict):
        for entry in entries.values():
            if isinstance(entry, dict) and entry.get("tool") == "measure_instances":
                mapped = _measure_operation(entries, entry)
                if mapped:
                    measure_tool_ops.add(mapped)
    rows = []
    for index, (key, entry) in enumerate((entries or {}).items()):
        if not isinstance(entry, dict):
            continue
        tool_name = entry.get("tool")
        operation = (_measure_operation(entries, entry)
                     if tool_name == "measure_instances" else operation_id(key))
        if tool_name == "measure_instances":
            tool_measurements = [row for row in measure_rows
                                 if row.get("operation") == operation]
            measurement_owner = None
        elif tool_name == "segment_instance":
            own_rows = [row for row in measure_rows
                        if row.get("operation") == operation]
            owns = bool(own_rows) and operation not in measure_tool_ops
            tool_measurements = own_rows if owns else []
            measurement_owner = "segment" if owns else None
        else:
            tool_measurements = []
            measurement_owner = None
        ended = entry.get("ended_at")
        action = actions.get(entry.get("action_id"))
        if action is None and isinstance(ended, (int, float)):
            nearby = [row for row in by_tool.get(entry.get("tool"), [])
                      if isinstance(row.get("ended_at"), (int, float))
                      and abs(row["ended_at"] - ended) <= 1.0]
            if nearby:
                action = min(nearby, key=lambda row: abs(row["ended_at"] - ended))
        if action is None:
            # 尚未结束的条目：取同工具里最近一个已开始、未结束的动作。
            pending_rows = [row for row in by_tool.get(entry.get("tool"), [])
                            if row.get("ended_at") is None]
            if pending_rows:
                action = max(pending_rows, key=lambda row: row["started_at"])
        action = action or {}
        started = action.get("started_at")
        ended_value = action.get("ended_at") or ended
        elapsed = None
        if (isinstance(started, (int, float))
                and isinstance(ended_value, (int, float)) and ended_value >= started):
            elapsed = round(ended_value - started, 2)
        rows.append({
            "key": key,
            "index": index,
            "tool": entry.get("tool"),
            "action_id": entry.get("action_id"),
            "operation": operation,
            "status": entry.get("status"),
            "accepted": entry.get("accepted"),
            "evidence_version": entry.get("evidence_version"),
            "started_at": started,
            "ended_at": ended_value,
            "elapsed_seconds": elapsed,
            "scan": (_scan_summary(run_dir, key)
                     if entry.get("tool") == "feature_scan" else None),
            "classification": (_classification_summary(run_dir, key)
                               if entry.get("tool") in {"classify_target", "classify_crops_batch"}
                               else None),
            "observation": (_observation_summary(run_dir, key)
                            if entry.get("tool") == "inspect_crop" else None),
            "measurements": tool_measurements,
            "measurement_owner": measurement_owner,
        })
    rows.sort(key=lambda row: (
        row["started_at"] if isinstance(row["started_at"], (int, float)) else float("inf"),
        row["index"],
    ))
    return rows, error


def scan_images(run_dir, limit=_IMAGE_LIMIT, measurement_rows=None):
    """扫描 ``workflow/ops`` 下已生成的裁图、掩码与测量结果图。

    ``segmentation/masks/crops`` 与 ``auto_measure/delivery`` 中的图片分别是
    裁图与掩码的副本（与 ``crops``/``segmentation/igm`` 内容相同），不再重复展示；
    测量结果由 ``measurements`` 渲染成叠加图后追加。
    """
    ops_root = Path(run_dir) / "workflow" / "ops"
    if not ops_root.is_dir():
        return []
    if measurement_rows is None:
        measurement_rows = measurements.collect(run_dir)
    rows = []
    for operation in sorted((p for p in ops_root.iterdir() if p.is_dir()), key=lambda p: p.name):
        for pattern, stage in (
            ("detection/crops/*.png", "检测裁图"),
            ("crops/*.png", "裁图"),
            ("scan/crops/*.png", "补扫裁图"),
        ):
            for path in sorted(operation.glob(pattern)):
                if path.is_file():
                    rows.append(_image_row(path, stage, operation.name))
        for instance_dir in sorted(operation.glob("segmentation/igm/*")):
            if not instance_dir.is_dir():
                continue
            for filename, stage in (("mask.png", "分割掩码"), ("overlay.jpg", "分割叠加")):
                path = instance_dir / filename
                if path.is_file():
                    rows.append(_image_row(path, stage, operation.name, instance_dir.name))
        for row in measurement_rows:
            if row.get("operation") != operation.name:
                continue
            overlay = measurements.render_overlay(run_dir, row)
            if overlay is not None:
                rows.append(_image_row(overlay, "测量结果", operation.name,
                                       row.get("instance_label")))
    return rows[:limit]


def _image_row(path, stage, operation, instance=None):
    return {
        "key": str(path),
        "path": str(path),
        "name": path.name,
        "label": path.stem,
        "stage": stage,
        "operation": operation,
        "instance": instance,
    }


def operation_id(key):
    """``workflow/ops`` 目录名是 operations 键的前 16 位。"""
    return str(key or "")[:_OPERATION_ID_LENGTH]


def view_label(images):
    """从文件名或实例名提取视野标签；同组内不一致时不标注。"""
    labels = set()
    for image in images:
        for text in (image.get("name"), image.get("instance")):
            match = _VIEW_PATTERN.search(str(text or ""))
            if match:
                labels.add(match.group(1).lower().replace("-", "_"))
                break
    return labels.pop() if len(labels) == 1 else ""


def view_labels_by_operation(images):
    """``operation`` → 该操作涉及的视野标签集合。"""
    mapping = {}
    for image in images:
        label = view_label([image])
        if label:
            mapping.setdefault(operation_id(image.get("operation")), set()).add(label)
    return mapping


def group_images(images, tools, emitted=()):
    """按 ``(阶段, 操作)`` 聚合待展示图片。

    仍在 pending 的操作先不展示，避免同一次工具调用的图片被轮询拆成多组；
    有对应工具开始时间时按其排序，保持与工具步骤一致。
    """
    emitted = set(emitted)
    pending = {operation_id(row.get("key")) for row in tools if row.get("status") == "pending"}
    groups, order = {}, []
    for image in images:
        if image.get("key") in emitted:
            continue
        if operation_id(image.get("operation")) in pending:
            continue
        key = (image.get("stage"), image.get("operation"))
        if key not in groups:
            groups[key] = []
            order.append(key)
        groups[key].append(image)
    started = {operation_id(row.get("key")): row.get("started_at") for row in tools}
    position = {key: index for index, key in enumerate(order)}
    order.sort(key=lambda key: (
        started.get(key[1]) if isinstance(started.get(key[1]), (int, float)) else float("inf"),
        position[key],
    ))
    return [(key, groups[key]) for key in order]


def event_timeline(thoughts, tools):
    """按“规划思考 → 对应工具”排列事件，供界面把结果紧跟工具展示。

    工具条目带有 ``action_id``；thought 的 ``action_id`` 与
    ``physical_partner_ids`` 可精确匹配同一轮并发动作。没有匹配工具的
    thought 排在前一组动作结束之后；未匹配工具按开始时间穿插。
    """
    def start(tool):
        value = tool.get("started_at")
        return value if isinstance(value, (int, float)) else float("inf")

    def finish(tool):
        value = tool.get("ended_at")
        return value if isinstance(value, (int, float)) else start(tool)

    by_action = {}
    for tool in tools:
        action = tool.get("action_id")
        if action:
            by_action.setdefault(action, []).append(tool)

    events = []
    matched = set()
    previous = -float("inf")
    for thought in thoughts:
        actions = [thought.get("action_id")]
        actions.extend(thought.get("physical_partner_ids") or [])
        group = []
        for action in actions:
            if not action:
                continue
            for tool in by_action.get(action, []):
                if id(tool) in matched:
                    continue
                matched.add(id(tool))
                group.append(tool)
        group.sort(key=start)
        key = (max(previous + 1e-6, start(group[0]) - 1e-6) if group
               else previous + 1e-6)
        events.append({"kind": "thought", "key": key, "thought": thought})
        previous = key
        for tool in group:
            tool_key = max(previous + 1e-6, start(tool))
            events.append({"kind": "tool", "key": tool_key, "tool": tool})
            previous = max(tool_key, finish(tool)) + 1e-6
    for index, tool in enumerate(tools):
        if id(tool) in matched:
            continue
        events.append({"kind": "tool", "key": start(tool), "_order": index, "tool": tool})
    events.sort(key=lambda event: (event["key"], event.get("_order", 0)))
    return events


def load_report(case_root, run_dir=None):
    """汇总 ``output.json``、``final_assessment.json`` 与 ``report.md``。"""
    root = Path(case_root)
    run_dir = Path(run_dir) if run_dir else find_run_dir(root)
    if run_dir is None:
        return None
    output, output_error = read_json_safe(run_dir / "output.json")
    assessment, _ = read_json_safe(run_dir / "final_assessment.json")
    report_md, _ = read_text_safe(run_dir / "report.md")
    if not isinstance(output, dict) and report_md is None:
        return None
    output = output if isinstance(output, dict) else {}
    assessment = assessment if isinstance(assessment, dict) else {}
    top = output.get("top_candidate") if isinstance(output.get("top_candidate"), dict) else {}
    rows = []
    seen = set()
    if top.get("id"):
        rows.append(_report_row(top, role="首选", display=top.get("display") or top.get("id")))
        seen.add(top.get("id"))
    for alt in output.get("alternatives") or []:
        if isinstance(alt, dict) and alt.get("id") and alt["id"] not in seen:
            rows.append(_report_row(alt, role="备选", display=alt.get("display") or alt.get("id")))
            seen.add(alt["id"])
    for rank in output.get("fusion_ranking") or []:
        if isinstance(rank, dict) and rank.get("id") and rank["id"] not in seen:
            rows.append(_report_row({"id": rank["id"], "display": rank.get("display") or rank["id"],
                                     "fused_score": rank.get("score")}, role="在榜", display=rank.get("id")))
            seen.add(rank["id"])
    audit = output.get("audit") if isinstance(output.get("audit"), dict) else {}
    return {
        "available": bool(output) or report_md is not None,
        "status": output.get("status"),
        "top_candidate": {
            "id": top.get("id"),
            "display": top.get("display") or top.get("id"),
            "a_probability": top.get("a_probability"),
            "rule_score": top.get("rule_score"),
            "fused_score": top.get("fused_score", top.get("formal_score")),
            "support_count": top.get("support_count"),
            "raw_score": top.get("raw_score"),
            "provisional_score": top.get("provisional_score"),
        } if top else None,
        "rows": rows,
        "review_required": output.get("review_required"),
        "review_reasons": assessment.get("review_reasons") or output.get("review_reasons") or [],
        "rule_verdict": audit.get("rule_verdict"),
        "stop_reason": assessment.get("stop_reason") or output.get("stop_reason"),
        "termination": assessment.get("termination") if isinstance(assessment.get("termination"), dict) else {},
        "missing_required": output.get("missing_required") or [],
        "rule_score_version": output.get("rule_score_version"),
        "report_md": report_md,
        "output_error": output_error,
    }


def _report_row(source, role, display):
    def pick(key):
        value = source.get(key)
        return value if isinstance(value, (int, float)) else None

    return {
        "id": source.get("id"),
        "display": display,
        "role": role,
        "a_probability": pick("a_probability"),
        "rule_score": pick("rule_score"),
        "fused_score": pick("fused_score") if source.get("fused_score") is not None else pick("score"),
        "support_count": pick("support_count"),
    }


def build_view(case_root):
    """汇总一次渲染所需的只读数据；单文件失败只记入 ``errors``。"""
    root = Path(case_root)
    status, status_error = case_status(root)
    run_dir = find_run_dir(root)
    errors = []
    if status_error == "missing":
        errors.append("interface_status.json 尚未生成")
    elif status_error:
        errors.append(f"interface_status.json：{status_error}")

    candidates, thoughts_rows, tool_rows, images = [], [], [], []
    measurement_rows = []
    counters, evidence_digest, stop_reason = {}, None, None
    if run_dir is not None:
        candidates, error = a_candidates(run_dir)
        if error not in (None, "missing"):
            errors.append(f"a_prediction.json：{error}")
        thoughts_rows, error = thoughts(run_dir)
        if error not in (None, "missing"):
            errors.append(f"agent_trace.json：{error}")
        trace, _ = read_json_safe(run_dir / "agent_trace.json")
        if isinstance(trace, dict):
            counters = {
                "planning_requests": trace.get("planning_requests"),
                "observation_requests": trace.get("observation_requests"),
                "requests": trace.get("requests"),
                "steps": trace.get("steps"),
            }
            evidence_digest = trace.get("evidence_digest")
            stop_reason = trace.get("stop_reason")
        tool_rows, error = tools(run_dir)
        if error not in (None, "missing"):
            errors.append(f"operations.json：{error}")
        measurement_rows = measurements.collect(run_dir)
        images = scan_images(run_dir, measurement_rows=measurement_rows)

    report = load_report(root, run_dir)
    if report and report.get("output_error") not in (None, "missing"):
        errors.append(f"output.json：{report['output_error']}")
    return {
        "case": {"root": str(root), "name": root.name, **status},
        "run_dir": str(run_dir) if run_dir else None,
        "candidates": candidates,
        "thoughts": thoughts_rows,
        "tools": tool_rows,
        "images": images,
        "measurements": measurement_rows,
        "report": report,
        "counters": counters,
        "evidence_digest": evidence_digest,
        "stop_reason": stop_reason or ((report or {}).get("stop_reason")),
        "errors": errors,
    }


def current_activity(view, now=None):
    """取当前未结束的工具动作，返回 ``(tool, 已运行秒数)``；没有则 ``None``。

    只读账本，不推断模型是否在思考；没有 pending 条目时由调用方显示“等待规划”。
    """
    rows = (view or {}).get("tools") or []
    pending = [row for row in rows
               if row.get("status") == "pending"
               and isinstance(row.get("started_at"), (int, float))]
    if not pending:
        return None
    row = max(pending, key=lambda item: item["started_at"])
    current = time.time() if now is None else now
    return row.get("tool") or "未知", max(0.0, current - row["started_at"])


def list_completed_cases(output_root, limit=10):
    """列出输出根下已完成（存在 ``runs/*/report.md``）的历史运行。"""
    root = Path(output_root)
    if not root.is_dir():
        return []
    rows = []
    for item in root.iterdir():
        if not item.is_dir() or item.name.startswith("_") or item.name.startswith("."):
            continue
        try:
            has_report = any(item.glob("runs/*/report.md"))
            mtime = item.stat().st_mtime
        except OSError:
            continue
        if has_report:
            rows.append({"name": item.name, "path": str(item), "modified": mtime})
    rows.sort(key=lambda row: row["modified"], reverse=True)
    return rows[:limit]
