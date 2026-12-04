"""无框架依赖的 Markdown 渲染，便于单元测试与复用。

Chainlit 只负责把这里的文本放进消息或 Step；口径提示与后端文档保持一致，
不把融合分表述为准确率。
"""
from __future__ import annotations

STATUS_LABELS = {
    "confirmed": "confirmed（确认到单一药材）",
    "probable": "probable（倾向单一药材）",
    "group_level": "group_level（结论到药材组）",
    "tentative": "tentative（暂定，需复核）",
    "undetermined": "undetermined（未能交付首选，需复核）",
}

RUN_STAGE_LABELS = {
    "copying": "复制原图",
    "doctor": "环境预检",
    "pipeline": "鉴别执行",
    "done": "已完成",
    "prepared": "预检完成",
}

# 报告 missing_required 中的状态码；未收录的码保持原样，避免臆造解释。
MISSING_STATE_LABELS = {
    "NOT_DETECTED": "未检出",
    "NOT_FOUND": "未见",
    "UNVERIFIED": "待核验",
    "PENDING": "待核验",
    "MORPHOLOGY_UNVERIFIED": "形态待核验",
    "UNKNOWN": "未知",
}


def fmt(value, digits=4):
    if value is None:
        return "—"
    if isinstance(value, (int, float)):
        if digits == 0:
            return str(int(value))
        return f"{value:.{digits}f}"
    return str(value)


def status_label(status):
    if status is None:
        return "未知"
    return STATUS_LABELS.get(status, str(status))


def intro_markdown():
    return (
        "### 中药材显微图像鉴别\n\n"
        "上传**同一样品**的一张或多张显微图，系统按样品创建独立 case，先做环境检查，"
        "再执行 ReAct 调查。界面会依次展示：A 三模型候选提名、规划思考、工具执行、"
        "推理中间图片（裁图/分割掩码/测量结果图）与最终判别报告。\n\n"
        "- 上传顺序即视野顺序；图片内容不能重复。\n"
        "- 任务运行中可点击输入框右侧的停止按钮取消。\n"
        "- 左侧“历史会话”保存每次对话，可随时打开已结束或进行中的会话。"
    )


def manifest_markdown(rows, upload_dir):
    lines = ["### 已接收图像", "", "| 序号 | 视图 | 原文件名 | SHA256（前 12 位） |", "| --- | --- | --- | --- |"]
    for row in rows:
        lines.append(f"| {row['index']} | `{row['view']}` | {row['name']} | `{row['sha256'][:12]}` |")
    lines += ["", f"源目录：`{upload_dir}`"]
    return "\n".join(lines)


def candidates_markdown(rows):
    if not rows:
        return "尚无 A 候选提名结果。"
    lines = ["| 排名 | 标签 | 平均概率 | 参与视野数 |", "| --- | --- | --- | --- |"]
    for index, row in enumerate(rows, 1):
        lines.append(f"| {index} | {row.get('label')} | {fmt(row.get('probability'))} | {row.get('views', 1)} |")
    lines += ["", "> 同一视野内先按标签平均三模型概率，再跨视野等权平均。"]
    return "\n".join(lines)


def thought_text(thought):
    """思考正文；优先展示模型隐藏思考，候选审查改写时保留原始说明。"""
    text = thought.get("text") or "（本轮无文本）"
    label = ("采用说明（候选审查）" if thought.get("summary_source") == "candidate_audit"
             else "决策说明")
    reasoning = str(thought.get("reasoning") or "").strip()
    if reasoning:
        return "\n\n".join(["**模型思考**", reasoning, f"**{label}**", text])
    proposed = str(thought.get("proposed_text") or "").strip()
    if proposed and proposed != text:
        return "\n\n".join(["**模型原始说明**", proposed, f"**{label}**", text])
    return text


def thought_meta(thought):
    meta = []
    if thought.get("tool"):
        meta.append(f"动作：{thought['tool']}")
    if thought.get("execution_kind"):
        meta.append(f"选择：{thought['execution_kind']}")
    if thought.get("decision_source"):
        meta.append(f"来源：{thought['decision_source']}")
    if thought.get("stop_advisory"):
        meta.append(f"停止建议：{thought['stop_advisory']}")
    if thought.get("total_tokens") is not None:
        meta.append(f"tokens：{thought['total_tokens']}")
    return " · ".join(meta)


def thought_markdown(thought):
    parts = [thought_text(thought)]
    meta = thought_meta(thought)
    if meta:
        parts.append("---")
        parts.append(meta)
    return "\n\n".join(parts)


def tool_markdown(tool):
    accepted = tool.get("accepted")
    accepted_text = "已接纳" if accepted else ("未接纳" if accepted is False else "未标记")
    lines = [f"- 状态：{tool.get('status') or '未知'}（{accepted_text}）"]
    if tool.get("elapsed_seconds") is not None:
        lines.append(f"- 耗时：{tool['elapsed_seconds']} 秒")
    if tool.get("evidence_version"):
        lines.append(f"- 证据版本：`{str(tool['evidence_version'])[:12]}`")
    classification = tool.get("classification")
    if isinstance(classification, dict):
        label = classification.get("label") or classification.get("feature_id") or "未知"
        raw = classification.get("raw_label")
        lines.append(f"- 判别：{label}" + (f"（`{raw}`）" if raw else ""))
        detail = []
        if classification.get("confidence"):
            detail.append(str(classification["confidence"]))
        if isinstance(classification.get("confidence_score"), (int, float)):
            detail.append(f"{classification['confidence_score']:.2f}")
        if classification.get("confidence_source") in ("cnn", "glm"):
            detail.append(f"来源 {classification['confidence_source']}")
        if detail:
            lines.append("- 置信度：" + " / ".join(detail))
        if classification.get("reject"):
            lines.append(f"- 复核意见：{classification['reject']}")
        elif classification.get("reason"):
            lines.append(f"- 说明：{classification['reason']}")
        topk = classification.get("topk") or []
        others = [f"{row.get('feature_id')} {row['prob']:.3f}" for row in topk[1:]
                  if isinstance(row.get("prob"), (int, float))]
        if others:
            lines.append("- 次优：" + "；".join(others))
        if classification.get("crop_id"):
            lines.append(f"- 裁图：`{classification['crop_id']}`")
    observation = tool.get("observation")
    if isinstance(observation, dict):
        lines += ["", "**观察结论**", f"> {observation.get('finding')}"]
        meta = []
        if observation.get("readability"):
            meta.append(f"可读性：{observation['readability']}")
        if observation.get("location"):
            meta.append(f"位置：{observation['location']}")
        if meta:
            lines += ["", " · ".join(meta)]
    scan = tool.get("scan")
    if isinstance(scan, dict):
        lines.append(f"- 补扫特征：`{scan.get('feature_id') or '未知'}`")
        lines.append(f"- 扫描分块：{scan.get('tiles') or 0}/{scan.get('planned_tiles') or 0} 块")
        count = scan.get("count")
        lines.append(f"- 找到候选：{count if count is not None else '—'} 个")
        if scan.get("partial"):
            lines.append("- 部分完成：是")
        if scan.get("stopped"):
            lines.append(f"- 停止原因：{scan['stopped']}")
        errors = scan.get("errors") or []
        if errors:
            details = "；".join(f"tile {row.get('tile')}: {row.get('error')}" for row in errors[:3])
            suffix = f"；另 {len(errors) - 3} 项" if len(errors) > 3 else ""
            lines.append(f"- 分块错误：{len(errors)} 项（{details}{suffix}）")
        lines += ["", "> 补扫为空或部分失败不等同于标本中不存在该特征。"]
    return "\n".join(lines)


def image_caption(image):
    suffix = f" · {image['instance']}" if image.get("instance") else ""
    return f"{image.get('stage') or '图片'} · `{image.get('name')}`{suffix}"


DIMENSION_LABELS = {
    "feret_max_um": "最大 Feret 直径",
    "feret_min_um": "最小 Feret 直径",
    "eq_diameter_um": "等效圆直径",
    "skeleton_len_um": "骨架长度",
    "mean_width_um": "平均宽度",
}


def measurements_markdown(rows):
    """逐实例测量结果；数据源为后端 ``result_measurements.jsonl``。"""
    if not rows:
        return ""
    lines = ["### 测量结果"]
    for row in rows:
        dimension = row.get("primary_dimension")
        label = DIMENSION_LABELS.get(dimension, dimension or "主尺寸")
        lines += [
            "",
            f"**{row.get('feature') or '未知特征'} · {row.get('instance_label') or '—'}**",
        ]
        if row.get("primary_value_um") is not None:
            lines.append(f"- 主尺寸：{fmt(row['primary_value_um'], 1)} μm（{label}）")
        lines.append(
            f"- Feret 长/短：{fmt(row.get('feret_max_um'), 1)} / {fmt(row.get('feret_min_um'), 1)} μm"
            f" ｜ 面积：{fmt(row.get('area_um2'), 1)} μm²"
            f" ｜ 周长：{fmt(row.get('perimeter_um'), 1)} μm"
        )
        lines.append(
            f"- 骨架长：{fmt(row.get('skeleton_len_um'), 1)} μm"
            f" ｜ 圆度：{fmt(row.get('circularity'), 2)}"
        )
        calibration = ("未标定" if (row.get("px_per_um") is None
                                    or row.get("calibration_status") not in (None, "ok"))
                       else f"{fmt(row.get('px_per_um'), 2)} μm/px（{row.get('calibration_status') or 'ok'}）")
        lines.append(f"- 标定：{calibration}")
    lines += ["", "> 数值取自后端 `result_measurements.jsonl`；叠加图按同一掩码与 Feret 端点"
                  "在前端渲染，仅用于展示，不改写 case 证据。"]
    return "\n".join(lines)


def status_markdown(view, elapsed_seconds, running):
    view = view or {}
    case = view.get("case") or {}
    counters = view.get("counters") or {}
    status = case.get("status")
    if status is None:
        status_text = "运行中（等待 case 目录）" if running else "未知"
    else:
        status_text = str(status)
    stage = case.get("stage")
    if stage:
        status_text += f"（{RUN_STAGE_LABELS.get(stage, stage)}）"
    lines = [f"**任务状态**：{status_text} ｜ 已运行 {int(elapsed_seconds)} 秒"]
    meta = []
    if case.get("subject"):
        meta.append(f"样品 {case['subject']}")
    if case.get("purpose"):
        meta.append(str(case["purpose"]))
    if case.get("view_count"):
        meta.append(f"{case['view_count']} 张视野")
    if meta:
        lines.append(" · ".join(meta))
    parts = []
    if counters.get("planning_requests") is not None:
        parts.append(f"规划 {counters['planning_requests']} 次")
    if view.get("tools"):
        parts.append(f"工具 {len(view['tools'])} 次")
    if counters.get("observation_requests") is not None:
        parts.append(f"观察 {counters['observation_requests']} 次")
    if parts:
        lines.append(" · ".join(parts))
    if view.get("evidence_digest"):
        lines.append(f"当前证据版本：`{str(view['evidence_digest'])[:12]}`")
    if case.get("error_code"):
        lines.append(f"错误码：`{case['error_code']}`")
    if view.get("errors"):
        lines.append("解析提示：" + "；".join(str(item) for item in view["errors"][:3]))
    return "\n\n".join(lines)


def doctor_markdown(doctor):
    if not isinstance(doctor, dict):
        return "**预检结果**：报告不可用。"
    checks = [row for row in (doctor.get("checks") or []) if isinstance(row, dict)]
    failed = [row for row in checks if not row.get("ok")]
    lines = [f"**预检结果**：{'通过' if doctor.get('ready') else '未通过'}"
             f"（{len(checks)} 项检查，{len(failed)} 项失败）"]
    for row in failed[:8]:
        lines.append(f"- {row.get('name')}：{row.get('detail')}")
    if doctor.get("note"):
        lines.append(f"> {doctor['note']}")
    return "\n".join(lines)


def _missing_required_text(item):
    """把缺失判据条目格式化成可读文本；兼容字符串和字典两种历史写法。"""
    if not isinstance(item, dict):
        return str(item)
    feature = item.get("feature_id") or item.get("id") or "未知特征"
    state = item.get("state") or item.get("status")
    if not state:
        return str(feature)
    state = str(state)
    label = MISSING_STATE_LABELS.get(state)
    return f"{feature}：{label}（{state}）" if label else f"{feature}：{state}"


def report_markdown(view):
    report = (view or {}).get("report")
    if not isinstance(report, dict) or not report.get("available"):
        return "### 判别报告\n\n尚未生成判别报告。"
    lines = ["### 判别报告", ""]
    top = report.get("top_candidate") or {}
    lines.append(f"**交付状态**：{status_label(report.get('status'))}")
    if top.get("id"):
        lines.append(f"**首选候选**：{top.get('display') or top['id']}")
    if report.get("rule_verdict"):
        lines.append(f"**规则裁决**：{report['rule_verdict']}")
    if report.get("stop_reason"):
        lines.append(f"**停止原因**：{report['stop_reason']}")
    if report.get("rule_score_version"):
        lines.append(f"**计分版本**：`{report['rule_score_version']}`")
    if report.get("review_required"):
        reasons = "、".join(str(item) for item in (report.get("review_reasons") or [])) or "未列明"
        lines.append(f"**需要复核**：是（{reasons}）")
    else:
        lines.append("**需要复核**：否")
    if report.get("missing_required"):
        lines.append("**缺失必需判据**：" + "、".join(
            _missing_required_text(item) for item in report["missing_required"]))
    rows = report.get("rows") or []
    if rows:
        lines += ["", "| 候选 | 角色 | A 先验 | B 规则分 | 融合分 | 支持特征数 |",
                  "| --- | --- | --- | --- | --- | --- |"]
        for row in rows:
            lines.append(
                f"| {row.get('display') or row.get('id') or '—'} | {row.get('role') or '—'} "
                f"| {fmt(row.get('a_probability'))} | {fmt(row.get('rule_score'))} "
                f"| {fmt(row.get('fused_score'))} | {fmt(row.get('support_count'), 0)} |")
    lines += ["", "> 分数口径：`rule_score` 为正式证据分，`fused_score = A 权重×A + B 权重×B`，"
                  "不是校准正确率；交付仍需结合复核标记阅读。"]
    narrative = report.get("report_md")
    if narrative:
        lines += ["", "---", "", narrative.strip()]
    return "\n".join(lines)
