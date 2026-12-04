# -*- coding: utf-8 -*-
"""前端解析层与清单生成的离线回归。

不依赖 Chainlit，也不调用后端模型：用临时目录构造最小 case 产物，验证
半写容忍、阶段事件汇总、报告映射与上传清单格式。
"""
import importlib.util
import json
import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from frontend import artifacts, inputs, measurements, presentation
from frontend.runner import BackendRunner, bootstrap_code, parse_cli_payload

_HAS_IMAGE_LIBS = all(importlib.util.find_spec(name) is not None for name in ("PIL", "cv2"))


def _write(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(payload, str):
        path.write_text(payload, encoding="utf-8")
    else:
        path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


def _build_case(root):
    """构造一份最小但完整的 case 目录，字段名与真实产物一致。"""
    root = Path(root)
    _write(root / "interface_status.json", {
        "schema": "multi-view-interface/v1", "dry_run": False, "kind": "实测",
        "subject": "S01", "purpose": "测试", "view_count": 2,
        "started_at": "2026-11-22T23:03:05+08:00", "stage": "done", "status": "completed",
    })
    run = root / "runs" / "fusion_unittest"
    _write(run / "a_prediction.json", {
        "status": "ok",
        "ranking": [],
        "view_predictions": [
            {"ranking": [{"label": "白芍", "probability": 0.9}, {"label": "苍术", "probability": 0.1}]},
            {"ranking": [{"label": "白芍", "probability": 0.7}, {"label": "苍术", "probability": 0.3}]},
        ],
    })
    _write(run / "agent_trace.json", {
        "events": [
            {"phase": "planning_menu"},
            {"phase": "thought", "decision_summary": "先做初检，再决定分割对象",
             "reasoning_content": "先核对初检回执是否完整。",
             "proposed_decision_summary": "模型原始说明：先看初检结果。",
             "decision_summary_source": "candidate_audit",
             "tool": "detect_fov_initial", "action_id": "a1", "decision_source": "model",
             "physical_partner_ids": ["a2"],
             "execution_choice": {"kind": "action"},
             "stop_advisory": {"recommend": "continue"}, "usage": {"total_tokens": 1000}},
        ],
        "planning_requests": 1, "observation_requests": 0, "steps": 1,
        "evidence_digest": "abcdef0123456789", "stop_reason": "planner_request_review",
    })
    _write(run / "workflow" / "operations.json", {"entries": {
        # operations 记录的是选择哈希，时间线用语义动作键；两者不相等是真实情况。
        "op1": {"action_id": "a1", "tool": "detect_fov_initial", "status": "done",
                "accepted": True, "evidence_version": "v1", "ended_at": 100.0},
    }})
    _write(run / "workflow" / "action_timeline.json", {"actions": {
        "detect_fov_initial|img_1": {"action_id": "detect_fov_initial|img_1",
                                     "tool": "detect_fov_initial",
                                     "started_at": 90.0, "ended_at": 100.01},
    }})
    (run / "workflow" / "ops" / "op1" / "detection" / "crops").mkdir(parents=True)
    (run / "workflow" / "ops" / "op1" / "detection" / "crops" / "cluster_crystal_view_01_01.png").write_bytes(b"png")
    (run / "workflow" / "ops" / "op1" / "segmentation" / "igm" / "inst01").mkdir(parents=True)
    (run / "workflow" / "ops" / "op1" / "segmentation" / "igm" / "inst01" / "mask.png").write_bytes(b"png")
    _write(run / "output.json", {
        "schema": "diagnosis-output/v2", "rule_score_version": "b-rule/4",
        "status": "tentative",
        "top_candidate": {"id": "白芍", "display": "白芍", "a_probability": 0.8,
                          "rule_score": 0.8, "fused_score": 0.8, "support_count": 1},
        "alternatives": [{"id": "G1", "display": "赤芍 / 牡丹皮",
                          "rule_score": 0.48, "fused_score": 0.24}],
        "fusion_ranking": [{"id": "白芍", "score": 0.8}, {"id": "G1", "score": 0.24}],
        "review_required": True, "missing_required": [],
        "audit": {"rule_verdict": "confirmed"},
    })
    _write(run / "final_assessment.json", {
        "stop_reason": "planner_request_review",
        "termination": {"route": "planner_request_review"},
        "review_reasons": ["FORMAL_REQUIRES_REVIEW", "INSUFFICIENT_FEATURE_TYPES"],
    })
    _write(run / "report.md", "# 报告\n\n- 裁决：confirmed\n")
    return root, run


class ManifestTest(unittest.TestCase):
    def test_stage_uploads_renames_and_hashes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            first = root / "a.png"
            first.write_bytes(b"alpha")
            second = root / "b.jpg"
            second.write_bytes(b"beta")
            rows = inputs.stage_uploads([("a.png", first), ("b.jpg", second)], root / "in")
            self.assertEqual([row["view"] for row in rows], ["view_01.png", "view_02.jpg"])
            self.assertIsNone(rows[0]["preview"])
            proof = json.loads((root / "in" / "input_proof.json").read_text(encoding="utf-8"))
            self.assertEqual([row["view"] for row in proof["views"]], ["view_01.png", "view_02.jpg"])
            self.assertEqual(proof["views"][0]["sha256"], inputs.file_hash(first))
            self.assertTrue((root / "in" / "view_01.png").is_file())

    @unittest.skipUnless(importlib.util.find_spec("PIL") is not None, "需要 Pillow 生成 TIFF 预览")
    def test_stage_uploads_generates_tiff_preview(self):
        from PIL import Image

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "a.tif"
            Image.new("RGB", (80, 60), (180, 120, 60)).save(source)
            rows = inputs.stage_uploads([("a.tif", source)], root / "in")
            self.assertEqual(rows[0]["view"], "view_01.tif")
            self.assertTrue(rows[0]["preview"].endswith("_preview.png"))
            self.assertTrue(Path(rows[0]["preview"]).is_file())
            with Image.open(rows[0]["preview"]) as image:
                self.assertEqual(image.format, "PNG")
                self.assertEqual(image.size, (80, 60))
            proof = json.loads((root / "in" / "input_proof.json").read_text(encoding="utf-8"))
            self.assertEqual(proof["views"][0]["view"], "view_01.tif")

    def test_duplicate_content_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            first = root / "a.png"
            first.write_bytes(b"same")
            second = root / "b.png"
            second.write_bytes(b"same")
            with self.assertRaises(inputs.InputError):
                inputs.stage_uploads([("a.png", first), ("b.png", second)], root / "in")

    def test_validate_selection_and_tag(self):
        self.assertEqual(inputs.validate_selection([]), ["至少需要 1 张图片"])
        self.assertTrue(inputs.validate_selection(["a.txt"]))
        self.assertFalse(inputs.validate_selection(["a.PNG", "b.jpeg"]))
        self.assertIsNone(inputs.validate_tag("测试对象", "S03"))
        self.assertIsNone(inputs.validate_tag("测试对象", "白芍-01"))
        self.assertIsNotNone(inputs.validate_tag("测试对象", "含 空格"))
        self.assertIsNotNone(inputs.validate_tag("测试对象", "x" * 17))

    def test_normalize_tag_tolerates_prompt_text(self):
        self.assertEqual(inputs.normalize_tag("样品代号 S05"), "S05")
        self.assertEqual(inputs.normalize_tag("样品代号：S05"), "S05")
        self.assertEqual(inputs.normalize_tag("测试对象S05"), "S05")
        self.assertEqual(inputs.normalize_tag("  白芍-01。 "), "白芍-01")
        self.assertEqual(inputs.normalize_tag("目的：显微鉴别"), "显微鉴别")
        self.assertEqual(inputs.normalize_tag("样品A"), "样品A")
        self.assertIsNone(inputs.validate_tag("测试对象", "样品代号 S07"))


class BuildViewTest(unittest.TestCase):
    def test_view_aggregates_stages(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, run = _build_case(tmp)
            view = artifacts.build_view(root)
            self.assertEqual(view["case"]["status"], "completed")
            self.assertEqual(view["candidates"][0]["label"], "白芍")
            self.assertAlmostEqual(view["candidates"][0]["probability"], 0.8, places=6)
            self.assertEqual(len(view["thoughts"]), 1)
            self.assertIn("先做初检", view["thoughts"][0]["text"])
            self.assertEqual(view["thoughts"][0]["reasoning"], "先核对初检回执是否完整。")
            self.assertEqual(view["thoughts"][0]["proposed_text"], "模型原始说明：先看初检结果。")
            self.assertEqual(view["thoughts"][0]["summary_source"], "candidate_audit")
            self.assertEqual(view["thoughts"][0]["physical_partner_ids"], ["a2"])
            thought_markdown = presentation.thought_markdown(view["thoughts"][0])
            self.assertIn("模型思考", thought_markdown)
            self.assertIn("先核对初检回执是否完整。", thought_markdown)
            self.assertIn("采用说明（候选审查）", thought_markdown)
            self.assertIn("动作：detect_fov_initial", thought_markdown)
            fallback = presentation.thought_text({
                "text": "采用说明", "proposed_text": "模型原始说明",
                "summary_source": "candidate_audit"})
            self.assertIn("模型原始说明", fallback)
            self.assertEqual(view["tools"][0]["tool"], "detect_fov_initial")
            self.assertEqual(view["tools"][0]["action_id"], "a1")
            self.assertEqual(view["tools"][0]["elapsed_seconds"], 10.01)
            self.assertEqual(len(view["images"]), 2)
            stages = {image["stage"] for image in view["images"]}
            self.assertEqual(stages, {"检测裁图", "分割掩码"})
            self.assertEqual(view["run_dir"], str(run.resolve()))
            self.assertEqual(view["stop_reason"], "planner_request_review")
            self.assertEqual(view["counters"]["planning_requests"], 1)

    def test_report_mapping(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, _ = _build_case(tmp)
            report = artifacts.build_view(root)["report"]
            self.assertTrue(report["available"])
            self.assertEqual(report["status"], "tentative")
            self.assertEqual(report["top_candidate"]["display"], "白芍")
            self.assertEqual([row["id"] for row in report["rows"]], ["白芍", "G1"])
            self.assertTrue(report["review_required"])
            self.assertIn("FORMAL_REQUIRES_REVIEW", report["review_reasons"])
            self.assertEqual(report["rule_verdict"], "confirmed")
            self.assertIn("# 报告", report["report_md"])

    def test_half_written_json_is_tolerated(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, run = _build_case(tmp)
            (run / "agent_trace.json").write_text('{"events": [', encoding="utf-8")
            view = artifacts.build_view(root)
            self.assertEqual(view["thoughts"], [])
            self.assertTrue(any("agent_trace.json" in item for item in view["errors"]))
            self.assertTrue(view["report"]["available"])

    def test_resolve_case_root(self):
        case = Path("/tmp/运行结果/实测S01_11月22日23时03分05秒")
        self.assertEqual(artifacts.resolve_case_root(case / "runs" / "fusion_ab"), case)
        self.assertEqual(artifacts.resolve_case_root(case), case)

    def test_find_case_dir_filters_by_time(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            case = root / "实测S01_11月22日23时03分05秒"
            case.mkdir()
            os.utime(case, (time.time(), time.time()))
            self.assertEqual(artifacts.find_case_dir(root, "实测", "S01"), case)
            self.assertIsNone(artifacts.find_case_dir(root, "模拟", "S01"))
            self.assertIsNone(artifacts.find_case_dir(root, "实测", "S01", since=time.time() + 100))


@unittest.skipUnless(_HAS_IMAGE_LIBS, "需要 Pillow 与 OpenCV 生成/渲染测量展示图")
class MeasurementViewTest(unittest.TestCase):
    """测量结果：交付目录不再当作“测量交付”图，改渲染带 Feret 标注的结果图。"""

    def _add_measurement(self, run):
        from PIL import Image, ImageDraw

        operation = run / "workflow" / "ops" / "op1"
        delivery = operation / "auto_measure" / "delivery"
        crops = delivery / "crops"
        crops.mkdir(parents=True, exist_ok=True)
        crop = Image.new("RGB", (96, 64), (200, 210, 180))
        ImageDraw.Draw(crop).ellipse((28, 12, 68, 52), fill=(240, 230, 120))
        crop.save(crops / "cluster_crystal_view_01_01.png")
        mask = Image.new("L", (96, 64), 0)
        ImageDraw.Draw(mask).ellipse((28, 12, 68, 52), fill=255)
        mask.save(delivery / "view_01__cluster_crystal__inst42.png")
        (delivery / "view_01__measure_manifest.csv").write_text(
            "instance_id,inst_mask,crop_id,feature_id\n"
            "42,view_01__cluster_crystal__inst42.png,cluster_crystal_view_01_01,cluster_crystal\n",
            encoding="utf-8")
        measurement = operation / "auto_measure" / "measurement"
        measurement.mkdir(parents=True, exist_ok=True)
        (measurement / "result_measurements.jsonl").write_text(json.dumps({
            "image_stem": "view_01", "instance_id": 42, "feature": "cluster_crystal",
            "calibration_px_per_um": 10.0, "calibration_status": "ok",
            "primary_dimension": "feret_max_um", "primary_value_um": 40.0,
            "feret_max_um": 40.0, "feret_min_um": 20.0, "area_um2": 628.3,
            "perimeter_um": 94.2, "skeleton_len_um": 38.0, "mean_width_um": 20.0,
            "circularity": 0.89, "solidity": 0.95,
            "feret_p1_px": [48, 14], "feret_p2_px": [48, 50],
        }, ensure_ascii=False) + "\n", encoding="utf-8")
        # 交付副本中的裁图与掩码属于重复文件，不应再单独展示。
        copied = operation / "segmentation" / "masks" / "crops"
        copied.mkdir(parents=True, exist_ok=True)
        (copied / "cluster_crystal_view_01_01.png").write_bytes(
            (crops / "cluster_crystal_view_01_01.png").read_bytes())

    def test_measurement_overlay_and_table(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, run = _build_case(tmp)
            self._add_measurement(run)
            with mock.patch.object(measurements, "OVERLAY_ROOT", Path(tmp) / "overlays"):
                view = artifacts.build_view(root)
                stages = [image["stage"] for image in view["images"]]
                self.assertNotIn("掩码裁图", stages)
                self.assertNotIn("测量交付", stages)
                self.assertNotIn("测量掩码", stages)
                self.assertIn("测量结果", stages)
                overlay = next(image for image in view["images"] if image["stage"] == "测量结果")
                self.assertTrue(Path(overlay["path"]).is_file())
                self.assertEqual(overlay["instance"], "cluster_crystal_view_01_01")
            rows = view["measurements"]
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["instance_label"], "cluster_crystal_view_01_01")
            self.assertAlmostEqual(rows[0]["feret_max_um"], 40.0)
            text = presentation.measurements_markdown(rows)
            self.assertIn("cluster_crystal", text)
            self.assertIn("40.0", text)
            self.assertIn("result_measurements.jsonl", text)


class GroupImagesTest(unittest.TestCase):
    def test_group_images_by_operation_and_skip_pending(self):
        def image(stage, operation, name, instance=None):
            return {"key": f"{operation}/{name}", "stage": stage, "operation": operation,
                    "name": name, "instance": instance}

        key1 = "e93b78ce8e4752d6" + "0" * 48
        key2 = "baa9e09413cb0fa8" + "0" * 48
        key3 = "42ffb9a554b75dd7" + "0" * 48
        images = [
            image("检测裁图", "42ffb9a554b75dd7", "fiber_view_03_01.png"),
            image("检测裁图", "baa9e09413cb0fa8", "fiber_view_02_01.png"),
            image("检测裁图", "e93b78ce8e4752d6", "fiber_view_01_01.png"),
            image("检测裁图", "e93b78ce8e4752d6", "fiber_view_01_02.png"),
        ]
        tools = [
            {"key": key3, "status": "pending", "started_at": 1.0},
            {"key": key1, "status": "done", "started_at": 2.0},
            {"key": key2, "status": "done", "started_at": 3.0},
        ]
        groups = artifacts.group_images(images, tools)
        self.assertEqual([(stage, len(rows)) for (stage, _), rows in groups],
                         [("检测裁图", 2), ("检测裁图", 1)])
        self.assertEqual([artifacts.view_label(rows) for _, rows in groups],
                         ["view_01", "view_02"])
        labels = artifacts.view_labels_by_operation(images)
        self.assertEqual(labels["42ffb9a554b75dd7"], {"view_03"})
        self.assertEqual(artifacts.operation_id(key1), "e93b78ce8e4752d6")
        remaining = artifacts.group_images(images, tools,
                                           {"e93b78ce8e4752d6/fiber_view_01_01.png"})
        self.assertEqual([len(rows) for _, rows in remaining], [1, 1])


class FeatureScanTest(unittest.TestCase):
    def test_scan_summary_and_crops(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, run = _build_case(tmp)
            key = "0123456789abcdef" + "0" * 48
            _write(run / "workflow" / "operations.json", {"entries": {
                "op1": {"action_id": "a1", "tool": "detect_fov_initial", "status": "done",
                        "accepted": True, "evidence_version": "v1", "ended_at": 100.0},
                "0123456789abcdef": {"action_id": "a2", "tool": "feature_scan",
                                     "status": "done", "accepted": True,
                                     "evidence_version": "v2", "ended_at": 120.0},
            }})
            scan = run / "workflow" / "ops" / "0123456789abcdef" / "scan"
            (scan / "crops").mkdir(parents=True)
            (scan / "crops" / "needle_crystal_view_01_glm1_01.png").write_bytes(b"png")
            _write(scan / "scan_result.json", {
                "feature_id": "needle_crystal", "count": 1,
                "tiles": [[0, 0, 10, 10]], "planned_tiles": [[0, 0, 10, 10]],
                "partial": True, "errors": [{"tile": 0, "error": "预算错误"}],
            })
            view = artifacts.build_view(root)
            tool = next(row for row in view["tools"] if row["tool"] == "feature_scan")
            self.assertEqual(tool["scan"]["count"], 1)
            self.assertEqual(tool["scan"]["tiles"], 1)
            self.assertTrue(tool["scan"]["partial"])
            self.assertTrue(any(image["stage"] == "补扫裁图" for image in view["images"]))
            text = presentation.tool_markdown(tool)
            self.assertIn("补扫特征：`needle_crystal`", text)
            self.assertIn("找到候选：1 个", text)
            self.assertIn("分块错误：1 项", text)
            self.assertIn("不等同于标本中不存在", text)


class ToolResultTest(unittest.TestCase):
    def test_classification_and_observation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, run = _build_case(tmp)
            _write(run / "workflow" / "operations.json", {"entries": {
                "1111111111111111": {"action_id": "c1", "tool": "classify_target",
                                     "status": "done", "accepted": True,
                                     "evidence_version": "e1", "ended_at": 130.0},
                "2222222222222222": {"action_id": "i1", "tool": "inspect_crop",
                                     "status": "done", "accepted": True,
                                     "evidence_version": "e2", "ended_at": 140.0},
            }})
            _write(run / "workflow" / "ops" / "1111111111111111" / "classification"
                   / "classification.json", {
                       "label": "纤维", "raw_label": "11_fiber", "feature_id": "fiber",
                       "confidence": "high", "confidence_score": 0.83,
                       "confidence_source": "cnn", "reason": "CNN 高置信初判",
                       "crop_id": "fiber_view_02_01",
                       "crop_png": "/tmp/fiber_view_02_01.png",
                       "cnn_topk": [{"feature_id": "fiber", "prob": 0.83},
                                    {"feature_id": "vessel", "prob": 0.03}],
                   })
            _write(run / "workflow" / "ops" / "2222222222222222"
                   / "visual_observation.json", {
                       "status": "reported", "finding": "可见一束黄绿色纤维。",
                       "location": "对角线", "readability": "partial",
                   })
            _write(run / "workflow" / "ops" / "2222222222222222" / "worker.json", {
                "crop_id": "fiber_view_01_01", "crop_png": "/tmp/fiber_view_01_01.png",
            })
            view = artifacts.build_view(root)
            classify = next(row for row in view["tools"] if row["tool"] == "classify_target")
            inspect = next(row for row in view["tools"] if row["tool"] == "inspect_crop")
            self.assertEqual(classify["classification"]["label"], "纤维")
            self.assertAlmostEqual(classify["classification"]["confidence_score"], 0.83)
            self.assertEqual(len(classify["classification"]["topk"]), 2)
            self.assertEqual(classify["classification"]["crop_png"], "/tmp/fiber_view_02_01.png")
            self.assertEqual(inspect["observation"]["finding"], "可见一束黄绿色纤维。")
            self.assertEqual(inspect["observation"]["crop_png"], "/tmp/fiber_view_01_01.png")
            text = presentation.tool_markdown(classify)
            self.assertIn("判别：纤维", text)
            self.assertIn("0.83", text)
            self.assertIn("次优：vessel 0.030", text)
            text = presentation.tool_markdown(inspect)
            self.assertIn("观察结论", text)
            self.assertIn("可见一束黄绿色纤维", text)
            self.assertIn("可读性：partial", text)


class MeasureMappingTest(unittest.TestCase):
    def test_auto_measure_maps_to_segment_operation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, run = _build_case(tmp)
            _write(run / "workflow" / "operations.json", {"entries": {
                "abcdefabcdefabcd": {"action_id": "s1", "tool": "segment_instance",
                                     "target_id": "crop:img_x", "instance_id": "inst:1",
                                     "status": "done", "accepted": True,
                                     "evidence_version": "e1", "ended_at": 120.0},
                "auto:111111111111111111111111111111111111111111111111111111111111": {
                    "action_id": "m1", "tool": "measure_instances",
                    "target_id": "seg:crop:img_x", "instance_id": "inst:1",
                    "status": "done", "accepted": True,
                    "evidence_version": "e2", "ended_at": 130.0},
            }})
            measurement = (run / "workflow" / "ops" / "abcdefabcdefabcd"
                           / "auto_measure" / "measurement")
            measurement.mkdir(parents=True)
            _write(measurement / "result_measurements.jsonl", {
                "instance_id": 42, "feature": "fiber", "primary_dimension": "feret_max_um",
                "primary_value_um": 30.0, "feret_max_um": 30.0, "feret_min_um": 20.0,
            })
            view = artifacts.build_view(root)
            measure = next(row for row in view["tools"] if row["tool"] == "measure_instances")
            self.assertEqual(measure["operation"], "abcdefabcdefabcd")
            self.assertEqual(len(measure["measurements"]), 1)
            images = [
                {"key": "crop", "stage": "裁图", "operation": "abcdefabcdefabcd"},
                {"key": "mask", "stage": "分割掩码", "operation": "abcdefabcdefabcd"},
                {"key": "measure", "stage": "测量结果", "operation": "abcdefabcdefabcd"},
            ]
            segment_tool = next(row for row in view["tools"]
                                if row["tool"] == "segment_instance")
            self.assertIsNone(segment_tool.get("measurement_owner"))
            self.assertEqual([row["key"] for row in artifacts.images_for_tool(segment_tool, images)],
                             ["crop", "mask"])
            self.assertEqual([row["key"] for row in artifacts.images_for_tool(measure, images)],
                             ["measure"])

    def test_segment_owns_measurement_without_measure_tool(self):
        """分割后的自动测量没有 measure_instances 条目时，应归入 segment 步骤。"""
        with tempfile.TemporaryDirectory() as tmp:
            root, run = _build_case(tmp)
            _write(run / "workflow" / "operations.json", {"entries": {
                "abcdefabcdefabcd": {"action_id": "s1", "tool": "segment_instance",
                                     "target_id": "crop:img_x", "instance_id": "inst:1",
                                     "status": "done", "accepted": True,
                                     "evidence_version": "e1", "ended_at": 120.0},
            }})
            measurement = (run / "workflow" / "ops" / "abcdefabcdefabcd"
                           / "auto_measure" / "measurement")
            measurement.mkdir(parents=True)
            _write(measurement / "result_measurements.jsonl", {
                "instance_id": 42, "feature": "fiber", "primary_dimension": "feret_max_um",
                "primary_value_um": 30.0, "feret_max_um": 30.0, "feret_min_um": 20.0,
            })
            view = artifacts.build_view(root)
            segment = next(row for row in view["tools"] if row["tool"] == "segment_instance")
            self.assertEqual(segment["measurement_owner"], "segment")
            self.assertEqual(len(segment["measurements"]), 1)
            images = [
                {"key": "crop", "stage": "裁图", "operation": "abcdefabcdefabcd"},
                {"key": "mask", "stage": "分割掩码", "operation": "abcdefabcdefabcd"},
                {"key": "measure", "stage": "测量结果", "operation": "abcdefabcdefabcd"},
            ]
            self.assertEqual([row["key"] for row in artifacts.images_for_tool(segment, images)],
                             ["crop", "mask", "measure"])


class EventTimelineTest(unittest.TestCase):
    def test_thought_then_tool_then_next_thought(self):
        thoughts = [
            {"index": 1, "action_id": "a1", "physical_partner_ids": ["a2"]},
            {"index": 2, "action_id": "missing", "physical_partner_ids": []},
            {"index": 3, "action_id": "a3", "physical_partner_ids": []},
        ]
        tools = [
            {"key": "op1" + "0" * 13, "action_id": "a1", "tool": "detect_fov_initial",
             "started_at": 10.0, "ended_at": 30.0, "status": "done"},
            {"key": "op2" + "0" * 13, "action_id": "a2", "tool": "detect_fov_initial",
             "started_at": 10.5, "ended_at": 20.0, "status": "done"},
            {"key": "op3" + "0" * 13, "action_id": "a3", "tool": "classify_target",
             "started_at": 40.0, "ended_at": 45.0, "status": "done"},
            {"key": "auto:" + "0" * 11, "action_id": None, "tool": "measure_instances",
             "started_at": 42.0, "ended_at": 43.0, "status": "done"},
        ]
        events = artifacts.event_timeline(thoughts, tools)
        order = []
        for event in events:
            if event["kind"] == "thought":
                order.append(f"T{event['thought']['index']}")
            else:
                order.append(event["tool"]["tool"])
        self.assertEqual(order, ["T1", "detect_fov_initial", "detect_fov_initial",
                                 "T2", "T3", "classify_target", "measure_instances"])


class PendingActivityTest(unittest.TestCase):
    def test_pending_operation_gets_started_at(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp) / "runs" / "fusion_pending"
            _write(run / "workflow" / "operations.json", {"entries": {
                "op-pending": {"tool": "feature_scan", "status": "pending",
                               "accepted": None, "evidence_version": None, "ended_at": None},
            }})
            _write(run / "workflow" / "action_timeline.json", {"actions": {
                "feature_scan|img_1": {"action_id": "feature_scan|img_1", "tool": "feature_scan",
                                       "started_at": 1000.0, "ended_at": None},
            }})
            rows, error = artifacts.tools(run)
            self.assertIsNone(error)
            self.assertEqual(rows[0]["status"], "pending")
            self.assertEqual(rows[0]["started_at"], 1000.0)
            self.assertIsNone(rows[0]["elapsed_seconds"])

    def test_current_activity_returns_tool_and_elapsed(self):
        view = {"tools": [
            {"tool": "detect_fov_initial", "status": "done", "started_at": 900.0},
            {"tool": "feature_scan", "status": "pending", "started_at": 1000.0},
        ]}
        tool, elapsed = artifacts.current_activity(view, now=1042.5)
        self.assertEqual(tool, "feature_scan")
        self.assertEqual(elapsed, 42.5)
        self.assertIsNone(artifacts.current_activity({"tools": []}, now=1.0))


class PresentationTest(unittest.TestCase):
    def test_report_markdown_contains_delivery_and_review(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, _ = _build_case(tmp)
            text = presentation.report_markdown(artifacts.build_view(root))
            self.assertIn("tentative（暂定，需复核）", text)
            self.assertIn("白芍", text)
            self.assertIn("| 候选 | 角色 |", text)
            self.assertIn("FORMAL_REQUIRES_REVIEW", text)
            self.assertIn("不是校准正确率", text)
            self.assertIn("# 报告", text)

    def test_missing_required_formats_dict(self):
        view = {"report": {
            "available": True,
            "missing_required": [{"feature_id": "stone_cell", "state": "NOT_DETECTED"}],
        }}
        text = presentation.report_markdown(view)
        self.assertIn("stone_cell：未检出（NOT_DETECTED）", text)
        self.assertNotIn("{'feature_id'", text)

    def test_status_and_doctor_markdown(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, _ = _build_case(tmp)
            text = presentation.status_markdown(artifacts.build_view(root), 12.6, running=False)
            self.assertIn("completed", text)
            self.assertIn("样品 S01", text)
        doctor = {"ready": False, "checks": [{"name": "LangGraph", "ok": False, "detail": "缺失"}],
                  "note": "预检说明"}
        text = presentation.doctor_markdown(doctor)
        self.assertIn("未通过", text)
        self.assertIn("LangGraph", text)


class RunnerTest(unittest.TestCase):
    def test_build_command_keeps_backend_contract(self):
        runner = BackendRunner(
            project_root=Path("/project"), agent_python="/py/bin/python",
            a_python="/vision/bin/python", output_root="/out", source_dir="/src",
            subject="S01", purpose="显微鉴别")
        command = runner.build_command(dry_run=True)
        self.assertIn(bootstrap_code("/project"), command)
        self.assertEqual(command[4], bootstrap_code("/project"))
        self.assertEqual(command[5], "multi-view")
        self.assertIn("--a-python", command)
        self.assertIn("/vision/bin/python", command)
        self.assertEqual(command[-1], "--dry-run")
        self.assertNotIn("--dry-run", runner.build_command(dry_run=False))
        self.assertIn("TCM_FUSION_ROOT", runner.build_env())

    def test_parse_cli_payload_takes_last_directory_json(self):
        text = ('warning\n{"status": "prepared"}\n'
                '{"directory": "/tmp/模拟S01", "dry_run": true}\n')
        self.assertEqual(parse_cli_payload(text)["directory"], "/tmp/模拟S01")
        self.assertIsNone(parse_cli_payload("no json here"))

    def test_runner_reuse_after_precheck(self):
        """预检结束后同一 runner 必须能继续启动实跑，运行中则拒绝并发启动。"""
        runner = BackendRunner(
            project_root=Path("/project"), agent_python="/py", a_python="/vision",
            output_root="/out", source_dir="/src", subject="S01", purpose="测试")

        class Finished:
            returncode = 0

        class Running:
            returncode = None

        runner._proc = Finished()
        runner._ensure_idle()
        runner._proc = Running()
        with self.assertRaises(RuntimeError):
            runner._ensure_idle()


class PlanningStreamTest(unittest.TestCase):
    def test_parses_deltas_and_done(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            (run / "planning_stream.jsonl").write_text(
                "\n".join([
                    json.dumps({"type": "start", "request_number": 2}),
                    json.dumps({"type": "reasoning", "delta": "先看"}),
                    json.dumps({"type": "reasoning", "delta": "缺口"}),
                    json.dumps({"type": "content", "delta": "选择A1"}),
                    json.dumps({"type": "done", "request_number": 2}),
                ]),
                encoding="utf-8",
            )
            stream = artifacts.planning_stream(run)
            self.assertEqual(stream["request"], 2)
            self.assertEqual(stream["reasoning"], "先看缺口")
            self.assertEqual(stream["content"], "选择A1")
            self.assertTrue(stream["done"])
            self.assertIsNone(stream["error"])

    def test_missing_and_partial_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            self.assertIsNone(artifacts.planning_stream(run))
            (run / "planning_stream.jsonl").write_text(
                json.dumps({"type": "start", "request_number": 1}) + "\n"
                + json.dumps({"type": "reasoning", "delta": "思考"}) + "\n"
                + '{"type": "reasoning", "delta": "半写',
                encoding="utf-8",
            )
            stream = artifacts.planning_stream(run)
            self.assertEqual(stream["reasoning"], "思考")
            self.assertFalse(stream["done"])


if __name__ == "__main__":
    unittest.main()
