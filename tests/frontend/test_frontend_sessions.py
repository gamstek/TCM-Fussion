# -*- coding: utf-8 -*-
"""文件式会话记录的离线回归。"""
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from frontend import sessions


class SessionStoreTest(unittest.TestCase):
    def test_write_events_views_and_runs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "sessions"
            store = sessions.SessionStore("20261203-100000-abcdef", root=root)
            self.assertFalse(store.path.exists())
            self.assertFalse(store.has_content)

            store.event("user", "上传 2 张：a.jpg、b.jpg")
            store.set_views([
                {"index": 1, "view": "view_01.jpg", "name": "a.jpg", "sha256": "a" * 64,
                 "preview": None},
                {"index": 2, "view": "view_02.jpg", "name": "b.jpg", "sha256": "b" * 64,
                 "preview": "/tmp/preview.png"},
            ])
            self.assertEqual(store.title, "2 张图像")
            store.set_subject("党参两张")
            self.assertEqual(store.title, "党参两张 · 2 张")
            store.add_run("/tmp/实测党参_12月3日10时00分00秒", "党参两张")
            store.finish_run("/tmp/实测党参_12月3日10时00分00秒", "completed")
            store.update(status="completed")

            self.assertTrue(store.path.is_file())
            data = json.loads(store.path.read_text(encoding="utf-8"))
            self.assertEqual(data["schema"], sessions.SESSION_SCHEMA)
            self.assertEqual(data["subject"], "党参两张")
            self.assertEqual(data["status"], "completed")
            self.assertEqual(len(data["views"]), 2)
            self.assertEqual(len(data["runs"]), 1)
            self.assertEqual(data["runs"][0]["status"], "completed")
            self.assertEqual(len(data["events"]), 1)

            loaded = sessions.SessionStore.load(store.path, root=root)
            self.assertEqual(loaded["title"], "党参两张 · 2 张")
            self.assertEqual(loaded["runs"][0]["status"], "completed")

    def test_rename_locks_title_and_delete_blocks_rewrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "sessions"
            case = Path(tmp) / "实测样品_12月4日10时00分00秒"
            case.mkdir()
            store = sessions.SessionStore("rename-delete-test", root=root)
            store.event("user", "原始会话")
            store.set_views([{"index": 1, "view": "view_01.jpg", "name": "a.jpg",
                              "sha256": "a" * 64, "preview": None}], case)
            store.set_subject("样品")
            self.assertEqual(store.title, "样品 · 1 张")

            store.rename("我的会话")
            store.set_subject("新样品")
            store.set_views([{"index": 1, "view": "view_01.jpg", "name": "b.jpg",
                              "sha256": "b" * 64, "preview": None}], case)
            self.assertEqual(store.title, "我的会话")
            with self.assertRaises(ValueError):
                store.rename("")
            with self.assertRaises(ValueError):
                store.rename("x" * 41)

            sessions.export_manifest(root=root)
            manifest = json.loads((root / "sessions.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["sessions"][0]["title"], "我的会话")

            store.path.unlink()
            tombstone = root / "_deleted.json"
            with mock.patch.object(sessions, "DELETED_PATH", tombstone):
                sessions.mark_deleted("rename-delete-test", [case])
                self.assertTrue(sessions.deleted_case(case))
                self.assertTrue(tombstone.is_file())
            store.update(status="completed")
            self.assertFalse(store.path.exists())
            sessions._DELETED.discard("rename-delete-test")

    def test_list_recent_skips_empty_and_sorts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "sessions"
            first = sessions.SessionStore("a", root=root)
            first.event("user", "第一个会话")
            second = sessions.SessionStore("b", root=root)
            second.event("user", "第二个会话")
            sessions.SessionStore("empty", root=root)
            for store, stamp in ((first, "2026-12-03T10:00:00+08:00"),
                                 (second, "2026-12-03T11:00:00+08:00")):
                data = json.loads(store.path.read_text(encoding="utf-8"))
                data["updated_at"] = stamp
                store.path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")

            rows = sessions.SessionStore.list_recent(root=root)
            self.assertEqual([row["id"] for row in rows], ["b", "a"])
            rows = sessions.SessionStore.list_recent(root=root, exclude={first.path})
            self.assertEqual([row["id"] for row in rows], ["b"])

    def test_upload_count_title_updates(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "sessions"
            store = sessions.SessionStore("title-test", root=root)
            store.event("user", "上传 2 张：a.jpg、b.jpg")
            store.set_upload_count(2)
            self.assertEqual(store.title, "2 张图像")
            store.set_subject("S01")
            self.assertEqual(store.title, "S01 · 2 张")
            store.set_views([
                {"index": 1, "view": "view_01.jpg", "name": "a.jpg", "sha256": "a" * 64},
            ], Path(tmp) / "uploads")
            self.assertEqual(store.title, "S01 · 1 张")

    def test_export_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "sessions"
            first = sessions.SessionStore("first", root=root)
            first.event("user", "第一个会话")
            first.update(status="running")
            second = sessions.SessionStore("second", root=root)
            second.event("user", "第二个会话")
            second.update(status="completed")
            manifest = Path(tmp) / "manifest.json"
            sessions.export_manifest(root=root, path=manifest)
            data = json.loads(manifest.read_text(encoding="utf-8"))
            self.assertEqual(data["schema"], "tcm-frontend-sessions/v1")
            self.assertEqual(len(data["sessions"]), 2)
            self.assertTrue(any(row["running"] for row in data["sessions"]))
            self.assertTrue(any(row["status_label"] == "已完成" for row in data["sessions"]))

    def test_ensure_legacy_imports_completed_case(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "运行结果"
            case = output / "实测S01_12月3日10时00分00秒"
            (case / "runs" / "fusion_x").mkdir(parents=True)
            (case / "runs" / "fusion_x" / "report.md").write_text("# 报告\n", encoding="utf-8")
            (case / "view_01.jpg").write_bytes(b"jpg")
            (case / "interface_status.json").write_text(json.dumps({
                "subject": "S01", "started_at": "2026-12-03T10:00:00+08:00",
                "status": "completed",
            }, ensure_ascii=False), encoding="utf-8")
            (case / "input_proof.json").write_text(json.dumps({
                "views": [{"view": "view_01.jpg", "sha256": "a" * 64}],
            }, ensure_ascii=False), encoding="utf-8")
            root = Path(tmp) / "sessions"
            imported = sessions.ensure_legacy(output, root=root)
            self.assertEqual(imported, 1)
            files = list(root.glob("legacy-*.json"))
            self.assertEqual(len(files), 1)
            data = json.loads(files[0].read_text(encoding="utf-8"))
            self.assertIn("S01", data["title"])
            self.assertEqual(data["views"][0]["view"], "view_01.jpg")
            self.assertEqual(data["runs"][0]["case_root"], str(case.resolve()))
            self.assertEqual(sessions.ensure_legacy(output, root=root), 0)

    def test_load_rejects_path_outside_root(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "sessions"
            root.mkdir(parents=True)
            outside = Path(tmp) / "outside.json"
            outside.write_text("{}", encoding="utf-8")
            with self.assertRaises(ValueError):
                sessions.SessionStore.load(outside, root=root)

    def test_format_and_timestamp(self):
        self.assertEqual(sessions.format_time("2026-12-03T10:05:00+08:00"), "12-03 10:05")
        self.assertEqual(sessions.format_time("bad"), "bad")
        self.assertGreater(sessions.to_timestamp("2026-12-03T10:05:00+08:00"), 0)
        self.assertEqual(sessions.to_timestamp("bad"), 0.0)


if __name__ == "__main__":
    unittest.main()
