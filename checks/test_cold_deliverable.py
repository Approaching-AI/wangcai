"""Verify cold exports against Git snapshots, using stand-ins for binaries and launchers."""

import json
import os
import pathlib
import subprocess
import tempfile
from types import SimpleNamespace
from unittest import TestCase

from redrsi_serve.board import SharedOptimizationBoard
from redrsi_serve.cold_runtime import activate_extensions
from redrsi_serve.deliverable import export_out_of_the_box_deliverable
from redrsi_serve.engine import ResidentSGLangEngine


class ColdExportTests(TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="cold export ")
        self.addCleanup(tmp.cleanup)
        self.root = pathlib.Path(tmp.name)
        self.checkout = self.root / "engine"
        self.checkout.mkdir()
        self.git("init", "-q")
        self.board = SharedOptimizationBoard(self.root / "run", "test", "cpu", 1, cold_only=True)
        self.board.set_baseline(self.git("write-tree"), 100, 1000, {}, {})
        self.out = self.board.run_dir / "deliverable"
        launcher = self.root / "fake-python"
        launcher.write_text('#!/bin/sh\nprintf "%s\\n" "$PYTHONPATH" "$@"\n')
        launcher.chmod(0o755)
        self.engine = SimpleNamespace(
            cold_only=True, engine_kind="vllm", engine_dir=self.checkout, run_dir=self.board.run_dir,
            python_bin=str(launcher), _dict_to_cli_flags=ResidentSGLangEngine._dict_to_cli_flags,
            decode_host="", peer_hosts=[], env_overrides={"CANDIDATE": "bad"}, launch_cfg={"model": "candidate"},
        )

    def git(self, *args):
        return subprocess.run(["git", *args], cwd=self.checkout, capture_output=True, check=True, text=True).stdout.strip()

    def snapshot(self, extensions, worker="orsi_vllm_worker.RSIWorkerExtension"):
        launch = {
            "model": "accepted", "worker_extension_cls": worker,
            "profiler_config": {"torch_profiler_dir": str(self.board.run_dir / "vllm_profiles")},
        }
        stages = {"env": {"VALID_SETTING": "yes", "OPEN_RSI_COLD_ONLY": "1", "PYTHONPATH": "/hooks"},
                  "extensions": extensions}
        (self.checkout / "orsi_accepted_launch.json").write_text(json.dumps(launch))
        (self.checkout / "orsi_accepted_stage_overrides.json").write_text(json.dumps(stages))
        self.git("add", "--", "orsi_accepted_launch.json", "orsi_accepted_stage_overrides.json")
        self.board.current_commit = self.git("write-tree")

    def activate(self, name, build_id, contents):
        build = self.board.run_dir / "csrc_ext" / "builds" / build_id
        build.mkdir(parents=True)
        (build / (name + ".so")).write_bytes(contents)
        activate_extensions(self.engine, {name: build_id})

    def test_only_accepted_library_and_standalone_vllm_entrypoint(self):
        self.activate("kernel", "a" * 64, b"accepted binary")
        self.snapshot({"kernel": "a" * 64})
        (self.engine.csrc_build_dir / "unused.so").write_bytes(b"unexpected")
        (self.engine.csrc_build_dir / "sitecustomize.py").write_text("# internal hook")
        self.activate("kernel", "b" * 64, b"candidate binary")
        (self.checkout / "orsi_accepted_stage_overrides.json").write_text("{}")
        report = export_out_of_the_box_deliverable(self.engine, self.board)
        self.assertEqual(report["native_extensions"], {"kernel": "a" * 64})
        libraries = self.out / "native_extensions"
        self.assertEqual(list(libraries.iterdir()), [libraries / "kernel.so"])
        self.assertEqual((libraries / "kernel.so").read_bytes(), b"accepted binary")
        script = self.out / "start_server.sh"
        text = script.read_text()
        self.assertIn("export VALID_SETTING=yes", text)
        for excluded in ("orsi_vllm", "--worker-extension-cls", "--profiler-config", "OPEN_RSI_", "/hooks", "CANDIDATE"):
            self.assertNotIn(excluded, text)
        for existing in (None, "/existing path"):
            env = {"PATH": os.defpath}
            if existing:
                env["PYTHONPATH"] = existing
            result = subprocess.run([str(script)], cwd=self.root, env=env, check=True, text=True, capture_output=True)
            path = str(libraries) + (":" + existing if existing else "")
            self.assertEqual(result.stdout.splitlines(), [path, "-m", "vllm.entrypoints.openai.api_server", "--model", "accepted"])

    def test_refresh_removes_old_modules_but_preserves_custom_worker(self):
        self.activate("kernel", "a" * 64, b"first")
        self.snapshot({"kernel": "a" * 64})
        export_out_of_the_box_deliverable(self.engine, self.board)
        self.snapshot({}, worker="package.CustomWorker")
        export_out_of_the_box_deliverable(self.engine, self.board)
        self.assertFalse((self.out / "native_extensions").exists())
        script = (self.out / "start_server.sh").read_text()
        self.assertNotIn("PYTHONPATH", script)
        self.assertIn("--worker-extension-cls package.CustomWorker", script)

    def test_missing_accepted_library_never_falls_back_to_same_name(self):
        self.activate("kernel", "a" * 64, b"different")
        self.snapshot({"kernel": "b" * 64})
        with self.assertRaises(FileNotFoundError):
            export_out_of_the_box_deliverable(self.engine, self.board)
        self.assertFalse((self.out / "native_extensions").exists())
