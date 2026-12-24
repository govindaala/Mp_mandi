"""Sequential GPU batch execution with durable checkpoints.

The manager keeps the Kaggle process alive while unloading model objects between
stages. Stage implementations are injected by the model adapter layer; this
module deliberately does not pretend that an unimplemented model is available.
"""
from __future__ import annotations

import gc
import json
import os
import shutil
import time
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Any

try:
    import torch
except Exception:  # CPU-only GitHub runner can import this module too.
    torch = None


@dataclass
class Stage:
    name: str
    model_names: tuple[str, ...]
    runner: Callable[[dict, Path, Path], dict]
    loader: Callable[[], Any] | None = None
    unloader: Callable[[Any], None] | None = None


class GpuBatchManager:
    """Runs ordered stages in one live process and persists stage outputs."""

    def __init__(self, work_dir: str | Path, manifest_name: str = "pipeline_manifest.json"):
        self.work_dir = Path(work_dir)
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.manifest_path = self.work_dir / manifest_name
        self.manifest = self._read_manifest()

    def _read_manifest(self) -> dict:
        if self.manifest_path.exists():
            try:
                return json.loads(self.manifest_path.read_text(encoding="utf-8"))
            except Exception:
                pass
        return {"version": 1, "status": "created", "stages": {}, "updated_at": time.time()}

    def _save(self) -> None:
        self.manifest["updated_at"] = time.time()
        tmp = self.manifest_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.manifest, indent=2), encoding="utf-8")
        os.replace(tmp, self.manifest_path)

    @staticmethod
    def release_gpu(model: Any = None) -> None:
        """Drop model references before clearing allocator caches."""
        if model is not None:
            del model
        gc.collect()
        if torch is not None and torch.cuda.is_available():
            try:
                torch.cuda.synchronize()
            except Exception:
                pass
            torch.cuda.empty_cache()
            try:
                torch.cuda.ipc_collect()
            except Exception:
                pass

    def run(self, stages: list[Stage], context: dict | None = None,
            resume: bool = True, progress: Callable[[str], None] | None = None) -> dict:
        context = dict(context or {})
        self.manifest["status"] = "running"
        self._save()
        for stage in stages:
            record = self.manifest["stages"].get(stage.name, {})
            output_dir = self.work_dir / "stage_outputs" / stage.name
            output_dir.mkdir(parents=True, exist_ok=True)
            marker = output_dir / "_SUCCESS.json"
            if resume and record.get("status") == "complete" and marker.exists():
                context[stage.name] = record.get("result", {})
                if progress:
                    progress(f"Skipping completed stage: {stage.name}")
                continue

            if progress:
                progress(f"Starting {stage.name}; models={','.join(stage.model_names)}")
            self.manifest["stages"][stage.name] = {
                "status": "running", "models": list(stage.model_names), "started_at": time.time()
            }
            self._save()
            loaded = None
            try:
                if stage.loader:
                    loaded = stage.loader()
                result = stage.runner(context, output_dir, loaded) or {}
                marker.write_text(json.dumps({"stage": stage.name, "completed_at": time.time(),
                                              "result": result}, indent=2), encoding="utf-8")
                self.manifest["stages"][stage.name] = {
                    "status": "complete", "models": list(stage.model_names),
                    "completed_at": time.time(), "result": result
                }
                context[stage.name] = result
                self._save()
                if progress:
                    progress(f"Completed {stage.name}")
            except Exception as exc:
                self.manifest["stages"][stage.name] = {
                    "status": "failed", "models": list(stage.model_names),
                    "failed_at": time.time(), "error": repr(exc),
                    "traceback": traceback.format_exc()
                }
                self.manifest["status"] = "failed"
                self._save()
                raise
            finally:
                try:
                    if stage.unloader and loaded is not None:
                        stage.unloader(loaded)
                finally:
                    loaded = None
                    self.release_gpu()

        self.manifest["status"] = "complete"
        self.manifest["completed_at"] = time.time()
        self._save()
        return context


def split_frame_ranges(frame_count: int, batch_size: int = 8, overlap: int = 2) -> list[dict]:
    """Return inclusive-exclusive ranges; overlap is context, not duplicate output."""
    if frame_count < 1:
        raise ValueError("frame_count must be positive")
    if batch_size < 2:
        raise ValueError("batch_size must be at least 2")
    if overlap < 0 or overlap >= batch_size:
        raise ValueError("overlap must be >= 0 and smaller than batch_size")
    ranges = []
    start = 0
    while start < frame_count:
        end = min(frame_count, start + batch_size)
        ranges.append({
            "index": len(ranges), "context_start": start, "context_end": end,
            "emit_start": start if not ranges else min(end, start + overlap),
            "emit_end": end
        })
        if end == frame_count:
            break
        start = end - overlap
    return ranges
