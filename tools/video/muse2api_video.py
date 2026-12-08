"""Muse video generation through the JSON muse2api task API."""

from __future__ import annotations

import base64
import hashlib
import json
import mimetypes
import os
import re
import shutil
import time
from pathlib import Path
from typing import Any
from urllib.parse import quote, urlsplit

import requests

from tools.base_tool import (
    BaseTool, DependencyError, Determinism, ResourceProfile, ResumeSupport, RetryPolicy,
    ToolResult, ToolRuntime, ToolStability, ToolStatus, ToolTier,
)
from tools.provider_jobs import poll, save_job
from tools.video._shared import probe_output


class Muse2APIVideo(BaseTool):
    name = "muse2api_video"
    version = "0.1.0"
    tier = ToolTier.GENERATE
    capability = "video_generation"
    provider = "muse2api"
    stability = ToolStability.BETA
    determinism = Determinism.STOCHASTIC
    runtime = ToolRuntime.API
    dependencies = ["python:requests", "binary:ffprobe", "env:MUSE2API_BASE_URL", "env:MUSE2API_KEY"]
    install_instructions = "Set MUSE2API_BASE_URL and MUSE2API_KEY; install ffprobe for output verification."
    agent_skills = ["ai-video-gen"]
    capabilities = ["text_to_video", "image_to_video", "reference_to_video", "video_to_video_reference"]
    supports = {
        "text_to_video": True, "image_to_video": True, "reference_to_video": True,
        "video_to_video_reference": True, "multiple_reference_images": True,
        "reference_video": True, "reference_audio": True, "native_audio": False,
    }
    best_for = ["Muse video clips through a configured muse2api service", "mixed-media reference-conditioned video"]
    not_good_for = ["strict first/last-frame control", "guaranteed duration or resolution", "video editing"]
    fallback_tools = []
    resume_support = ResumeSupport.FROM_CHECKPOINT
    retry_policy = RetryPolicy(max_retries=0)
    resource_profile = ResourceProfile(cpu_cores=1, ram_mb=512, disk_mb=1000, network_required=True)
    side_effects = ["submits a Muse generation task", "writes video and task checkpoint files"]
    user_visible_verification = ["Inspect actual dimensions, duration, motion and audio; prompt hints are not guarantees."]

    # No image_url property: VideoSelector must not upload Muse references to fal.ai.
    input_schema = {
        "type": "object",
        "required": ["output_path"],
        "properties": {
            "prompt": {"type": "string"},
            "model": {"type": "string", "enum": ["muse-video"], "default": "muse-video"},
            "operation": {"type": "string", "enum": capabilities},
            "duration": {"type": ["integer", "string"], "default": 6},
            "seconds": {"type": ["integer", "string"]},
            "aspect_ratio": {"type": "string", "enum": ["16:9", "9:16"]},
            "size": {"type": "string"},
            "resolution": {"type": "string"},
            "extra": {"type": "string"},
            "output_path": {"type": "string"},
            "job_path": {"type": "string"},
            "resume_job": {"type": "object"},
            "timeout_seconds": {"type": "number", "exclusiveMinimum": 0, "default": 900},
            "poll_interval_seconds": {"type": "number", "minimum": 0.1, "default": 5},
            **{
                f"reference_{kind}_{suffix}": {"type": "string"}
                for kind in ("image", "video") for suffix in ("path", "url")
            },
            **{
                f"reference_{kind}_{suffix}": {"type": "array", "items": {"type": "string"}}
                for kind in ("image", "video", "audio") for suffix in ("paths", "urls")
            },
        },
    }

    @staticmethod
    def _base_url() -> str:
        value = os.environ.get("MUSE2API_BASE_URL", "").strip().rstrip("/")
        parsed = urlsplit(value)
        if (parsed.scheme not in {"http", "https"} or not parsed.hostname
                or "@" in parsed.netloc or parsed.query or parsed.fragment
                or parsed.path not in {"", "/v1"}):
            raise ValueError("MUSE2API_BASE_URL must be an HTTP(S) service origin, optionally ending in /v1")
        _ = parsed.port
        return value[:-3] if parsed.path == "/v1" else value

    def get_status(self) -> ToolStatus:
        try:
            self.check_dependencies()
            self._base_url()
            return ToolStatus.AVAILABLE
        except (DependencyError, ValueError):
            return ToolStatus.UNAVAILABLE

    def is_operation_available(self, operation: str) -> bool:
        return operation in self.capabilities

    def estimate_cost(self, inputs: dict[str, Any]) -> float:
        from tools.provider_pricing import PriceQuoteRequired
        raise PriceQuoteRequired("Muse account usage is unquoted; verify the configured service's quota and pricing")

    def estimate_runtime(self, inputs: dict[str, Any]) -> float:
        return 600.0

    @staticmethod
    def _duration(value: Any) -> int:
        if isinstance(value, bool) or not re.fullmatch(r"[1-9]\d*s?", str(value).strip()):
            raise ValueError("duration/seconds must be a positive integer or integer string")
        return int(str(value).strip().removesuffix("s"))

    _UNSUPPORTED_FIELDS = ("last_image_path", "last_image_url", "first_frame", "last_frame", "keyframes",
                           "sound", "generate_audio", "watermark", "callback_url", "seed", "multi_shot")
    _RUNTIME_FIELDS = {"output_path", "job_path", "resume_job", "timeout_seconds", "poll_interval_seconds"}

    @staticmethod
    def _normalize_inputs(inputs: dict[str, Any]) -> dict[str, Any]:
        normalized = dict(inputs)
        if normalized.get("image_url") is not None:
            value = normalized.pop("image_url")
            if normalized.get("reference_image_url") not in (None, value):
                raise ValueError("image_url and reference_image_url conflict")
            normalized["reference_image_url"] = value
        return normalized

    def _build_payload(self, inputs: dict[str, Any]) -> dict[str, Any]:
        inputs = self._normalize_inputs(inputs)
        for key in self._UNSUPPORTED_FIELDS:
            if key in inputs and inputs[key] is not None:
                raise ValueError(f"Muse2API does not expose a guaranteed {key} control")
        if inputs.get("model", "muse-video") != "muse-video":
            raise ValueError("model must be muse-video; vendor names are not actual Muse model selections")
        prompt = inputs.get("prompt")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("prompt must be a nonempty string for a new generation")
        duration = self._duration(inputs.get("duration", inputs.get("seconds", 6)))
        if "seconds" in inputs and self._duration(inputs["seconds"]) != duration:
            raise ValueError("duration and seconds conflict")
        payload: dict[str, Any] = {"model": "muse-video", "prompt": prompt.strip(), "duration": duration}
        aspect = inputs.get("aspect_ratio")
        if aspect is not None and aspect not in {"16:9", "9:16"}:
            raise ValueError("aspect_ratio must be 16:9 or 9:16 (best-effort prompt hints)")
        if inputs.get("size") is not None:
            size = str(inputs["size"])
            if not re.fullmatch(r"[1-9]\d*x[1-9]\d*", size):
                raise ValueError("size must be WIDTHxHEIGHT")
            width, height = map(int, size.split("x"))
            size_aspect = "16:9" if width * 9 == height * 16 else "9:16" if width * 16 == height * 9 else None
            if size_aspect is None or (aspect and aspect != size_aspect):
                raise ValueError("size must match a supported aspect_ratio")
            aspect = aspect or size_aspect
            payload["size"] = size
        if aspect:
            payload["aspect_ratio"] = aspect
        for key in ("resolution", "extra"):
            if key in inputs:
                if not isinstance(inputs[key], str) or not inputs[key].strip():
                    raise ValueError(f"{key} must be a nonempty string")
                payload[key] = inputs[key]

        count = total_bytes = 0
        for kind, target in (("image", "images"), ("video", "videos"), ("audio", "audios")):
            refs = []
            for suffix in ("path", "paths", "url", "urls"):
                key = f"reference_{kind}_{suffix}"
                if key not in inputs:
                    continue
                values = inputs[key] if suffix.endswith("s") else [inputs[key]]
                if not isinstance(values, list):
                    raise ValueError(f"{key} must be an array")
                for value in values:
                    if not isinstance(value, str) or not value:
                        raise ValueError(f"{key} must contain nonempty strings")
                    known_size = 0
                    if suffix.startswith("path"):
                        path = Path(value)
                        known_size = path.stat().st_size
                        if known_size > 40 * 1024 * 1024:
                            raise ValueError("A reference exceeds 40 MiB")
                        mime = mimetypes.guess_type(path.name)[0] or ""
                        if not mime.startswith(kind + "/"):
                            raise ValueError(f"{key} needs a {kind} file with a recognized extension")
                        value = f"data:{mime};base64," + base64.b64encode(path.read_bytes()).decode("ascii")
                    elif value.startswith("data:"):
                        header, separator, encoded = value.partition(",")
                        if not separator or not header.startswith(f"data:{kind}/") or not header.endswith(";base64"):
                            raise ValueError(f"{key} needs a base64 {kind} data URL")
                        known_size = len(encoded) * 3 // 4 - len(encoded) + len(encoded.rstrip("="))
                        if known_size > 40 * 1024 * 1024:
                            raise ValueError("A reference exceeds 40 MiB")
                        base64.b64decode(encoded, validate=True)
                    else:
                        parsed = urlsplit(value)
                        if parsed.scheme not in {"http", "https"} or not parsed.hostname or "@" in parsed.netloc:
                            raise ValueError(f"{key} needs an HTTP(S) or data URL")
                    total_bytes += known_size
                    count += 1
                    if count > 10 or total_bytes > 100 * 1024 * 1024:
                        raise ValueError("References exceed the 10-item or 100-MiB limit")
                    refs.append(value)
            if refs:
                payload[target] = refs
        operation = inputs.get("operation") or ("reference_to_video" if count > 1 or payload.get("videos") or payload.get("audios") else "image_to_video" if count else "text_to_video")
        if operation not in self.capabilities:
            raise ValueError("Unsupported Muse video operation")
        if operation == "text_to_video" and count:
            raise ValueError("Choose image_to_video or reference_to_video for reference media")
        if operation != "text_to_video" and not count:
            raise ValueError("This operation requires reference media")
        if operation == "image_to_video" and (not payload.get("images") or payload.get("videos") or payload.get("audios")):
            raise ValueError("image_to_video requires image references only")
        if operation == "video_to_video_reference" and not payload.get("videos"):
            raise ValueError("video_to_video_reference requires a reference video")
        return payload

    @classmethod
    def _input_hash(cls, inputs: dict[str, Any]) -> str:
        values = {k: inputs[k] for k in cls.input_schema["properties"] if k in inputs and k not in cls._RUNTIME_FIELDS}
        return hashlib.sha256(json.dumps(values, sort_keys=True).encode()).hexdigest()

    @staticmethod
    def _json(response: requests.Response) -> dict[str, Any]:
        with response:
            if not 200 <= response.status_code < 300:
                raise RuntimeError(f"Muse2API HTTP {response.status_code}")
            value = response.json()
        if not isinstance(value, dict):
            raise ValueError("Muse2API response must be a JSON object")
        return value

    @staticmethod
    def _safe_error(exc: Exception, key: str) -> str:
        message = str(exc).replace(key, "[REDACTED]") if key else str(exc)
        return re.sub(r"(?i)Bearer\s+\S+", "Bearer [REDACTED]", message)[:800]

    def execute(self, inputs: dict[str, Any]) -> ToolResult:
        started = time.monotonic()
        key = os.environ.get("MUSE2API_KEY", "").strip()
        job: dict[str, Any] = {}
        job_path: Path | None = None
        try:
            inputs = self._normalize_inputs(inputs)
            for field in self._UNSUPPORTED_FIELDS:
                if field in inputs and inputs[field] is not None:
                    raise ValueError(f"Muse2API does not expose a guaranteed {field} control")
            base = self._base_url()
            if not key:
                raise ValueError("MUSE2API_KEY is not configured")
            if not shutil.which("ffprobe"):
                raise ValueError("ffprobe is required to verify generated media")
            if not inputs.get("output_path"):
                raise ValueError("output_path is required")
            output = Path(inputs["output_path"])
            if output.suffix.lower() != ".mp4":
                raise ValueError("output_path must end in .mp4")
            timeout = float(inputs.get("timeout_seconds", 900))
            interval = float(inputs.get("poll_interval_seconds", 5))
            if not 0 < timeout < float("inf") or not 0.1 <= interval < float("inf"):
                raise ValueError("timeout_seconds must be positive and poll_interval_seconds at least 0.1")
            job_path = Path(inputs.get("job_path") or (str(output) + ".muse2api-job.json"))
            if job_path.resolve() == output.resolve() or job_path.resolve() == Path(str(output) + ".part").resolve():
                raise ValueError("job_path must not overwrite the video or its partial download")
            supplied = inputs.get("resume_job")
            if supplied is not None and not isinstance(supplied, dict):
                raise ValueError("resume_job must be an object")
            existing = json.loads(job_path.read_text(encoding="utf-8")) if job_path.exists() else None
            for record in (existing, supplied):
                if record is not None and (not isinstance(record, dict) or any(
                    record.get(k) != v for k, v in (("provider", self.provider), ("model", "muse-video"), ("base_url", base))
                )):
                    raise ValueError("Resume job service/provider/model mismatch")
            if existing is not None and supplied is not None and any(
                existing.get(k) != supplied.get(k) for k in ("task_id", "input_hash")
            ):
                raise ValueError("resume_job conflicts with the output's saved task")
            candidate = existing if existing is not None else supplied
            if candidate is not None:
                job = {k: candidate[k] for k in ("provider", "model", "base_url", "task_id", "input_hash", "requested", "status", "submission_state") if k in candidate}
                task_id = job.get("task_id")
                if not isinstance(task_id, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,199}", task_id):
                    raise ValueError("Submission result is unknown; inspect the service before any resubmission")
                if inputs.get("model", "muse-video") != "muse-video":
                    raise ValueError("model must be muse-video")
                generation_fields = set(self.input_schema["properties"]) - self._RUNTIME_FIELDS - {"model", "prompt"}
                if inputs.get("prompt") is None and generation_fields.intersection(inputs):
                    raise ValueError("Resume generation parameters require the original prompt and inputs")
                # Resume never reopens references: they may have moved since submission.
                if inputs.get("prompt") is not None and job.get("input_hash") != self._input_hash(inputs):
                    raise ValueError("Saved task inputs differ; use a different output/job path for a new generation")
            else:
                if output.exists():
                    raise ValueError("output_path already exists without a saved task; choose a new output path")
                payload = self._build_payload(inputs)
                job = {"provider": self.provider, "model": "muse-video", "base_url": base,
                       "input_hash": self._input_hash(inputs),
                       "requested": {k: payload[k] for k in ("duration", "size", "aspect_ratio", "resolution") if k in payload},
                       "status": "submitting", "submission_state": "not_submitted"}
                job_path.parent.mkdir(parents=True, exist_ok=True)
                # Exclusive creation prevents concurrent callers submitting the same output twice.
                with job_path.open("x", encoding="utf-8") as checkpoint:
                    json.dump(job, checkpoint)

            with requests.Session() as session:
                session.trust_env = False
                session.headers.update({"Authorization": f"Bearer {key}"})
                if "task_id" not in job:
                    job.update(status="submitting", submission_state="unknown")
                    save_job(job_path, job)
                    created = self._json(session.post(f"{base}/v1/videos", json=payload, timeout=60, allow_redirects=False))
                    task_id = created.get("id") or created.get("task_id")
                    if not isinstance(task_id, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,199}", task_id):
                        raise ValueError("Submission returned no valid task ID; inspect the service before resubmitting")
                    job.update(task_id=task_id, status="queued", submission_state="submitted")
                    save_job(job_path, job)
                else:
                    save_job(job_path, job)
                task_url = f"{base}/v1/videos/{quote(job['task_id'], safe='')}"

                def fetch():
                    result = self._json(session.get(task_url, timeout=30, allow_redirects=False))
                    state = str(result.get("status", "")).lower()
                    if state not in {"queued", "pending", "processing", "in_progress", "completed", "succeeded", "success", "failed", "cancelled", "canceled", "error"}:
                        raise ValueError("Muse2API returned an unrecognized task status")
                    job["status"] = state
                    save_job(job_path, job)
                    # Upstream errors can contain signed media URLs or account details.
                    return {"status": state, "error": "See Muse2API task details for the failure reason"}

                poll(fetch, timeout=timeout, interval=interval)
                part = Path(str(output) + ".part")
                output.parent.mkdir(parents=True, exist_ok=True)
                try:
                    with session.get(task_url + "/content", headers={"Accept": "video/mp4"},
                                     stream=True, timeout=120, allow_redirects=False) as response:
                        if not 200 <= response.status_code < 300:
                            raise RuntimeError(f"Muse2API content HTTP {response.status_code}")
                        with part.open("wb") as destination:
                            for chunk in response.iter_content(chunk_size=1024 * 1024):
                                if chunk:
                                    destination.write(chunk)
                    measured = probe_output(part)
                    if not measured.get("video_width") or not measured.get("video_height") or measured.get("duration_seconds", 0) <= 0:
                        raise ValueError("Downloaded content is not a probeable video")
                    part.replace(output)
                finally:
                    part.unlink(missing_ok=True)
            requested = job.get("requested") or {}
            warnings = []
            if "duration" in requested and abs(measured["duration_seconds"] - requested["duration"]) > 0.25:
                warnings.append("Actual duration differs from the requested prompt hint")
            if requested.get("size") and requested["size"] != f"{measured['video_width']}x{measured['video_height']}":
                warnings.append("Actual dimensions differ from the requested prompt hint")
            if requested.get("aspect_ratio"):
                width, height = map(int, requested["aspect_ratio"].split(":"))
                if abs(measured["video_width"] / measured["video_height"] - width / height) > 0.02:
                    warnings.append("Actual aspect ratio differs from the requested prompt hint")
            data = {"provider": self.provider, "model": "muse-video", "task_id": job["task_id"],
                    "output": str(output), "output_path": str(output), "format": "mp4",
                    "requested_specs": requested, "spec_warnings": warnings,
                    "resume_job": job, "job_path": str(job_path), "cost_status": "unquoted", **measured}
            return ToolResult(success=True, data=data, artifacts=[str(output)], cost_usd=None,
                              duration_seconds=round(time.monotonic() - started, 2), model="muse-video")
        except Exception as exc:
            data = {"cost_status": "unquoted"}
            if job:
                data.update(resume_job=job, job_path=str(job_path), submission_state=job.get("submission_state"))
            return ToolResult(success=False, error=self._safe_error(exc, key), data=data, cost_usd=None,
                              duration_seconds=round(time.monotonic() - started, 2), model="muse-video")
