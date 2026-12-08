"""Muse JSON contract, task recovery and real loopback HTTP coverage (no paid calls)."""

from __future__ import annotations

import base64
import json
import shutil
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
import requests

from tools.base_tool import ToolStatus
from tools.video import muse2api_video as muse
from tools.video._shared import probe_output as real_probe_output
from tools.video.video_selector import VideoSelector

_REAL_WHICH = shutil.which


class Response:
    def __init__(self, body=None, content=b"video", status=200):
        self.body, self.content, self.status_code = body, content, status

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False

    def json(self):
        return self.body

    def iter_content(self, **_):
        yield self.content


class Session:
    def __init__(self, posts=None, gets=None):
        self.posts = list(posts or [Response({"id": "task_1", "status": "queued"})])
        self.gets = list(gets or [Response({"status": "completed"}), Response()])
        self.headers, self.calls = {}, []
        self.trust_env = True

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False

    def _next(self, method, url, options, queue):
        self.calls.append((method, url, options))
        response = queue.pop(0)
        if isinstance(response, Exception):
            raise response
        return response

    def post(self, url, **kwargs):
        return self._next("POST", url, kwargs, self.posts)

    def get(self, url, **kwargs):
        return self._next("GET", url, kwargs, self.gets)


@pytest.fixture(autouse=True)
def configured(monkeypatch):
    monkeypatch.setenv("MUSE2API_BASE_URL", "http://127.0.0.1:18610/v1/")
    monkeypatch.setenv("MUSE2API_KEY", "test-muse-key")
    monkeypatch.setattr(muse.shutil, "which", lambda name: "ffprobe" if name == "ffprobe" else _REAL_WHICH(name))
    monkeypatch.setattr(muse, "probe_output", lambda path: {
        "file_size_bytes": path.stat().st_size, "video_width": 1280,
        "video_height": 720, "duration_seconds": 6.0,
    })


def run(tmp_path, monkeypatch, session=None, **overrides):
    session = session or Session()
    monkeypatch.setattr(muse.requests, "Session", lambda: session)
    inputs = {"prompt": "A paper boat on a pond", "output_path": str(tmp_path / "scene.mp4"), **overrides}
    return muse.Muse2APIVideo().execute(inputs), session, inputs


def test_discovery_and_exact_model_route():
    from tools.tool_registry import ToolRegistry
    registry = ToolRegistry()
    registry.discover("tools.video.muse2api_video")
    tool = registry.get("muse2api_video")
    assert tool is not None and tool.provider == "muse2api"
    assert tool.capability == "video_generation"
    assert VideoSelector()._filter_candidates({"preferred_tool": tool.name, "model": "muse-video"}, [tool]) == [tool]
    assert VideoSelector()._filter_candidates({"model": "sora-2"}, [tool]) == []
    assert "image_url" not in tool.input_schema["properties"]
    assert tool.retry_policy.max_retries == 0 and tool.idempotency_key_fields == []
    assert tool.supports["native_audio"] is False
    assert not tool.is_operation_available("video_edit")


def test_status_only_checks_configuration_and_dependencies(monkeypatch):
    tool = muse.Muse2APIVideo()
    assert tool.get_status() == ToolStatus.AVAILABLE
    monkeypatch.delenv("MUSE2API_KEY")
    assert tool.get_status() == ToolStatus.UNAVAILABLE
    monkeypatch.setenv("MUSE2API_KEY", "test-muse-key")
    monkeypatch.setattr(muse.shutil, "which", lambda _: None)
    assert tool.get_status() == ToolStatus.UNAVAILABLE


@pytest.mark.parametrize("base", ["", "ftp://example.test", "http://example.test?token=x", "http://example.test/path", "http://user:secret@example.test", "http://:secret@example.test", "http://example.test:bad"])
def test_invalid_endpoint_is_unavailable_without_network(monkeypatch, base):
    monkeypatch.setenv("MUSE2API_BASE_URL", base)
    assert muse.Muse2APIVideo().get_status() == ToolStatus.UNAVAILABLE


@pytest.mark.parametrize("duration", [1, "6", "8s", 12])
def test_duration_mapping(duration):
    result = muse.Muse2APIVideo()._build_payload({"prompt": "p", "duration": duration})
    assert result["duration"] == int(str(duration).removesuffix("s"))
    assert "seconds" not in result and result["model"] == "muse-video"


@pytest.mark.parametrize("override", [
    {"duration": 0}, {"duration": True}, {"duration": 2.5}, {"duration": "-1"},
    {"duration": 6, "seconds": "8"}, {"prompt": " "}, {"model": "sora-2"},
    {"aspect_ratio": "1:1"}, {"size": "720x1280", "aspect_ratio": "16:9"},
    {"size": "bad"}, {"last_image_path": "tail.png"}, {"generate_audio": False},
    {"operation": "video_edit"}, {"operation": "image_to_video"},
    {"reference_image_paths": "not-a-list"}, {"reference_image_urls": ["file:///private"]},
    {"reference_image_urls": ["data:image/png;base64,%%%"]},
    {"reference_image_urls": ["https://example.test/a.png"] * 11, "operation": "reference_to_video"},
])
def test_invalid_inputs_fail_before_submission(tmp_path, monkeypatch, override):
    session = Session()
    result, _, _ = run(tmp_path, monkeypatch, session, **override)
    assert not result.success and session.calls == []
    assert not list(tmp_path.glob("*.muse2api-job.json"))


def test_seconds_alias_size_and_optional_prompt_hints():
    payload = muse.Muse2APIVideo()._build_payload({"prompt": " p ", "seconds": "8", "size": "720x1280", "resolution": "720p", "extra": "slow camera"})
    assert payload == {"model": "muse-video", "prompt": "p", "duration": 8, "size": "720x1280", "aspect_ratio": "9:16", "resolution": "720p", "extra": "slow camera"}


def test_mixed_local_and_url_references(tmp_path):
    fields = {}
    for kind, suffix in (("image", ".png"), ("video", ".mp4"), ("audio", ".wav")):
        path = tmp_path / (kind + suffix)
        path.write_bytes(kind.encode())
        fields[f"reference_{kind}_paths"] = [str(path)]
    payload = muse.Muse2APIVideo()._build_payload({"prompt": "p", "operation": "reference_to_video", **fields})
    for kind, target in (("image", "images"), ("video", "videos"), ("audio", "audios")):
        assert payload[target][0].startswith(f"data:{kind}/")
        assert base64.b64decode(payload[target][0].split(",", 1)[1]) == kind.encode()


def test_material_type_and_size_limits(tmp_path):
    path = tmp_path / "reference.png"
    with path.open("wb") as stream:
        stream.truncate(40 * 1024 * 1024 + 1)
    with pytest.raises(ValueError, match="40 MiB"):
        muse.Muse2APIVideo()._build_payload({"prompt": "p", "reference_image_path": str(path)})
    with pytest.raises(ValueError, match="base64 audio"):
        muse.Muse2APIVideo()._build_payload({"prompt": "p", "reference_audio_urls": ["data:image/png;base64,eA=="]})


def test_processing_is_polled_and_download_is_authenticated(tmp_path, monkeypatch):
    session = Session(gets=[Response({"status": "queued"}), Response({"status": "processing"}), Response({"status": "completed"}), Response(content=b"mp4")])
    result, _, inputs = run(tmp_path, monkeypatch, session, poll_interval_seconds=0.1)
    assert result.success, result.error
    assert Path(result.data["output"]).read_bytes() == b"mp4"
    assert result.data["task_id"] == "task_1" and result.cost_usd is None
    assert result.data["cost_status"] == "unquoted"
    assert [c[0] for c in session.calls] == ["POST", "GET", "GET", "GET", "GET"]
    assert session.calls[0][2]["json"]["duration"] == 6
    assert all(call[2]["allow_redirects"] is False for call in session.calls)
    assert session.calls[-1][1].endswith("/v1/videos/task_1/content")
    assert session.headers == {"Authorization": "Bearer test-muse-key"}
    assert session.trust_env is False
    saved = Path(str(inputs["output_path"]) + ".muse2api-job.json").read_text()
    assert "test-muse-key" not in saved and "paper boat" not in saved
    assert json.loads(saved)["status"] == "completed"
    assert not Path(inputs["output_path"] + ".part").exists()


def test_download_failure_resumes_without_another_post(tmp_path, monkeypatch):
    result, session, inputs = run(tmp_path, monkeypatch, Session(gets=[Response({"status": "completed"}), Response(status=404)]))
    assert not result.success and result.data["resume_job"]["task_id"] == "task_1"
    session.gets = [Response({"status": "completed"}), Response(content=b"retry-download")]
    resumed = muse.Muse2APIVideo().execute(inputs)
    assert resumed.success, resumed.error
    assert len([c for c in session.calls if c[0] == "POST"]) == 1
    assert Path(resumed.data["output"]).read_bytes() == b"retry-download"


def test_poll_error_retains_resume_and_does_not_reopen_references(tmp_path, monkeypatch):
    source = tmp_path / "ref.png"
    source.write_bytes(b"image")
    result, session, inputs = run(tmp_path, monkeypatch, Session(gets=[requests.Timeout("network interrupted")]), reference_image_path=str(source))
    assert not result.success and result.data["resume_job"]["task_id"] == "task_1"
    source.unlink()
    session.gets = [Response({"status": "completed"}), Response()]
    resumed = muse.Muse2APIVideo().execute(inputs)
    assert resumed.success, resumed.error
    assert len([c for c in session.calls if c[0] == "POST"]) == 1


def test_poll_timeout_and_resume_only_inputs(tmp_path, monkeypatch):
    def timeout(fetch, **_):
        assert fetch()["status"] == "processing"
        raise TimeoutError("pending; resume this job")
    original_poll = muse.poll
    monkeypatch.setattr(muse, "poll", timeout)
    result, session, inputs = run(tmp_path, monkeypatch, Session(gets=[Response({"status": "processing"})]))
    assert not result.success and "resume" in result.error
    monkeypatch.setattr(muse, "poll", original_poll)
    session.gets = [Response({"status": "completed"}), Response()]
    resumed = muse.Muse2APIVideo().execute({"output_path": inputs["output_path"], "resume_job": result.data["resume_job"]})
    assert resumed.success, resumed.error
    assert len([c for c in session.calls if c[0] == "POST"]) == 1


@pytest.mark.parametrize("post", [requests.Timeout("lost response"), Response({}), Response([], status=200), Response(status=307), Response(status=401)])
def test_unknown_submission_is_never_repeated(tmp_path, monkeypatch, post):
    result, session, inputs = run(tmp_path, monkeypatch, Session(posts=[post]))
    assert not result.success and result.data["submission_state"] == "unknown"
    again = muse.Muse2APIVideo().execute(inputs)
    assert not again.success and "resubmission" in again.error
    assert len(session.calls) == 1


@pytest.mark.parametrize("change", [{"prompt": "different"}, {"duration": 10}, {"model": "sora-2"}])
def test_changed_resume_inputs_are_rejected(tmp_path, monkeypatch, change):
    result, session, inputs = run(tmp_path, monkeypatch, Session(gets=[requests.Timeout("wait interrupted")]))
    count = len(session.calls)
    again = muse.Muse2APIVideo().execute({**inputs, **change})
    assert not again.success and len(session.calls) == count


def test_resume_service_mismatch_and_invalid_task_id(tmp_path, monkeypatch):
    result, session, inputs = run(tmp_path, monkeypatch, Session(gets=[requests.Timeout("wait interrupted")]))
    count = len(session.calls)
    for changes in ({"base_url": "http://other.test"}, {"provider": "openai"}, {"task_id": "../secret"}):
        again = muse.Muse2APIVideo().execute({"output_path": inputs["output_path"], "resume_job": {**result.data["resume_job"], **changes}})
        assert not again.success and len(session.calls) == count


def test_invalid_media_preserves_existing_output(tmp_path, monkeypatch):
    result, session, inputs = run(tmp_path, monkeypatch, Session(gets=[requests.Timeout("wait interrupted")]))
    Path(inputs["output_path"]).write_bytes(b"existing-video")
    monkeypatch.setattr(muse, "probe_output", lambda _: {"file_size_bytes": 4})
    session.gets = [Response({"status": "completed"}), Response(content=b"html")]
    again = muse.Muse2APIVideo().execute(inputs)
    assert not again.success and "probeable" in again.error
    assert Path(inputs["output_path"]).read_bytes() == b"existing-video"
    assert not Path(inputs["output_path"] + ".part").exists()


def test_existing_unowned_output_is_not_overwritten(tmp_path, monkeypatch):
    (tmp_path / "scene.mp4").write_bytes(b"user-video")
    result, session, _ = run(tmp_path, monkeypatch)
    assert not result.success and session.calls == []
    assert (tmp_path / "scene.mp4").read_bytes() == b"user-video"


def test_failed_and_unknown_statuses_are_not_downloaded(tmp_path, monkeypatch):
    for index, state in enumerate(("failed", "expired", "new-status")):
        result, session, _ = run(tmp_path, monkeypatch, Session(gets=[Response({"status": state, "error": "Bearer sensitive-value test-muse-key"})]), output_path=str(tmp_path / f"{index}.mp4"))
        assert not result.success and len(session.calls) == 2
        assert "test-muse-key" not in result.error and "sensitive-value" not in result.error


def test_preexisting_checkpoint_prevents_concurrent_submission(tmp_path, monkeypatch):
    job_path = tmp_path / "scene.mp4.muse2api-job.json"
    job_path.write_text(json.dumps({"provider": "muse2api", "model": "muse-video", "base_url": "http://127.0.0.1:18610", "submission_state": "unknown"}))
    result, session, _ = run(tmp_path, monkeypatch)
    assert not result.success and session.calls == []


@pytest.mark.parametrize("override", [{"duration": 99}, {"image_url": "https://example.test/other.png"}, {"operation": "text_to_video"}, {"resolution": "1080p"}])
def test_resume_without_prompt_rejects_generation_overrides(tmp_path, monkeypatch, override):
    result, session, inputs = run(tmp_path, monkeypatch, Session(gets=[requests.Timeout("wait interrupted")]))
    count = len(session.calls)
    saved = Path(result.data["job_path"]).read_bytes()
    again = muse.Muse2APIVideo().execute({"output_path": inputs["output_path"], **override})
    assert not again.success and "original prompt" in again.error
    assert len(session.calls) == count
    assert Path(result.data["job_path"]).read_bytes() == saved


@pytest.mark.parametrize("change", [{"base_url": "http://other.test"}, {"model": "other-model"}, {"provider": "other-provider"}, {"input_hash": "other-hash"}])
def test_explicit_resume_cannot_override_conflicting_disk_checkpoint(tmp_path, monkeypatch, change):
    result, session, inputs = run(tmp_path, monkeypatch, Session(gets=[requests.Timeout("wait interrupted")]))
    path = Path(result.data["job_path"])
    path.write_text(json.dumps({**result.data["resume_job"], **change}))
    saved, count = path.read_bytes(), len(session.calls)
    again = muse.Muse2APIVideo().execute({"output_path": inputs["output_path"], "resume_job": result.data["resume_job"]})
    assert not again.success and len(session.calls) == count
    assert path.read_bytes() == saved


def test_upstream_failure_details_are_not_exposed(tmp_path, monkeypatch):
    secret_url = "https://example.test/media.mp4?token=synthetic-signature"
    result, _, _ = run(tmp_path, monkeypatch, Session(gets=[Response({"status": "failed", "error": secret_url})]))
    assert not result.success and "failed" in result.error
    assert secret_url not in result.error and "token=" not in result.error
    assert result.data["resume_job"]["task_id"] == "task_1"
    assert "token=" not in Path(result.data["job_path"]).read_text()


def test_selector_image_url_alias_is_normalized_and_fingerprinted(tmp_path, monkeypatch):
    session = Session()
    monkeypatch.setattr(muse.requests, "Session", lambda: session)
    monkeypatch.setattr(VideoSelector, "_providers", lambda _: [muse.Muse2APIVideo()])
    monkeypatch.setattr("tools.video._shared.upload_image_fal", lambda *_: pytest.fail("Unexpected Fal upload"))
    args = {"prompt": "p", "model": "muse-video", "preferred_tool": "muse2api_video",
            "image_url": "data:image/png;base64,eA==", "output_path": str(tmp_path / "alias.mp4")}
    result = VideoSelector().execute(args)
    assert result.success, result.error
    assert session.calls[0][2]["json"]["images"] == [args["image_url"]]
    count = len(session.calls)
    changed = VideoSelector().execute({**args, "image_url": "data:image/png;base64,eQ=="})
    assert not changed.success and "inputs differ" in changed.error
    assert len(session.calls) == count


def test_requested_specification_mismatches_are_reported(tmp_path, monkeypatch):
    result, _, _ = run(tmp_path, monkeypatch, duration=8, size="720x1280", aspect_ratio="9:16")
    assert result.success, result.error
    assert result.data["requested_specs"]["duration"] == 8
    assert result.data["duration_seconds"] == 6
    assert len(result.data["spec_warnings"]) == 3


@pytest.mark.parametrize("operation", ["text_to_video", "image_to_video", "reference_to_video", "video_to_video_reference"])
def test_real_loopback_http_selector_and_ffprobe(tmp_path, monkeypatch, operation):
    """Exercise real requests, JSON/auth, processing, binary download and ffprobe."""
    ffmpeg, ffprobe = _REAL_WHICH("ffmpeg"), _REAL_WHICH("ffprobe")
    if not ffmpeg or not ffprobe:
        pytest.skip("ffmpeg and ffprobe are required for the loopback integration check")
    monkeypatch.setattr(muse.shutil, "which", _REAL_WHICH)
    monkeypatch.setattr(muse, "probe_output", real_probe_output)
    fixture = tmp_path / "fixture.mp4"
    subprocess.run([ffmpeg, "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i", "color=c=navy:s=64x36:r=4", "-t", "0.5", "-an", "-c:v", "mpeg4", "-threads", "1", str(fixture)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=15)
    content = fixture.read_bytes()
    observed = {"post": 0, "poll": 0, "content": 0}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def send(self, body, media="application/json", status=200):
            self.send_response(status)
            self.send_header("Content-Type", media)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            if self.headers.get("Authorization") != "Bearer test-muse-key":
                self.send(b"{}", status=401)
                return
            assert self.path == "/v1/videos"
            assert self.headers["Content-Type"].startswith("application/json")
            observed["payload"] = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            observed["post"] += 1
            self.send(b'{"id":"task_http","status":"queued"}')

        def do_GET(self):
            if self.headers.get("Authorization") != "Bearer test-muse-key":
                self.send(b"{}", status=401)
            elif self.path == "/v1/videos/task_http/content":
                observed["content"] += 1
                self.send(content, "video/mp4")
            elif self.path == "/v1/videos/task_http":
                observed["poll"] += 1
                state = "processing" if observed["poll"] == 1 else "completed"
                self.send(json.dumps({"status": state}).encode())
            else:
                self.send(b"{}", status=404)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        monkeypatch.setenv("MUSE2API_BASE_URL", f"http://127.0.0.1:{server.server_port}")
        tool = muse.Muse2APIVideo()
        monkeypatch.setattr(VideoSelector, "_providers", lambda _: [tool])
        monkeypatch.setattr("tools.video._shared.upload_image_fal", lambda *_: pytest.fail("Muse must not upload to Fal"))
        args = {"preferred_tool": tool.name, "model": "muse-video", "prompt": "offline HTTP validation", "operation": operation,
                "output_path": str(tmp_path / "result.mp4"), "poll_interval_seconds": 0.1, "timeout_seconds": 10}
        if operation in {"image_to_video", "reference_to_video"}:
            image = tmp_path / "input.png"
            image.write_bytes(b"offline-image-reference")
            args["reference_image_path"] = str(image)
        if operation in {"reference_to_video", "video_to_video_reference"}:
            args["reference_video_path"] = str(fixture)
        result = VideoSelector().execute(args)
        assert result.success, result.error
        assert result.data["selected_tool"] == "muse2api_video"
        assert result.data["video_width"] == 64 and result.data["video_height"] == 36
        assert result.data["duration_seconds"] == pytest.approx(0.5)
        assert Path(result.data["output"]).read_bytes() == content
        assert observed["post"] == 1 and observed["poll"] == 2 and observed["content"] == 1
        assert observed["payload"]["duration"] == 6 and "seconds" not in observed["payload"]
        resumed = VideoSelector().execute(args)
        assert resumed.success and observed["post"] == 1
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3)
