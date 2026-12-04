import json
import logging
import socket
import sys
import threading
import time
import types

import pytest
from fastapi import FastAPI

from bettertranslator import __main__ as launcher
from bettertranslator.logging_setup import setup_logging
from tests.conftest import BrokenSegmenter, FakeSegmenter

pytestmark = pytest.mark.enable_socket


def test_bind_socket_returns_listening_capable_socket():
    sock = launcher.bind_socket()
    try:
        port = sock.getsockname()[1]
        assert 1024 <= port <= 65535
    finally:
        sock.close()


def test_wait_for_server_times_out():
    sock = launcher.bind_socket()
    port = sock.getsockname()[1]
    sock.close()
    assert launcher.wait_for_server("127.0.0.1", port, timeout=0.2) is False


def test_wait_for_server_detects_listener():
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.bind(("127.0.0.1", 0))
    server.listen(1)
    port = server.getsockname()[1]
    try:
        assert launcher.wait_for_server("127.0.0.1", port, timeout=1.0) is True
    finally:
        server.close()


def test_preflight_returns_list(monkeypatch):
    monkeypatch.setattr(launcher, "_find_spec", lambda name: object())
    assert launcher.preflight() == []


def test_preflight_reports_missing_module(monkeypatch):
    def find_spec(name):
        return None if name == "webview" else object()

    monkeypatch.setattr(launcher, "_find_spec", find_spec)
    assert launcher.preflight() == ["webview"]


def test_run_gui_reports_missing_dependencies(monkeypatch):
    messages = []
    monkeypatch.setattr(launcher, "preflight", lambda: ["webview"])
    monkeypatch.setattr(launcher, "show_fatal", messages.append)
    assert launcher.run_gui() == 1
    assert "webview" in messages[0]


def test_single_instance_rejects_second_handle(monkeypatch):
    monkeypatch.setenv("BETTERTRANSLATOR_INSTANCE_NAME", "BetterTranslatorTestMutex")
    first = launcher.acquire_single_instance()
    try:
        assert first is not None
        assert launcher.acquire_single_instance() is None
    finally:
        launcher.release_single_instance(first)


def test_release_single_instance_tolerates_invalid_handles():
    launcher.release_single_instance(None)
    launcher.release_single_instance(object())


def test_setup_logging_is_idempotent(monkeypatch, tmp_path):
    monkeypatch.setenv("BETTERTRANSLATOR_CONFIG_DIR", str(tmp_path))
    root = logging.getLogger()
    setup_logging()
    setup_logging()
    assert sum(1 for h in root.handlers if h.__class__.__name__ == "TimedRotatingFileHandler") == 1
    for handler in list(root.handlers):
        if handler.__class__.__name__ == "TimedRotatingFileHandler":
            root.removeHandler(handler)
            handler.close()


def test_run_self_test_writes_report_on_probe_failure(monkeypatch, tmp_path):
    def failing_urlopen(*args, **kwargs):
        raise OSError("probe failed")

    monkeypatch.setattr(launcher.urllib.request, "urlopen", failing_urlopen)
    segmenter = FakeSegmenter()
    report_path = tmp_path / "report.json"
    assert launcher.run_self_test(report_path, segmenter=segmenter) == 1
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["ok"] is False
    assert report["checks"] == {
        "server_started": True,
        "health": False,
        "static": False,
        "phrase_segmentation": True,
    }
    assert report["segmentation_engine"] == "fallback"
    # Injected segmenters are owned by the caller (test fixture), not the launcher.
    assert segmenter.closed is False


def test_run_self_test_handles_thread_start_failure(monkeypatch, tmp_path):
    class FailingThread:
        def __init__(self, *args, **kwargs):
            pass

        def start(self):
            raise RuntimeError("thread start failed")

        def join(self, timeout=None):
            raise RuntimeError("cannot join thread before it is started")

    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    segmenter = FakeSegmenter()
    monkeypatch.setattr(launcher, "bind_socket", lambda: sock)
    monkeypatch.setattr(launcher, "Thread", FailingThread)
    report_path = tmp_path / "report.json"
    try:
        assert launcher.run_self_test(report_path, segmenter=segmenter) == 1
        report = json.loads(report_path.read_text(encoding="utf-8"))
        assert set(report) == {"ok", "version", "checks", "segmentation_engine"}
        assert report["ok"] is False
        assert report["checks"] == {
            "server_started": False,
            "health": False,
            "static": False,
            "phrase_segmentation": True,
        }
        assert report["segmentation_engine"] == "fallback"
        assert segmenter.closed is False
        assert sock.fileno() == -1
    finally:
        if sock.fileno() != -1:
            sock.close()


def test_self_test_phrase_check_passes_with_fake_segmenter(tmp_path):
    segmenter = FakeSegmenter()
    report_path = tmp_path / "report.json"
    code = launcher.run_self_test(report_path, segmenter=segmenter)
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert code == 0
    assert report["checks"]["phrase_segmentation"] is True
    assert report["segmentation_engine"] == "fallback"
    assert segmenter.closed is False


def test_self_test_phrase_check_fails_on_invalid_segmentation(tmp_path):
    segmenter = BrokenSegmenter()
    report_path = tmp_path / "report.json"
    code = launcher.run_self_test(report_path, segmenter=segmenter)
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert code != 0
    assert report["checks"]["phrase_segmentation"] is False
    assert report["segmentation_engine"] == "fallback"
    assert segmenter.closed is False


@pytest.mark.integration
def test_self_test_phrase_check_uses_default_real_model(tmp_path):
    report_path = tmp_path / "report.json"
    code = launcher.run_self_test(report_path)
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert code == 0
    assert report["checks"]["phrase_segmentation"] is True
    assert report["segmentation_engine"] == "spacy"


def test_run_gui_cleans_up_when_server_startup_fails(monkeypatch):
    servers = []

    class FakeServer:
        def __init__(self, config):
            self.config = config
            self.should_exit = False
            self.thread = None
            self.stopped = threading.Event()

        def run(self, sockets=None):
            self.thread = threading.current_thread()
            while not self.should_exit:
                time.sleep(0.01)
            self.stopped.set()

    def make_server(config):
        server = FakeServer(config)
        servers.append(server)
        return server

    app = FastAPI()
    app.state.api_token = "test-token"
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    monkeypatch.setattr(launcher, "preflight", lambda: [])
    monkeypatch.setattr(launcher, "create_app", lambda: app)
    monkeypatch.setattr(launcher, "bind_socket", lambda: sock)
    monkeypatch.setattr(launcher, "wait_for_server", lambda *args, **kwargs: False)
    monkeypatch.setattr(launcher.uvicorn, "Server", make_server)
    monkeypatch.setitem(sys.modules, "webview", types.ModuleType("webview"))
    try:
        with pytest.raises(RuntimeError, match="本地服务启动失败"):
            launcher.run_gui()
        assert len(servers) == 1
        server = servers[0]
        assert server.should_exit is True
        assert server.thread is not None
        assert server.stopped.wait(timeout=5)
        assert not server.thread.is_alive()
    finally:
        sock.close()
        for server in servers:
            server.should_exit = True
            if server.thread is not None:
                server.thread.join(timeout=5)


def test_run_gui_closes_socket_when_thread_start_fails(monkeypatch):
    class FailingThread:
        def __init__(self, *args, **kwargs):
            pass

        def start(self):
            raise RuntimeError("thread start failed")

    class FakeSegmenter:
        def __init__(self):
            self.started = False
            self.closed = False

        def start_background(self):
            self.started = True

        def close(self):
            self.closed = True

    segmenter = FakeSegmenter()
    app = FastAPI()
    app.state.api_token = "test-token"
    app.state.phrase_segmenter = segmenter
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    monkeypatch.setattr(launcher, "preflight", lambda: [])
    monkeypatch.setattr(launcher, "create_app", lambda: app)
    monkeypatch.setattr(launcher, "bind_socket", lambda: sock)
    monkeypatch.setattr(launcher, "Thread", FailingThread)
    monkeypatch.setitem(sys.modules, "webview", types.ModuleType("webview"))
    try:
        with pytest.raises(RuntimeError, match="thread start failed"):
            launcher.run_gui()
        assert sock.fileno() == -1
        assert segmenter.started is True
        assert segmenter.closed is True
    finally:
        if sock.fileno() != -1:
            sock.close()


def test_run_gui_starts_background_and_closes_segmenter(monkeypatch):
    events = []

    class FakeSegmenter:
        def start_background(self):
            events.append("start")

        def close(self):
            events.append("close")

    class FakeSignal:
        def __iadd__(self, handler):
            return self

    class FakeEvents:
        def __init__(self):
            self.closed = FakeSignal()

    class FakeWindow:
        def __init__(self, *args, **kwargs):
            self.events = FakeEvents()

    class FakeServer:
        def __init__(self, config):
            self.should_exit = False
            self.thread = None

        def run(self, sockets=None):
            self.thread = threading.current_thread()
            while not self.should_exit:
                time.sleep(0.01)

    app = FastAPI()
    app.state.api_token = "test-token"
    app.state.phrase_segmenter = FakeSegmenter()
    servers = []

    def make_app():
        events.append("create_app")
        return app

    def make_server(config):
        server = FakeServer(config)
        servers.append(server)
        return server

    webview = types.ModuleType("webview")
    webview.create_window = lambda *args, **kwargs: FakeWindow()
    webview.start = lambda debug=False: None
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    monkeypatch.setattr(launcher, "preflight", lambda: [])
    monkeypatch.setattr(launcher, "create_app", make_app)
    monkeypatch.setattr(launcher, "bind_socket", lambda: sock)
    monkeypatch.setattr(launcher, "wait_for_server", lambda *args, **kwargs: True)
    monkeypatch.setattr(launcher.uvicorn, "Server", make_server)
    monkeypatch.setitem(sys.modules, "webview", webview)
    try:
        assert launcher.run_gui() == 0
        assert events == ["create_app", "start", "close"]
        assert len(servers) == 1
        assert servers[0].should_exit is True
        assert servers[0].thread is not None
        assert not servers[0].thread.is_alive()
    finally:
        sock.close()
        for server in servers:
            server.should_exit = True
            if server.thread is not None:
                server.thread.join(timeout=5)


def test_main_self_test_returns_run_self_test_code(monkeypatch):
    monkeypatch.setattr(launcher, "setup_logging", lambda: None)
    monkeypatch.setattr(launcher, "run_self_test", lambda report: 7)
    assert launcher.main(["--self-test"]) == 7


def test_main_rejects_report_without_self_test(capsys):
    with pytest.raises(SystemExit) as exc:
        launcher.main(["--report", "x.json"])
    assert exc.value.code == 2


def test_main_version_exits_zero(capsys):
    with pytest.raises(SystemExit) as exc:
        launcher.main(["--version"])
    assert exc.value.code == 0
    assert "BetterTranslator" in capsys.readouterr().out
