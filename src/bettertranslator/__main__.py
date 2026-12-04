from __future__ import annotations

import argparse
import ctypes
import importlib
import importlib.util
import json
import logging
import os
import socket
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any

import uvicorn

from bettertranslator import __version__
from bettertranslator.api import create_app
from bettertranslator.config import log_dir
from bettertranslator.logging_setup import setup_logging
from bettertranslator.security import API_TOKEN_HEADER
from bettertranslator.services.llm_contract import LineInput
from bettertranslator.services.phrase_segmentation import PhraseSegmenter
from bettertranslator.services.tokenizer import tokenize_line

logger = logging.getLogger(__name__)

Thread = threading.Thread

SELF_TEST_PHRASE = "The system uses a convolutional neural network to extract features"
SELF_TEST_TECHNICAL_TERM = "convolutional neural network"
SELF_TEST_OPTIONAL_WORD = "to"
PHRASE_READY_TIMEOUT = 30.0

REQUIRED_MODULES = [
    "fastapi",
    "uvicorn",
    "webview",
    "pymupdf",
    "rapidocr",
    "onnxruntime",
    "openai",
]

# spaCy and its model are intentionally not required: phrase segmentation falls
# back to the deterministic tokenizer when the model is unavailable.
PHRASE_MODEL_MODULE = "en_core_web_sm"
_find_spec = importlib.util.find_spec


def preflight() -> list[str]:
    missing = []
    for name in REQUIRED_MODULES:
        if _find_spec(name) is None:
            missing.append(name)
    return missing


def preflight_warnings() -> list[str]:
    """Return non-fatal startup warnings (a missing phrase model is not fatal)."""
    if _find_spec(PHRASE_MODEL_MODULE) is None:
        return [f"缺少 spaCy 模型 {PHRASE_MODEL_MODULE}，短语分割将使用回退引擎。"]
    return []


def bind_socket(host: str = "127.0.0.1") -> socket.socket:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind((host, 0))
    sock.setblocking(False)
    return sock


def wait_for_server(host: str, port: int, timeout: float = 5.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            with socket.create_connection((host, port), timeout=0.2):
                return True
        except OSError:
            time.sleep(0.05)
    return False


def _kernel32() -> Any:
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CreateMutexW.argtypes = [ctypes.c_void_p, ctypes.c_bool, ctypes.c_wchar_p]
    kernel32.CreateMutexW.restype = ctypes.c_void_p
    kernel32.CloseHandle.argtypes = [ctypes.c_void_p]
    kernel32.CloseHandle.restype = ctypes.c_bool
    return kernel32


def acquire_single_instance() -> object | None:
    if os.name != "nt":
        return object()
    name = os.environ.get("BETTERTRANSLATOR_INSTANCE_NAME", "BetterTranslatorMutex")
    kernel32 = _kernel32()
    handle = kernel32.CreateMutexW(None, False, name)
    if not handle:
        raise ctypes.WinError(ctypes.get_last_error())
    if ctypes.get_last_error() == 183:  # ERROR_ALREADY_EXISTS
        kernel32.CloseHandle(handle)
        return None
    return handle


def release_single_instance(handle: object | None) -> None:
    if os.name != "nt" or handle is None:
        return
    kernel32 = _kernel32()
    try:
        if not kernel32.CloseHandle(handle):
            logger.debug("关闭单实例句柄失败：%s", ctypes.get_last_error())
    except (ctypes.ArgumentError, TypeError):
        logger.debug("单实例句柄无效", exc_info=True)


def show_fatal(message: str) -> None:
    logger.error(message)
    if os.name == "nt":
        try:
            user32 = ctypes.WinDLL("user32", use_last_error=True)
            user32.MessageBoxW.argtypes = [
                ctypes.c_void_p,
                ctypes.c_wchar_p,
                ctypes.c_wchar_p,
                ctypes.c_uint,
            ]
            user32.MessageBoxW.restype = ctypes.c_int
            user32.MessageBoxW(None, message, "BetterTranslator", 0x10)
        except Exception:  # noqa: BLE001
            pass


def _probe_phrase_segmentation(segmenter: Any) -> bool:
    """Segment the self-test sentence and verify the required properties."""

    segmenter.start_background()
    # A missing model or a readiness timeout locks the deterministic fallback
    # engine; the probe intentionally proceeds so fallback-only installs pass.
    segmenter.wait_ready(PHRASE_READY_TIMEOUT)
    line = LineInput(
        id=0,
        text=SELF_TEST_PHRASE,
        tokens=tokenize_line(SELF_TEST_PHRASE),
    )
    chunks = segmenter.segment_lines([line])[0].chunks
    if not chunks:
        return False
    cursor = 0
    for chunk in chunks:
        if not chunk.text or chunk.end <= chunk.start or chunk.start < cursor:
            return False
        if SELF_TEST_PHRASE[chunk.start : chunk.end] != chunk.text:
            return False
        if SELF_TEST_PHRASE[cursor : chunk.start].strip():
            return False
        cursor = chunk.end
    if SELF_TEST_PHRASE[cursor:].strip():
        return False
    if not any(SELF_TEST_TECHNICAL_TERM in chunk.text for chunk in chunks):
        return False
    return any(chunk.text == SELF_TEST_OPTIONAL_WORD and chunk.gloss_optional for chunk in chunks)


def _self_test_checks(*, segmenter: PhraseSegmenter | None = None) -> dict[str, Any]:
    """Run all launcher probes, returning the checks and segmentation engine."""

    uvicorn_logger = logging.getLogger("uvicorn.error")
    previous_level = uvicorn_logger.level
    uvicorn_logger.setLevel(logging.WARNING)
    checks: dict[str, bool] = {
        "server_started": False,
        "health": False,
        "static": False,
        "phrase_segmentation": False,
    }
    engine = "unknown"
    server: uvicorn.Server | None = None
    thread: threading.Thread | None = None
    sock: socket.socket | None = None
    started = False
    active_segmenter: Any | None = None
    # Injected segmenters belong to the caller (a test fixture); only the
    # default process-level segmenter is closed here.
    owns_segmenter = segmenter is None
    try:
        try:
            sock = bind_socket()
            port = int(sock.getsockname()[1])
            app = create_app(phrase_segmenter=segmenter)
            active_segmenter = getattr(app.state, "phrase_segmenter", None)
            if active_segmenter is not None:
                try:
                    checks["phrase_segmentation"] = _probe_phrase_segmentation(active_segmenter)
                except Exception:
                    logger.exception("自检探针失败：短语分割")
                engine = getattr(active_segmenter, "engine", "unknown")
            server = uvicorn.Server(
                uvicorn.Config(app, host="127.0.0.1", port=port, log_config=None)
            )
            thread = Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
            thread.start()
            started = True
            checks["server_started"] = wait_for_server("127.0.0.1", port, 15)
            if checks["server_started"]:
                try:
                    request = urllib.request.Request(
                        f"http://127.0.0.1:{port}/api/health",
                        headers={API_TOKEN_HEADER: app.state.api_token},
                    )
                    with urllib.request.urlopen(request, timeout=5) as response:
                        checks["health"] = json.loads(response.read()).get("ok") is True
                except Exception:
                    logger.exception("自检探针失败：/api/health")
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=5) as response:
                        checks["static"] = b"BetterTranslator" in response.read()
                except Exception:
                    logger.exception("自检探针失败：/")
        except Exception:
            logger.exception("自检启动失败")
    finally:
        if server is not None:
            server.should_exit = True
        if thread is not None and started:
            thread.join(timeout=5)
        if sock is not None and not started:
            sock.close()
        if owns_segmenter and active_segmenter is not None:
            try:
                active_segmenter.close()
            except Exception:
                logger.exception("关闭短语分割器失败")
        uvicorn_logger.setLevel(previous_level)
    return {"checks": checks, "segmentation_engine": engine}


def run_self_test(report_path: Path | None, *, segmenter: PhraseSegmenter | None = None) -> int:
    result = _self_test_checks(segmenter=segmenter)
    checks: dict[str, bool] = result["checks"]
    ok = all(checks.values())
    report = {
        "ok": ok,
        "version": __version__,
        "checks": checks,
        "segmentation_engine": result["segmentation_engine"],
    }
    if report_path is not None:
        try:
            report_path.parent.mkdir(parents=True, exist_ok=True)
            report_path.write_text(
                json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
            )
        except OSError:
            logger.exception("无法写入自检报告：%s", report_path)
            return 1
    return 0 if ok else 1


def run_gui(debug: bool = False) -> int:
    missing = preflight()
    if missing:
        show_fatal(
            "缺少依赖：" + ", ".join(missing) + "\n"
            "请重新安装，或查看 README 的安装说明。\n"
            f"日志：{log_dir() / 'app.log'}"
        )
        return 1

    for message in preflight_warnings():
        logger.warning("%s", message)

    import webview

    sock = bind_socket()
    started = False
    thread: threading.Thread | None = None
    segmenter: Any | None = None
    try:
        try:
            port = int(sock.getsockname()[1])
            app = create_app()
            # The launcher owns the default process-level segmenter: start its
            # model load in the background without blocking the window, and
            # close it on exit. Fake apps may omit the attribute.
            segmenter = getattr(app.state, "phrase_segmenter", None)
            if segmenter is not None:
                segmenter.start_background()
            server = uvicorn.Server(
                uvicorn.Config(app, host="127.0.0.1", port=port, log_config=None)
            )
            thread = Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
            thread.start()
            started = True
        finally:
            if not started:
                sock.close()
        assert thread is not None
        if not wait_for_server("127.0.0.1", port, timeout=15):
            server.should_exit = True
            thread.join(timeout=5)
            raise RuntimeError("本地服务启动失败")
        window = webview.create_window(
            "BetterTranslator",
            f"http://127.0.0.1:{port}/#token={app.state.api_token}",
            width=1320,
            height=880,
            min_size=(980, 640),
        )
        window.events.closed += lambda: setattr(server, "should_exit", True)
        webview.start(debug=debug)
        server.should_exit = True
        thread.join(timeout=5)
        return 0
    finally:
        if segmenter is not None:
            segmenter.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="bettertranslator")
    parser.add_argument(
        "--version",
        action="version",
        version=f"BetterTranslator {__version__}",
    )
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--report", type=Path, default=None)
    parser.add_argument("--console", action="store_true")
    args = parser.parse_args(argv)

    if args.report is not None and not args.self_test:
        parser.error("--report 只能与 --self-test 一起使用")

    try:
        setup_logging()
    except Exception:
        logger.exception("日志初始化失败")
        show_fatal(f"无法初始化日志。\n日志目录：{log_dir()}")
        return 1

    if args.self_test:
        try:
            return run_self_test(args.report)
        except Exception as exc:
            logger.exception("自检失败")
            show_fatal(f"自检失败：{exc}\n日志：{log_dir() / 'app.log'}")
            return 1

    handle: object | None = None
    try:
        handle = acquire_single_instance()
        if handle is None:
            show_fatal("BetterTranslator 已在运行。")
            return 1
        return run_gui(debug=args.console)
    except Exception as exc:
        logger.exception("启动失败")
        show_fatal(
            f"启动失败：{exc}\n"
            "若提示 WebView2 相关错误，请安装 Microsoft Edge WebView2 Runtime。\n"
            f"日志：{log_dir() / 'app.log'}"
        )
        return 1
    finally:
        if handle is not None:
            release_single_instance(handle)


if __name__ == "__main__":
    raise SystemExit(main())
