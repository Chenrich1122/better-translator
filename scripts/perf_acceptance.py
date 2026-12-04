from __future__ import annotations

import argparse
import json
import threading
import time
from pathlib import Path

import httpx
import uvicorn

from bettertranslator.__main__ import bind_socket, wait_for_server
from bettertranslator.api import create_app
from bettertranslator.security import API_TOKEN_HEADER


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pdf", type=Path, required=True)
    parser.add_argument("--page", type=int, default=1)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    app = create_app()
    sock = bind_socket()
    port = int(sock.getsockname()[1])
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_config=None))
    thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
    thread.start()
    if not wait_for_server("127.0.0.1", port, 10):
        raise SystemExit("服务启动失败")
    headers = {API_TOKEN_HEADER: app.state.api_token}
    report: dict = {"page": args.page}
    try:
        with httpx.Client(
            base_url=f"http://127.0.0.1:{port}", headers=headers, timeout=120
        ) as client:
            started = time.perf_counter()
            with args.pdf.open("rb") as handle:
                response = client.post(
                    "/api/documents/upload",
                    files={"file": (args.pdf.name, handle, "application/pdf")},
                )
            response.raise_for_status()
            doc_id = response.json()["doc_id"]
            report["upload_ms"] = round((time.perf_counter() - started) * 1000)

            started = time.perf_counter()
            image = client.get(f"/api/documents/{doc_id}/pages/{args.page}/image")
            image.raise_for_status()
            report["image_ms"] = round((time.perf_counter() - started) * 1000)

            started = time.perf_counter()
            lines = client.get(f"/api/documents/{doc_id}/pages/{args.page}/lines")
            lines.raise_for_status()
            report["lines_ms"] = round((time.perf_counter() - started) * 1000)
            report["lines_from_cache"] = lines.json()["from_cache"]

            started = time.perf_counter()
            first_chunk_ms = None
            done = None
            with client.stream(
                "POST",
                f"/api/documents/{doc_id}/pages/{args.page}/translate",
                json={"granularity": "word", "sentence_translation": False},
            ) as stream:
                if stream.status_code != 200:
                    # httpx streaming responses are unread until read() is called.
                    stream.read()
                    report["translate_skipped"] = stream.text
                else:
                    for line in stream.iter_lines():
                        if line.startswith("event: chunk") and first_chunk_ms is None:
                            first_chunk_ms = round((time.perf_counter() - started) * 1000)
                        if line.startswith("event: done"):
                            done = True
            report["first_chunk_ms"] = first_chunk_ms
            report["translate_total_ms"] = round((time.perf_counter() - started) * 1000)
            report["translate_done"] = bool(done)

            started = time.perf_counter()
            cached = client.get(f"/api/documents/{doc_id}/pages/{args.page}/lines")
            cached.raise_for_status()
            report["cached_lines_ms"] = round((time.perf_counter() - started) * 1000)
            report["cached_lines_from_cache"] = cached.json()["from_cache"]
    finally:
        server.should_exit = True
        thread.join(timeout=5)

    text = json.dumps(report, ensure_ascii=False, indent=2)
    print(text)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
