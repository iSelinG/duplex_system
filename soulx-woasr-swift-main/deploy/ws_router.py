"""Ultra-low-overhead least-connections WebSocket router across NPU workers (cards 4, 5, 6),
with CORS support, Web API Documentation UI (/), and curated demo WAV endpoints.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import uvicorn
import websockets
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("soulx_vad_router")

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
DOCS_HTML_PATH = WORKSPACE_ROOT / "docs" / "api_docs.html"
DEMO_HTML_PATH = WORKSPACE_ROOT / "docs" / "web_demo.html"

DEMO_WAV_ALLOWLIST = {
    "complete_real_002.wav": WORKSPACE_ROOT
    / "data/Easy-Turn-Testset/testset/complete/real/complete_real_002.wav",
    "complete_real_003.wav": WORKSPACE_ROOT
    / "data/Easy-Turn-Testset/testset/complete/real/complete_real_003.wav",
    "complete_real_004.wav": WORKSPACE_ROOT
    / "data/Easy-Turn-Testset/testset/complete/real/complete_real_004.wav",
    "incomplete_real_001.wav": WORKSPACE_ROOT
    / "data/Easy-Turn-Testset/testset/incomplete/real/incomplete_real_001.wav",
    "incomplete_real_002.wav": WORKSPACE_ROOT
    / "data/Easy-Turn-Testset/testset/incomplete/real/incomplete_real_002.wav",
    "incomplete_real_004.wav": WORKSPACE_ROOT
    / "data/Easy-Turn-Testset/testset/incomplete/real/incomplete_real_004.wav",
}


@dataclass
class Backend:
    name: str
    host: str
    port: int
    active: int = 0

    @property
    def health_url(self) -> str:
        return f"http://{self.host}:{self.port}/health"

    def ws_url(self, path: str, query: str) -> str:
        base = f"ws://{self.host}:{self.port}{path}"
        return f"{base}?{query}" if query else base


def fetch_health_sync(url: str, timeout: float = 1.5) -> dict:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except Exception as exc:
        return {"status": "down", "error": str(exc)}


def build_router_app(backends: list[Backend]) -> FastAPI:
    app = FastAPI(title="SoulX Streaming Semantic VAD API & Router")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    rr_cursor = 0

    def pick_backend() -> Backend:
        nonlocal rr_cursor
        n = len(backends)
        ordered = [backends[(rr_cursor + i) % n] for i in range(n)]
        chosen = min(ordered, key=lambda b: b.active)
        rr_cursor = (backends.index(chosen) + 1) % n
        return chosen

    @app.get("/", response_class=HTMLResponse)
    @app.get("/api-docs", response_class=HTMLResponse)
    async def api_docs_page():
        if not DOCS_HTML_PATH.is_file():
            raise HTTPException(status_code=404, detail="api_docs.html not found")
        return HTMLResponse(DOCS_HTML_PATH.read_text(encoding="utf-8"))

    @app.get("/demo", response_class=HTMLResponse)
    async def web_demo_page():
        if not DEMO_HTML_PATH.is_file():
            raise HTTPException(status_code=404, detail="web_demo.html not found")
        return HTMLResponse(DEMO_HTML_PATH.read_text(encoding="utf-8"))

    @app.get("/api/demo-wavs")
    async def list_demo_wavs():
        items = []
        for name, path in DEMO_WAV_ALLOWLIST.items():
            if path.is_file():
                label = name.split("_")[0]
                items.append(
                    {
                        "name": name,
                        "label": label,
                        "size_bytes": path.stat().st_size,
                        "url": f"/api/demo-wavs/{name}",
                    }
                )
        return JSONResponse({"wavs": items})

    @app.get("/api/demo-wavs/{name}")
    async def get_demo_wav(name: str):
        path = DEMO_WAV_ALLOWLIST.get(name)
        if path is None or not path.is_file():
            raise HTTPException(status_code=404, detail="Demo WAV not found")
        return FileResponse(str(path), media_type="audio/wav", filename=name)

    @app.get("/health")
    async def health():
        results = await asyncio.gather(
            *(asyncio.to_thread(fetch_health_sync, b.health_url) for b in backends)
        )
        ok_count = sum(1 for r in results if r.get("status") == "ok")
        total_sessions = sum(b.active for b in backends)
        first_ok = next((r for r in results if r.get("status") == "ok"), {})
        return JSONResponse(
            {
                "status": "ok"
                if ok_count == len(backends)
                else ("degraded" if ok_count > 0 else "down"),
                "workers_ready": ok_count,
                "workers_total": len(backends),
                "active_sessions": total_sessions,
                "ascend_rt_visible_devices": os.environ.get("ASCEND_RT_VISIBLE_DEVICES"),
                "whisper_graph": first_ok.get("whisper_graph"),
                "codebook_sha256": first_ok.get("codebook_sha256"),
                "codebook_verified": first_ok.get("codebook_verified"),
                "encoder_dtype": first_ok.get("encoder_dtype"),
                "dtype": first_ok.get("dtype"),
                "checkpoint": first_ok.get("checkpoint"),
                "fsm_table": first_ok.get("fsm_table"),
                "default_config": first_ok.get("default_config"),
                "qwen_graph_slots_total": sum(
                    int(r.get("qwen_graph_slots_total") or 0) for r in results if r.get("status") == "ok"
                ),
                "qwen_graph_slots_free": sum(
                    int(r.get("qwen_graph_slots_free") or 0) for r in results if r.get("status") == "ok"
                ),
                "workers": [
                    {
                        "name": b.name,
                        "port": b.port,
                        "router_active": b.active,
                        "status": r.get("status"),
                        "device": r.get("decoder_device"),
                        "whisper_graph": r.get("whisper_graph"),
                        "qwen_graph_slots_free": r.get("qwen_graph_slots_free"),
                        "qwen_graph_slots_total": r.get("qwen_graph_slots_total"),
                        "active_sessions": r.get("active_sessions"),
                    }
                    for b, r in zip(backends, results)
                ],
            }
        )

    async def proxy_ws(client_ws: WebSocket):
        await client_ws.accept()
        backend = pick_backend()
        backend.active += 1
        path = client_ws.url.path
        query = client_ws.url.query
        target_url = backend.ws_url(path, query)
        logger.info("Routing WS %s -> %s (active=%d)", path, backend.name, backend.active)

        try:
            async with websockets.connect(
                target_url, max_size=None, ping_interval=None
            ) as upstream:

                async def client_to_upstream():
                    while True:
                        msg = await client_ws.receive()
                        if msg["type"] == "websocket.disconnect":
                            await upstream.close()
                            break
                        if msg.get("bytes") is not None:
                            await upstream.send(msg["bytes"])
                        elif msg.get("text") is not None:
                            await upstream.send(msg["text"])

                async def upstream_to_client():
                    async for data in upstream:
                        if isinstance(data, bytes):
                            await client_ws.send_bytes(data)
                        else:
                            await client_ws.send_text(data)

                t1 = asyncio.create_task(client_to_upstream())
                t2 = asyncio.create_task(upstream_to_client())
                done, pending = await asyncio.wait(
                    {t1, t2}, return_when=asyncio.FIRST_COMPLETED
                )
                for p in pending:
                    p.cancel()
                for d in done:
                    exc = d.exception()
                    if exc is not None and not isinstance(
                        exc, (WebSocketDisconnect, websockets.ConnectionClosed)
                    ):
                        raise exc
        except (WebSocketDisconnect, websockets.ConnectionClosed):
            pass
        except Exception as exc:
            logger.warning("Proxy error on %s: %s", backend.name, exc)
            try:
                await client_ws.send_json({"type": "error", "message": f"Backend error: {exc}"})
            except Exception:
                pass
        finally:
            backend.active -= 1

    app.add_api_websocket_route("/ws", proxy_ws)
    app.add_api_websocket_route("/turn", proxy_ws)
    return app


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="SoulX Semantic VAD Multi-Worker WS Router")
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument(
        "--backends",
        required=True,
        help="Comma-separated list of name=host:port entries",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    backends: list[Backend] = []
    for entry in args.backends.split(","):
        entry = entry.strip()
        if not entry:
            continue
        name, hp = entry.split("=", 1)
        host, port_s = hp.rsplit(":", 1)
        backends.append(Backend(name=name, host=host, port=int(port_s)))
    if not backends:
        raise ValueError("No backends configured")
    app = build_router_app(backends)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
