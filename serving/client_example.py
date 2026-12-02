"""Minimal clients for the SoulX five-state turn API (no auth).

Examples::

    python serving/client_example.py --mode batch --wav sample.wav
    python serving/client_example.py --mode file  --wav sample.wav
    python serving/client_example.py --mode stream --wav sample.wav   # raw PCM
"""

from __future__ import annotations

import argparse
import asyncio
import json
import wave
from pathlib import Path

import requests
import websockets


def read_pcm16(path: Path) -> bytes:
    with wave.open(str(path), "rb") as wav:
        params = (wav.getnchannels(), wav.getsampwidth(), wav.getframerate())
        if params != (1, 2, 16000):
            raise SystemExit(
                f"{path}: expected 16 kHz mono PCM16 WAV, got "
                f"channels={params[0]} width={params[1] * 8}bit rate={params[2]}"
            )
        return wav.readframes(wav.getnframes())


def batch(url: str, wav: Path) -> None:
    with wav.open("rb") as source:
        response = requests.post(
            url.rstrip("/") + "/v1/turn",
            files={"audio": (wav.name, source, "audio/wav")},
            timeout=300,
        )
    response.raise_for_status()
    print(json.dumps(response.json(), ensure_ascii=False, indent=2))


def _ws_base(url: str) -> str:
    return url.replace("http://", "ws://").replace("https://", "wss://").rstrip("/")


async def stream(url: str, wav: Path, chunk_ms: int) -> None:
    """Raw PCM16 chunks over /v1/stream (live-style transport)."""
    ws_url = _ws_base(url) + "/v1/stream"
    pcm = read_pcm16(wav)
    chunk_bytes = max(2, int(16000 * chunk_ms / 1000) * 2)
    async with websockets.connect(ws_url, max_size=None) as websocket:
        print("READY", json.dumps(json.loads(await websocket.recv()), ensure_ascii=False))
        for start in range(0, len(pcm), chunk_bytes):
            await websocket.send(pcm[start : start + chunk_bytes])
        await websocket.send(json.dumps({"type": "end"}))
        while True:
            try:
                message = json.loads(await websocket.recv())
            except websockets.ConnectionClosed:
                break
            print(json.dumps(message, ensure_ascii=False))
            if message.get("type") == "done":
                break


async def stream_file(url: str, wav: Path, chunk_bytes: int) -> None:
    """Whole WAV file over /v1/stream_file; server streams per-block results."""
    ws_url = _ws_base(url) + "/v1/stream_file"
    data = wav.read_bytes()
    async with websockets.connect(ws_url, max_size=None) as websocket:
        print("READY", json.dumps(json.loads(await websocket.recv()), ensure_ascii=False))
        for start in range(0, len(data), chunk_bytes):
            await websocket.send(data[start : start + chunk_bytes])
        await websocket.send(json.dumps({"type": "end"}))
        while True:
            try:
                message = json.loads(await websocket.recv())
            except websockets.ConnectionClosed:
                break
            print(json.dumps(message, ensure_ascii=False))
            if message.get("type") in ("done", "error"):
                break


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("batch", "file", "stream"), default="batch")
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--wav", type=Path, required=True)
    parser.add_argument("--chunk-ms", type=int, default=100)
    parser.add_argument("--chunk-bytes", type=int, default=65536)
    args = parser.parse_args()

    if args.mode == "batch":
        batch(args.url, args.wav)
    elif args.mode == "file":
        asyncio.run(stream_file(args.url, args.wav, args.chunk_bytes))
    else:
        asyncio.run(stream(args.url, args.wav, args.chunk_ms))


if __name__ == "__main__":
    main()
