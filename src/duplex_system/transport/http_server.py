"""Expose local HTTP routes for sessions, audio, strategy settings, events, and samples."""

import json
import mimetypes
import base64
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

from ..bootstrap import build_session
from ..domain.states import PlaybackState, SemanticState
from ..infrastructure import RuntimeConfig, SessionRegistry, load_config, public_config
from .codec import decode_json, validate_pcm_packet


class DuplexHttpServer(ThreadingHTTPServer):
    """Threaded local HTTP server holding configuration, sessions, and sample catalog."""
    def __init__(self, address, handler, config: RuntimeConfig, web_root: Path) -> None:
        super().__init__(address, handler)
        self.config = config
        self.web_root = web_root
        self.registry = SessionRegistry(lambda: build_session(config))


class RequestHandler(BaseHTTPRequestHandler):
    """Route HTTP requests to one session and serialize errors as JSON."""
    server: DuplexHttpServer

    def log_message(self, fmt: str, *args) -> None:
        print(f"[duplex-system] {fmt % args}")

    def _json(self, status: int, payload) -> None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    @staticmethod
    def _wire_events(events) -> list:
        result = []
        for event in events:
            item = event.to_dict()
            payload = {}
            for key, value in item["payload"].items():
                if key == "pcm_bytes":
                    payload["pcm_base64"] = base64.b64encode(value).decode("ascii")
                else:
                    payload[key] = value
            item["payload"] = payload
            result.append(item)
        return result

    def _body(self) -> bytes:
        length = int(self.headers.get("Content-Length", "0"))
        return self.rfile.read(length)

    def _session(self, suffix: str):
        path = urlparse(self.path).path
        prefix = "/api/sessions/"
        if not path.startswith(prefix) or not path.endswith(suffix):
            return None
        session_id = path[len(prefix) : len(path) - len(suffix)].strip("/")
        return self.server.registry.get(session_id)

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/api/samples":
            catalog = self.server.config.root / "testdata" / "easy_turn" / "sources.json"
            self._json(HTTPStatus.OK, json.loads(catalog.read_text(encoding="utf-8")))
            return
        if parsed.path.startswith("/api/samples/"):
            name = unquote(parsed.path.removeprefix("/api/samples/"))
            catalog = self.server.config.root / "testdata" / "easy_turn" / "sources.json"
            allowed = {item["name"] for item in json.loads(catalog.read_text(encoding="utf-8"))}
            if name not in allowed:
                self._json(HTTPStatus.NOT_FOUND, {"error": "sample_not_found"})
                return
            data = (catalog.parent / name).read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "audio/wav")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)
            return
        if parsed.path == "/api/config":
            profile_name = parse_qs(parsed.query).get("profile", [""])[0]
            try:
                config = load_config(self.server.config.root, profile_name) if profile_name else self.server.config
            except (ValueError, OSError) as exc:
                self._json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return
            self._json(HTTPStatus.OK, public_config(config))
            return
        if parsed.path == "/api/strategies":
            catalog = self.server.config.root / "config" / "strategy_catalog.json"
            self._json(HTTPStatus.OK, json.loads(catalog.read_text(encoding="utf-8")))
            return
        if parsed.path.startswith("/api/sessions/") and parsed.path.endswith("/events"):
            session = self._session("/events")
            if session is None:
                self._json(HTTPStatus.NOT_FOUND, {"error": "session_not_found"})
                return
            try:
                after = int(parse_qs(parsed.query).get("after", ["0"])[0])
            except ValueError:
                self._json(HTTPStatus.BAD_REQUEST, {"error": "invalid_after"})
                return
            self._json(HTTPStatus.OK, {"events": self._wire_events(session.events_after(after)), "snapshot": session.snapshot()})
            return
        self._serve_static(parsed.path)

    def do_POST(self) -> None:
        path = urlparse(self.path).path
        if path == "/api/sessions":
            try:
                body = decode_json(self._body()) if int(self.headers.get("Content-Length", "0")) else {}
                initial_state = body.get("initial_agent_state", "listening")
                if initial_state not in ("listening", "speaking"):
                    raise ValueError("invalid_initial_agent_state")
                profile_name = str(body.get("profile", self.server.config.profile["name"]))
                session_config = load_config(self.server.config.root, profile_name)
            except (ValueError, AttributeError, OSError) as exc:
                self._json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return
            session = self.server.registry.create(lambda: build_session(session_config))
            session.set_initial_agent_state(initial_state)
            self._json(
                HTTPStatus.CREATED,
                {"snapshot": session.snapshot(), "events": self._wire_events(session.events_after(0))},
            )
            return

        if path.endswith("/audio/end"):
            session = self._session("/audio/end")
            if session is None:
                self._json(HTTPStatus.NOT_FOUND, {"error": "session_not_found"})
                return
            try:
                body = decode_json(self._body()) if int(self.headers.get("Content-Length", "0")) else {}
                tail_ms = body.get("tail_silence_ms", self.server.config.transport.get("tail_silence_ms", 0))
                events = session.finish_audio_input("microphone_stop", tail_ms)
            except (ValueError, AttributeError) as exc:
                self._json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return
            self._json(HTTPStatus.OK, {"events": self._wire_events(events), "snapshot": session.snapshot()})
            return

        if path.endswith("/audio"):
            session = self._session("/audio")
            if session is None:
                self._json(HTTPStatus.NOT_FOUND, {"error": "session_not_found"})
                return
            try:
                body = self._body()
                validate_pcm_packet(body, int(self.server.config.transport["max_packet_bytes"]))
                events = session.accept_pcm_s16le(body)
            except ValueError as exc:
                self._json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return
            self._json(HTTPStatus.OK, {"events": self._wire_events(events), "snapshot": session.snapshot()})
            return

        if path.endswith("/audio/wav"):
            session = self._session("/audio/wav")
            if session is None:
                self._json(HTTPStatus.NOT_FOUND, {"error": "session_not_found"})
                return
            try:
                body = self._body()
                if len(body) > int(self.server.config.transport["max_wav_bytes"]):
                    raise ValueError("wav_file_too_large")
                filename = unquote(self.headers.get("X-Audio-Filename", ""))
                events = session.accept_wav(body, filename, int(self.headers.get("X-Tail-Silence-Ms", self.server.config.transport.get("tail_silence_ms", 0))))
            except ValueError as exc:
                self._json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return
            self._json(HTTPStatus.OK, {"events": self._wire_events(events), "snapshot": session.snapshot()})
            return

        if path.endswith("/debug/transcript"):
            session = self._session("/debug/transcript")
            if session is None:
                self._json(HTTPStatus.NOT_FOUND, {"error": "session_not_found"})
                return
            try:
                body = decode_json(self._body())
                events = session.inject_transcript(str(body["text"]))
            except (KeyError, ValueError) as exc:
                self._json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return
            self._json(HTTPStatus.OK, {"events": self._wire_events(events), "snapshot": session.snapshot()})
            return

        if path.endswith("/policy"):
            session = self._session("/policy")
            if session is None:
                self._json(HTTPStatus.NOT_FOUND, {"error": "session_not_found"})
                return
            try:
                body = decode_json(self._body())
                save_to_config = bool(body.pop("save_to_config", False))
                events = session.update_policy(body, save_to_config=save_to_config)
            except ValueError as exc:
                self._json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return
            self._json(HTTPStatus.OK, {"events": self._wire_events(events), "snapshot": session.snapshot()})
            return

        if path.endswith("/inference"):
            session = self._session("/inference")
            if session is None:
                self._json(HTTPStatus.NOT_FOUND, {"error": "session_not_found"})
                return
            try:
                body = decode_json(self._body())
                save_to_config = bool(body.pop("save_to_config", False))
                events = session.update_inference(body, save_to_config=save_to_config)
            except ValueError as exc:
                self._json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return
            self._json(HTTPStatus.OK, {"events": self._wire_events(events), "snapshot": session.snapshot()})
            return

        if path.endswith("/semantic"):
            session = self._session("/semantic")
            if session is None:
                self._json(HTTPStatus.NOT_FOUND, {"error": "session_not_found"})
                return
            try:
                body = decode_json(self._body())
                state = SemanticState(body["state"])
                confidence = float(body.get("confidence", 0.99))
                events = session.inject_semantic(state, confidence)
            except (KeyError, ValueError) as exc:
                self._json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return
            self._json(HTTPStatus.OK, {"events": self._wire_events(events), "snapshot": session.snapshot()})
            return

        if path.endswith("/mock/llm") or path.endswith("/mock/tts"):
            suffix = "/mock/llm" if path.endswith("/mock/llm") else "/mock/tts"
            component = "llm" if suffix.endswith("llm") else "tts"
            session = self._session(suffix)
            if session is None:
                self._json(HTTPStatus.NOT_FOUND, {"error": "session_not_found"})
                return
            try:
                body = decode_json(self._body())
                accepted = session.control_mock(component, str(body["action"]))
            except (KeyError, ValueError) as exc:
                self._json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return
            self._json(HTTPStatus.OK, {"accepted": accepted, "snapshot": session.snapshot()})
            return

        if path.endswith("/playback/progress"):
            session = self._session("/playback/progress")
            if session is None:
                self._json(HTTPStatus.NOT_FOUND, {"error": "session_not_found"})
                return
            try:
                body = decode_json(self._body())
                events = session.report_playback_progress(
                    str(body["response_id"]), float(body["played_ms"]), float(body["total_ms"]), bool(body.get("is_final", False))
                )
            except (KeyError, TypeError, ValueError) as exc:
                self._json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return
            self._json(HTTPStatus.OK, {"events": self._wire_events(events), "snapshot": session.snapshot()})
            return

        if path.endswith("/playback"):
            session = self._session("/playback")
            if session is None:
                self._json(HTTPStatus.NOT_FOUND, {"error": "session_not_found"})
                return
            try:
                body = decode_json(self._body())
                state = PlaybackState(body["state"])
                events = session.playback_update(state)
            except (KeyError, ValueError) as exc:
                self._json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return
            self._json(HTTPStatus.OK, {"events": self._wire_events(events), "snapshot": session.snapshot()})
            return

        if path.endswith("/reset"):
            session = self._session("/reset")
            if session is None:
                self._json(HTTPStatus.NOT_FOUND, {"error": "session_not_found"})
                return
            self._json(HTTPStatus.OK, {"events": self._wire_events(session.reset()), "snapshot": session.snapshot()})
            return

        self._json(HTTPStatus.NOT_FOUND, {"error": "route_not_found"})

    def _serve_static(self, request_path: str) -> None:
        relative = "index.html" if request_path in ("", "/") else request_path.lstrip("/")
        target = (self.server.web_root / relative).resolve()
        root = self.server.web_root.resolve()
        if target != root and root not in target.parents:
            self.send_error(HTTPStatus.FORBIDDEN)
            return
        if not target.is_file():
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        data = target.read_bytes()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", mimetypes.guess_type(target.name)[0] or "application/octet-stream")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)


def serve(config: RuntimeConfig, host: str, port: int) -> None:
    server = DuplexHttpServer((host, port), RequestHandler, config, config.root / "web")
    print(f"Full-duplex system: http://{host}:{port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
