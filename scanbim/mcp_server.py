"""ScanBIM tools as an MCP server (stdio) for the OpenAI Codex CLI (the only agent adapter).

The tool list comes from ``/api/harness/catalog``, every call goes through ``/api/scenes/{sid}/harness/action``, and a run starts with
``scanbim_connect`` and ends with ``finish`` / ``scanbim_disconnect``. The harness name is recorded with the run
so the Evaluation Monitor can compare agents. One server process serves one agent session.

    python -m scanbim.mcp_server [--harness codex] [--studio http://127.0.0.1:8766] [--model NAME]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import urllib.error
import urllib.request

PROTOCOL = "2025-06-18"
SKIP_ARGS = {"arguments", "arguments_json", "rationale"}
LOCAL_HTTP = urllib.request.build_opener(urllib.request.ProxyHandler({}))


class Studio:
    def __init__(self, base):
        self.base = base.rstrip("/")

    def call(self, path, body=None, timeout=3600):
        req = urllib.request.Request(self.base + path, method="GET" if body is None else "POST",
                                     data=None if body is None else json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json", "X-ScanBIM-Client": "studio"})
        try:
            with LOCAL_HTTP.open(req, timeout=timeout) as r:
                return json.loads(r.read() or b"null")
        except urllib.error.HTTPError as error:
            try:
                detail = json.loads(error.read()).get("detail")
            except ValueError:
                detail = None
            raise RuntimeError(detail or f"ScanBIM HTTP {error.code}") from None
        except urllib.error.URLError as error:
            raise RuntimeError(f"ScanBIM Studio not reachable ({error.reason}). Is Start.bat running?") from None


def _schema(spec):
    """Catalog parameter spec -> JSON Schema property (the 'required' flag is dropped: alternative argument forms)."""
    if not isinstance(spec, dict):
        return {}
    out = {k: v for k, v in spec.items() if k != "required"}
    if isinstance(out.get("items"), dict):
        out["items"] = _schema(out["items"])
    if isinstance(out.get("properties"), dict):
        out["properties"] = {k: _schema(v) for k, v in out["properties"].items()}
    return out


class Server:
    def __init__(self, studio, harness, model=None, batch_id=None, batch_scene=None):
        self.studio, self.harness, self.model = studio, harness, model
        self.batch_id, self.batch_scene = batch_id, batch_scene
        self.connection = None
        self.out_lock = threading.Lock()
        self.catalog = None

    # ---------------------------------------------------------------- transport
    def send(self, message):
        with self.out_lock:
            sys.stdout.write(json.dumps(message, ensure_ascii=False) + "\n")
            sys.stdout.flush()

    def reply(self, rid, result=None, error=None):
        self.send({"jsonrpc": "2.0", "id": rid, **({"error": error} if error else {"result": result})})

    # ---------------------------------------------------------------- tools
    def tools(self):
        if self.catalog is None:
            self.catalog = self.studio.call("/api/harness/catalog", timeout=30)
            if self.catalog.get("protocol_revision") != 3 or self.catalog.get("restart_required"):
                raise RuntimeError("ScanBIM Studio is running an older workflow; restart Start.bat.")
        out = [
            {"name": "scanbim_list_scenes", "description": "List point-cloud scenes loaded in ScanBIM Studio V2.",
             "inputSchema": {"type": "object", "properties": {}}},
            {"name": "scanbim_connect", "description": "Own one ScanBIM scene exclusively. First inspect plugin_review (including inactive plugins) and actual scan views; infer the asset type, assess plugin assumptions and record suitability. Activate and use suitable plugins yourself, adapt or create others as needed. No human approval for scene-local loading. Use finish or scanbim_disconnect when done.",
             "inputSchema": {"type": "object", "properties": {"scene_id": {"type": "string"}, "max_steps": {"type": "number"}}, "required": ["scene_id"]}},
            {"name": "scanbim_disconnect", "description": "End the external scene run and retain/export its partial IFC.",
             "inputSchema": {"type": "object", "properties": {"summary": {"type": "string"}}}},
        ]
        for tool, description in self.catalog["tools"].items():
            direct = {k: _schema(v) for k, v in (self.catalog.get("parameters", {}).get(tool) or {}).items()}
            out.append({"name": f"scanbim_{tool}", "description": description, "inputSchema": {"type": "object", "properties": {
                **direct,
                "arguments": {"type": "object", "additionalProperties": True, "description": "Laboratory arguments as an object. For typed tools prefer their named fields."},
                "arguments_json": {"type": "string", "description": "Legacy alternative: JSON-encoded laboratory argument object."},
                "rationale": {"type": "string", "description": "Brief public purpose of this measurement or revision."}}}})
        return out

    def content(self, value):
        parts = []
        for part in (value.get("content") if isinstance(value, dict) else None) or []:
            if part.get("type") == "image" and part.get("data"):
                parts.append({"type": "image", "data": part["data"], "mimeType": part.get("mimeType") or part.get("media_type") or "image/png"})
            elif part.get("type") == "text":
                parts.append({"type": "text", "text": part.get("text", "")})
        if not parts:
            parts.append({"type": "text", "text": json.dumps(value, ensure_ascii=False, default=str)})
        return parts

    def call_tool(self, name, args, call_id):
        args = args or {}
        if name == "scanbim_list_scenes":
            return {"scenes": self.studio.call("/api/scenes")}
        if name == "scanbim_connect":
            if self.batch_scene and args["scene_id"] != self.batch_scene:
                raise RuntimeError("This batch agent is assigned to a single scene.")
            if self.connection:
                raise RuntimeError("Disconnect the current scene first.")
            value = self.studio.call(f"/api/scenes/{args['scene_id']}/harness/start", {
                "max_steps": int(args["max_steps"]) if args.get("max_steps") else None, "harness": self.harness,
                "provider": self.harness, "model": self.model,
                "model_source": "configuration" if self.model else None, "batch_id": self.batch_id})
            self.connection = {"scene_id": value["scene_id"], "run_id": value["run_id"]}
            return value
        if name == "scanbim_disconnect":
            return self.disconnect(args.get("summary") or f"{self.harness} disconnected.")
        if not name.startswith("scanbim_"):
            raise RuntimeError(f"Unknown tool {name}")
        if not self.connection:
            raise RuntimeError("Call scanbim_connect with a scene_id first.")
        named = {k: v for k, v in args.items() if k not in SKIP_ARGS}
        forms = sum([args.get("arguments") is not None, args.get("arguments_json") is not None, bool(named)])
        if forms > 1:
            raise RuntimeError("Use named fields, arguments, or arguments_json; do not mix argument forms.")
        arguments = json.loads(args["arguments_json"]) if args.get("arguments_json") is not None else (args.get("arguments") or named)
        if not isinstance(arguments, dict):
            raise RuntimeError("Arguments must be a JSON object.")
        tool = name[len("scanbim_"):]
        value = self.studio.call(f"/api/scenes/{self.connection['scene_id']}/harness/action", {
            "run_id": self.connection["run_id"], "tool": tool, "arguments": arguments,
            "rationale": (args.get("rationale") or f"{self.harness}: {tool}")[:600], "call_id": str(call_id)})
        if isinstance(value, dict) and value.get("ended"):
            self.connection = None
        return value

    def disconnect(self, summary):
        if not self.connection:
            return {"ended": True}
        c, self.connection = self.connection, None
        if self.batch_id:
            return {"ended": True}
        try:
            return self.studio.call(f"/api/scenes/{c['scene_id']}/harness/end", {"run_id": c["run_id"], "summary": summary}, timeout=60)
        except RuntimeError as error:
            return {"ended": True, "note": str(error)}

    # ---------------------------------------------------------------- dispatch
    def handle(self, msg):
        method, rid = msg.get("method"), msg.get("id")
        try:
            if method == "initialize":
                self.reply(rid, {"protocolVersion": (msg.get("params") or {}).get("protocolVersion") or PROTOCOL,
                                 "capabilities": {"tools": {"listChanged": False}},
                                 "serverInfo": {"name": "scanbim", "version": "1.0"}})
            elif method == "ping":
                self.reply(rid, {})
            elif method == "tools/list":
                self.reply(rid, {"tools": self.tools()})
            elif method == "tools/call":
                params = msg.get("params") or {}
                threading.Thread(target=self._call, args=(rid, params), daemon=True).start()
            elif method == "notifications/cancelled":
                if self.connection:  # a cancelled model tool also stops numerical execution in ScanBIM
                    threading.Thread(target=lambda: self._quiet(f"/api/scenes/{self.connection['scene_id']}/agent/stop", {}), daemon=True).start()
            elif rid is not None and not method.startswith("notifications/"):
                self.reply(rid, error={"code": -32601, "message": f"Method not found: {method}"})
        except Exception as error:  # report, never crash the session
            if rid is not None:
                self.reply(rid, error={"code": -32603, "message": str(error)})

    def _quiet(self, path, body):
        try:
            self.studio.call(path, body, timeout=30)
        except RuntimeError:
            pass

    def _call(self, rid, params):
        try:
            value = self.call_tool(params.get("name", ""), params.get("arguments") or {}, rid)
            self.reply(rid, {"content": self.content(value), "isError": False})
        except Exception as error:
            self.reply(rid, {"content": [{"type": "text", "text": str(error)}], "isError": True})

    def serve(self):
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except ValueError:
                continue
            for m in msg if isinstance(msg, list) else [msg]:
                self.handle(m)
        if not self.batch_id:
            self.disconnect(f"{self.harness} session ended.")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m scanbim.mcp_server")
    ap.add_argument("--harness", default="codex", choices=["codex"])
    ap.add_argument("--studio", default="http://127.0.0.1:8766")
    ap.add_argument("--model", default=None)
    args = ap.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stdin.reconfigure(encoding="utf-8")
    Server(Studio(args.studio), args.harness, args.model,
           os.environ.get("SCANBIM_BATCH_ID"), os.environ.get("SCANBIM_BATCH_SCENE")).serve()


if __name__ == "__main__":
    main()
