"""Model Context Protocol (MCP) JSON-RPC 2.0 server exposing DocPilot tools."""

from __future__ import annotations

import json
import sys
from typing import Any

from packages.agents.tools import ToolBox


class DocPilotMCPServer:
    """Implements MCP initialize, tools/list, and tools/call over JSON-RPC 2.0."""

    def __init__(self, toolbox: ToolBox) -> None:
        self.toolbox = toolbox
        self._specs = toolbox.specs()

    def list_tools(self) -> list[dict[str, Any]]:
        return [
            {
                "name": spec.name,
                "description": spec.description,
                "inputSchema": spec.input_model.model_json_schema(),
            }
            for spec in self._specs.values()
        ]

    def call_tool(
        self,
        name: str,
        arguments: dict[str, Any],
        tenant_id: str = "default",
    ) -> dict[str, Any]:
        spec = self._specs.get(name)
        if spec is None:
            raise KeyError(f"Unknown MCP tool: {name}")
        validated = spec.input_model.model_validate(arguments)
        return spec.handler(tenant_id, validated)

    def handle_rpc(self, payload: dict[str, Any], tenant_id: str = "default") -> dict[str, Any]:
        req_id = payload.get("id")
        method = payload.get("method", "")
        params = payload.get("params") or {}

        try:
            if method == "initialize":
                result: dict[str, Any] = {
                    "protocolVersion": "2024-11-05",
                    "serverInfo": {"name": "docpilot-mcp", "version": "0.1.0"},
                    "capabilities": {"tools": {}},
                }
            elif method == "tools/list":
                result = {"tools": self.list_tools()}
            elif method == "tools/call":
                tool_name = params.get("name", "")
                tool_args = params.get("arguments") or {}
                output = self.call_tool(tool_name, tool_args, tenant_id=tenant_id)
                result = {
                    "content": [{"type": "text", "text": json.dumps(output)}],
                    "structuredContent": output,
                }
            else:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32601, "message": f"Method not found: {method}"},
                }
            return {"jsonrpc": "2.0", "id": req_id, "result": result}
        except Exception as exc:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32000, "message": str(exc)},
            }


def run_stdio_loop(server: DocPilotMCPServer) -> None:
    """Serve newline-delimited JSON-RPC over stdin/stdout."""
    for line in sys.stdin:
        raw = line.strip()
        if not raw:
            continue
        req = json.loads(raw)
        resp = server.handle_rpc(req)
        sys.stdout.write(json.dumps(resp) + "\n")
        sys.stdout.flush()
