from __future__ import annotations

import json
import os
import sys
import traceback
from typing import Any

from .rag import LocalRAG


PROTOCOL_VERSION = "2024-11-05"


TOOLS = [
    {
        "name": "localrag_ingest",
        "description": "Index local files or directories for later retrieval. Supports md, txt, source code, json, yaml.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "paths": {"type": "array", "items": {"type": "string"}, "description": "Files or directories to index."},
                "chunk_size": {"type": "integer", "default": 900},
                "overlap": {"type": "integer", "default": 120},
            },
            "required": ["paths"],
        },
    },
    {
        "name": "localrag_search",
        "description": "Search indexed local documents and return ranked snippets with source paths.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "top_k": {"type": "integer", "default": 5},
            },
            "required": ["query"],
        },
    },
    {
        "name": "localrag_answer",
        "description": "Retrieve local context for a question and return source-grounded context for the model to answer from.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "question": {"type": "string"},
                "top_k": {"type": "integer", "default": 5},
            },
            "required": ["question"],
        },
    },
    {
        "name": "localrag_stats",
        "description": "Show index location and indexed document counts.",
        "inputSchema": {"type": "object", "properties": {}},
    },
]


def run_stdio() -> None:
    rag = LocalRAG(root=os.environ.get("LOCALRAG_ROOT"), index_path=os.environ.get("LOCALRAG_INDEX"))
    for line in sys.stdin:
        if not line.strip():
            continue
        try:
            request = json.loads(line)
            response = handle_request(request, rag)
        except Exception as exc:
            response = {
                "jsonrpc": "2.0",
                "id": None,
                "error": {"code": -32603, "message": str(exc), "data": traceback.format_exc()},
            }
        if response is not None:
            sys.stdout.write(json.dumps(response, ensure_ascii=False) + "\n")
            sys.stdout.flush()


def handle_request(request: dict[str, Any], rag: LocalRAG) -> dict[str, Any] | None:
    method = request.get("method")
    request_id = request.get("id")
    params = request.get("params") or {}

    if method == "initialize":
        return result(
            request_id,
            {
                "protocolVersion": params.get("protocolVersion", PROTOCOL_VERSION),
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "localrag", "version": "0.1.0"},
            },
        )

    if method == "notifications/initialized":
        return None

    if method == "tools/list":
        return result(request_id, {"tools": TOOLS})

    if method == "tools/call":
        name = params.get("name")
        arguments = params.get("arguments") or {}
        return result(request_id, call_tool(name, arguments, rag))

    if method == "ping":
        return result(request_id, {})

    return {
        "jsonrpc": "2.0",
        "id": request_id,
        "error": {"code": -32601, "message": f"Method not found: {method}"},
    }


def call_tool(name: str, arguments: dict[str, Any], rag: LocalRAG) -> dict[str, Any]:
    if name == "localrag_ingest":
        data = rag.ingest(
            paths=list(arguments["paths"]),
            chunk_size=int(arguments.get("chunk_size", 900)),
            overlap=int(arguments.get("overlap", 120)),
        )
    elif name == "localrag_search":
        data = rag.search(query=str(arguments["query"]), top_k=int(arguments.get("top_k", 5)))
    elif name == "localrag_answer":
        data = rag.answer(question=str(arguments["question"]), top_k=int(arguments.get("top_k", 5)))
    elif name == "localrag_stats":
        data = rag.stats()
    else:
        raise ValueError(f"Unknown tool: {name}")

    return {
        "content": [{"type": "text", "text": json.dumps(data, ensure_ascii=False, indent=2)}],
        "isError": False,
    }


def result(request_id: Any, payload: dict[str, Any]) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": request_id, "result": payload}
