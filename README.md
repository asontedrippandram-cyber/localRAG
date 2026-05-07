# localRAG

`localRAG` is a local-first RAG MCP server for opencode. It indexes files from your machine, stores the index locally, and exposes retrieval tools through MCP stdio.

## Tools

- `localrag_ingest`: index local files or directories.
- `localrag_search`: search indexed content and return ranked snippets.
- `localrag_answer`: retrieve source-grounded context for a question.
- `localrag_stats`: show index location and document counts.

## Install

From this directory:

```bash
python3 -m pip install -e .
```

You can also run without installing:

```bash
python3 -m localrag.cli serve
```

## CLI Usage

Index documents:

```bash
python3 -m localrag.cli ingest ./docs
```

Search:

```bash
python3 -m localrag.cli search "MCP opencode"
```

Retrieve answer context:

```bash
python3 -m localrag.cli answer "How do I call this through opencode?"
```

## opencode

Add this to `opencode.json` in your project root or to `~/.config/opencode/opencode.json`:

```json
{
  "$schema": "https://opencode.ai/config.json",
  "mcp": {
    "localrag": {
      "type": "local",
      "command": [
        "python3",
        "-m",
        "localrag.cli",
        "serve"
      ],
      "enabled": true,
      "environment": {
        "PYTHONPATH": "/Users/linhui/Documents/New project/localRAG",
        "LOCALRAG_ROOT": "/Users/linhui/Documents/New project/localRAG",
        "LOCALRAG_INDEX": "/Users/linhui/Documents/New project/localRAG/.localrag/index.json"
      },
      "timeout": 10000
    }
  }
}
```

Then start opencode from this project directory and ask for the MCP by name, for example:

```text
use the localrag tool to index ./docs
```

```text
use the localrag tool to search for "RAG MCP"
```

## Storage

The index is stored at `.localrag/index.json` by default. It is intentionally local and should not be committed.
