#!/usr/bin/env python3
"""
Verified RAG — Developer CLI.
Usage:
  python sdk/verified_rag_cli.py health
  python sdk/verified_rag_cli.py retrieve "dilution refrigerator temperature"
  python sdk/verified_rag_cli.py ask "What temperature do transmon circuits need?"
  python sdk/verified_rag_cli.py eval
"""

from __future__ import annotations

import json
import os
import sys

from sdk.verified_rag_client import VerifiedRAG


def main(argv: list[str] | None = None) -> int:
    args = argv if argv is not None else sys.argv[1:]
    cmd = args[0] if args else "health"
    client = VerifiedRAG(
        base_url=os.getenv("VERIFIED_RAG_BASE_URL", "http://localhost:3000"),
        api_key=os.getenv("VERIFIED_RAG_API_KEY"),
    )

    if cmd == "health":
        out = client.health()
    elif cmd == "retrieve":
        query = " ".join(args[1:]).strip()
        if not query:
            print("Usage: verified_rag_cli.py retrieve <query>", file=sys.stderr)
            return 1
        out = client.retrieve(query)
    elif cmd == "ask":
        question = " ".join(args[1:]).strip()
        if not question:
            print("Usage: verified_rag_cli.py ask <question>", file=sys.stderr)
            return 1
        out = client.ask(question)
    elif cmd == "eval":
        out = client.run_eval()
    else:
        print(f"Unknown command '{cmd}'. Available: health, retrieve, ask, eval", file=sys.stderr)
        return 1

    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
