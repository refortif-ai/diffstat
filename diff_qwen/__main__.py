"""Entry point: python -m diff_qwen /path/to/model_a /path/to/model_b"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(
        description="Side-by-side safetensor model comparison webapp",
        usage="python -m diff_qwen MODEL_A MODEL_B [--port PORT] [--host HOST]",
    )
    parser.add_argument("model_a", help="Path to first model directory or .safetensors file")
    parser.add_argument("model_b", help="Path to second model directory or .safetensors file")
    parser.add_argument("--port", type=int, default=8787, help="Server port (default: 8787)")
    parser.add_argument("--host", default="0.0.0.0", help="Server host (default: 0.0.0.0)")
    args = parser.parse_args()

    # Validate paths
    for label, p in [("Model A", args.model_a), ("Model B", args.model_b)]:
        path = Path(p)
        if not path.exists():
            print(f"Error: {label} path does not exist: {p}", file=sys.stderr)
            sys.exit(1)

    from .app import create_app

    app = create_app(args.model_a, args.model_b)

    print(f"Model A: {args.model_a}")
    print(f"Model B: {args.model_b}")
    print(f"Open http://localhost:{args.port} in your browser")

    import uvicorn
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
