"""Start the configured HTTP service from the command line."""

import argparse
from pathlib import Path

from .infrastructure import load_config
from .transport import serve


def main() -> None:
    project_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description="Run the full-duplex speech runtime")
    parser.add_argument("--profile", default="")
    parser.add_argument("--host", default="")
    parser.add_argument("--port", type=int, default=0)
    args = parser.parse_args()
    config = load_config(project_root, args.profile)
    host = args.host or str(config.system["server"]["host"])
    port = args.port or int(config.system["server"]["port"])
    serve(config, host, port)


if __name__ == "__main__":
    main()
