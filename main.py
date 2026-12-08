"""CLI entry point for the TrierOps MLOps pipeline and inference server."""

import argparse
import sys
from collections.abc import Sequence

from src.exception import MyException
from src.logger import logging
from src.utils.main_utils import remove_pycache


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line argument parser for TrierOps."""
    parser = argparse.ArgumentParser(
        prog="trierops",
        description="TrierOps MLOps training pipeline and inference server CLI.",
    )
    subparsers = parser.add_subparsers(dest="command")

    subparsers.add_parser(
        "train",
        help="Run the end-to-end training pipeline (default).",
    )

    serve_parser = subparsers.add_parser(
        "serve",
        help="Start the FastAPI inference server.",
    )
    serve_parser.add_argument("--host", default="0.0.0.0", help="Bind host (default: 0.0.0.0).")
    serve_parser.add_argument("--port", type=int, default=8080, help="Bind port (default: 8080).")
    serve_parser.add_argument("--reload", action="store_true", help="Enable auto-reload.")

    clean_parser = subparsers.add_parser(
        "clean",
        help="Remove __pycache__ directories recursively.",
    )
    clean_parser.add_argument("--path", default=".", help="Root directory to clean (default: .).")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Parse CLI arguments and dispatch the selected TrierOps command."""
    parser = build_parser()
    args = parser.parse_args(argv)
    command = args.command or "train"

    try:
        if command == "train":
            from src.pipeline.training_pipeline import TrainPipeline

            logging.info("Starting TrierOps training pipeline...")
            TrainPipeline().run_pipeline()
            logging.info("TrierOps training pipeline completed.")
        elif command == "serve":
            import uvicorn

            logging.info("Starting TrierOps inference server on %s:%s...", args.host, args.port)
            uvicorn.run("app.app:app", host=args.host, port=args.port, reload=args.reload)
        elif command == "clean":
            logging.info("Cleaning __pycache__ under %s...", args.path)
            remove_pycache(args.path)
        return 0
    except KeyboardInterrupt:
        logging.warning("Interrupted by user.")
        return 130
    except Exception as e:
        raise MyException(e, sys) from e


if __name__ == "__main__":
    raise SystemExit(main())

__all__ = ["build_parser", "main"]
