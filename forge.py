#!/usr/bin/env python3
"""Shared CLI entry point. Legacy default; opt in with --engine langgraph."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent / 'reproduction'))


def main():
    selector = argparse.ArgumentParser(add_help=False)
    selector.add_argument('--engine', choices=['legacy', 'langgraph'], default='legacy')
    selected, remaining = selector.parse_known_args()
    if selected.engine == 'langgraph':
        from langgraph_engine.cli import cli
        return cli(remaining)
    from pipeline import cli
    original = sys.argv
    try:
        sys.argv = [original[0], *remaining]
        return cli()
    finally:
        sys.argv = original


if __name__ == '__main__':
    raise SystemExit(main())
