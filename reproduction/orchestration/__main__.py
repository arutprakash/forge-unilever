"""Run an explicitly simulated end-to-end graph without Docker or LLMs."""
import argparse
from pathlib import Path

from .graphs import build_graph
from .mock import MockBackend, initial_state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mock', action='store_true', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    state = build_graph(MockBackend(args.output)).invoke(initial_state())
    print(f'SIMULATION {state["report"]["status"]}: {args.output / "graph-report.json"}')


if __name__ == '__main__':
    main()
