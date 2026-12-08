"""Prepare tracked experiments by hand; see scanbim/research/cli.py."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scanbim.research.cli import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
