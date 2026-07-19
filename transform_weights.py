"""Compatibility wrapper for ``token2token initialize-model``."""

from __future__ import annotations

import sys
from collections.abc import Sequence

from token2token.cli import main as cli_main


def main(argv: Sequence[str] | None = None) -> int:
    arguments = list(sys.argv[1:] if argv is None else argv)
    return cli_main(["initialize-model", *arguments])


if __name__ == "__main__":
    raise SystemExit(main())
