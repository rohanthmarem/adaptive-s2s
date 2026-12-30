from __future__ import annotations

import argparse

from .contract import STAGES
from .guard import execute


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("phase", choices=STAGES)
    execute(parser.parse_args().phase)


if __name__ == "__main__":
    main()
