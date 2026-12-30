from __future__ import annotations

import argparse

from .contract import STAGES
from .guard import execute


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("stage", choices=STAGES)
    execute(parser.parse_args().stage)


if __name__ == "__main__":
    main()
