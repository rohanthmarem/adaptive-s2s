import argparse

from . import STAGES
from .guard import execute


def main():
    cli = argparse.ArgumentParser(allow_abbrev=False)
    cli.add_argument("stage", choices=STAGES)
    cli.add_argument("--assignment")
    args = cli.parse_args()
    execute(args.stage, args.assignment)


if __name__ == "__main__":
    main()
