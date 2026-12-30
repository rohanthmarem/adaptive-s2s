import argparse
import json

from scripts.reasoning_readback_lock import STAGES, run


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=STAGES)
    parser.add_argument("--until", type=int, help="Absolute UTC stop time in Unix seconds")
    args = parser.parse_args()
    result = run(args.stage, args.until)
    print(json.dumps(result, allow_nan=False, sort_keys=True))
    return 0 if result["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
