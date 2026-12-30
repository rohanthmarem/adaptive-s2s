from __future__ import annotations

import argparse
import os

from .owner import RESULT, publish, replay


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("replay", "verify"))
    args = parser.parse_args()
    os.environ.update(GIT_NO_LAZY_FETCH="1", GIT_ALLOW_PROTOCOL="file", GIT_TERMINAL_PROMPT="0")
    result = replay()
    digest = publish(result, RESULT, args.mode == "verify")
    summary = result["primary"]
    total = summary["groups"]["all"]
    print("D60", args.mode, digest, summary["decision"], "paths", total["all_paths"],
          "accepted", total["accepted"], "conditional", total["conditional_opportunities"],
          "optimistic_under_target", total["under_target"])


if __name__ == "__main__":
    main()
