import argparse

from .guard import STEPS, launch

parser = argparse.ArgumentParser(allow_abbrev=False)
parser.add_argument("stage", choices=STEPS)
launch(parser.parse_args().stage)
