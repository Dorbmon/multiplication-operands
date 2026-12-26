"""Calculate one leading-digit prediction from independent operand tables.

Only the Python standard library is needed. Copy the two .json.gz files
from this directory alongside predict.py to use the rules elsewhere.
"""

import argparse
import gzip
import json
from pathlib import Path


def load_rule(model):
    """Read a compact model with a fixed set of 128 selected channels."""
    source = Path(__file__).with_name(model + '_rule.json.gz')
    with gzip.open(source, 'rt') as stream:
        return json.load(stream)


def scores(rule, n, b, channels=128):
    """Ten digit scores. Only the two products in the loop use both inputs."""
    if not (10 <= n <= 99 and 1 <= b <= 9):
        raise ValueError('Use a left operand in 10..99 and a multiplier in 1..9.')
    if not 0 <= channels <= len(rule['terms']):
        raise ValueError('The requested channel count is outside this rule.')
    left, right = n - 10, b - 1
    totals = [x + y + z for x, y, z in
              zip(rule['bias'], rule['left'][left], rule['right'][right])]
    for term in rule['terms'][:channels]:
        gl, ul = term['left'][left]
        gr, ur = term['right'][right]
        value = gl * ur + ul * gr
        totals = [t + value * w for t, w in zip(totals, term['coefficients'])]
    return totals


def predict(rule, n, b, channels=128):
    values = scores(rule, n, b, channels)
    return max(range(10), key=values.__getitem__)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('n', type=int, help='two-digit operand')
    parser.add_argument('b', type=int, help='one-digit multiplier, 1 through 9')
    parser.add_argument('--model', default='q25', choices=['q25', 'q35s'])
    parser.add_argument('--channels', type=int, default=128,
                        help='Use 0 for the additive baseline and up to 128 for the compact rule.')
    parser.add_argument('--scores', action='store_true', help='Print all ten scores.')
    args = parser.parse_args()
    rule = load_rule(args.model)
    try:
        values = scores(rule, args.n, args.b, args.channels)
    except ValueError as error:
        parser.error(str(error))
    print(max(range(10), key=values.__getitem__))
    if args.scores:
        print(json.dumps(dict(enumerate(values)), indent=2))


if __name__ == '__main__':
    main()
