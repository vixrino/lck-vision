import sys


if len(sys.argv) != 6:
    raise SystemExit("usage: make_gif.py VIDEO CSV START END OUT")

video, csv, start, end, out = sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4]), sys.argv[5]
