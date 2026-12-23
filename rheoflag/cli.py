"""CLI entry point for RheoFlag."""
import argparse
import sys


def main(argv=None):
    parser = argparse.ArgumentParser(prog="rheoflag", description="RheoFlag CLI")
    parser.add_argument("--version", action="store_true", help="Print version and exit")
    args = parser.parse_args(argv)
    if args.version:
        print("rheoflag 0.1.0")
        return 0
    parser.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
