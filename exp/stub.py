"""Placeholder entrypoint. Real train/eval/merge entrypoints get wired later in plan.yaml.

launch.py refuses to submit (non-dry-run) any job whose command still points here,
so a stub can never produce a fake result.
"""
import sys


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    print(f"[exp.stub] entrypoint not wired yet: {' '.join(argv)}", file=sys.stderr)
    return 3


if __name__ == "__main__":
    sys.exit(main())
