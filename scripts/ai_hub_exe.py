"""Entry point for the packaged app (ai-hub.exe on Windows). Double-clicking starts the hub; any
arguments go to the normal command line, so `ai-hub.exe train ...` and `ai-hub.exe --check` work."""
import multiprocessing
import sys


def main() -> int:
    multiprocessing.freeze_support()
    from aistudio.cli import main as cli_main
    args = sys.argv[1:]
    if not args or args[0].startswith("-"):
        args = ["hub", *args]
    return cli_main(args)


if __name__ == "__main__":
    raise SystemExit(main())
