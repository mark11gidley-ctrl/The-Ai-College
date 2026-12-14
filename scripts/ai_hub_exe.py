"""Entry point for the packaged app (ai-hub.exe on Windows).

Double-clicking opens the Studio in its own window when the build includes pywebview (the release
build does), and the hub page in the browser otherwise. Arguments go to the normal command line, so
`ai-hub.exe train ...` works, and `ai-hub.exe --check` runs the hub's setup check."""
import multiprocessing
import sys


def main() -> int:
    multiprocessing.freeze_support()
    from aistudio.cli import main as cli_main
    from aistudio.desktop import load_webview
    args = sys.argv[1:]
    if not args:
        args = ["desktop"] if load_webview() is not None else ["hub"]
    elif args[0].startswith("-"):
        args = ["hub", *args]
    return cli_main(args)


if __name__ == "__main__":
    raise SystemExit(main())
