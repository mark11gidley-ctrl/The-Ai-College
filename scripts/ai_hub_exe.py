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
    from aistudio.winapp import default_args
    return cli_main(default_args(sys.argv[1:], load_webview))


if __name__ == "__main__":
    raise SystemExit(main())
