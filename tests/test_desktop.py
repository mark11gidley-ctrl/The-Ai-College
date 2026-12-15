import urllib.request

from aistudio import desktop


class FakeWebview:
    def __init__(self):
        self.windows = []
        self.seen_page = None

    def create_window(self, title, url, **kw):
        self.windows.append((title, url, kw))

    def start(self):
        # The window would load the Studio; check that it really answers before "closing".
        with urllib.request.urlopen(self.windows[0][1]) as r:
            self.seen_page = r.read().decode()


def test_window_opens_on_the_start_page_and_closing_stops_the_studio(tmp_path):
    wv = FakeWebview()
    lines = []
    assert desktop.run_desktop(tmp_path, webview=wv, say=lines.append) == 0
    title, url, kw = wv.windows[0]
    assert title == "The Ai College" and url.startswith("http://127.0.0.1:") and url.endswith("/start")
    assert "Start here" in wv.seen_page
    assert kw["width"] >= 900
    try:
        urllib.request.urlopen(url, timeout=1)
        still_up = True
    except OSError:
        still_up = False
    assert not still_up, "closing the window must stop the Studio"


def test_without_pywebview_it_opens_the_browser(tmp_path, monkeypatch):
    monkeypatch.setattr(desktop, "load_webview", lambda: None)
    opened, lines = [], []
    assert desktop.run_desktop(tmp_path, open_browser=opened.append, wait=lambda: None, say=lines.append) == 0
    assert opened and opened[0].endswith("/start")
    assert any("pywebview is not installed" in x for x in lines)


def test_browser_flag_skips_the_window(tmp_path):
    wv = FakeWebview()
    opened = []
    desktop.run_desktop(tmp_path, webview=wv, use_window=False, open_browser=opened.append,
                        wait=lambda: None, say=lambda _: None)
    assert opened and not wv.windows


def test_check_reports_availability(capsys, monkeypatch):
    from aistudio.cli import main
    monkeypatch.setattr(desktop, "load_webview", lambda: None)
    assert main(["desktop", "--check"]) == 0
    assert "not available" in capsys.readouterr().out
