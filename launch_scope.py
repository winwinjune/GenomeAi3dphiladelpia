"""Launch current source inside Jupyter without relying on a stale subprocess."""
import importlib
from http.server import ThreadingHTTPServer
import threading
import webbrowser

_server = None
_thread = None


def stop():
    global _server, _thread
    if _server is not None:
        if _thread is not None and _thread.is_alive():
            _server.shutdown()
            _thread.join(timeout=3)
        _server.server_close()
    _server = _thread = None


def launch(page="/annotate", open_browser=True):
    global _server, _thread
    if page not in ("/", "/annotate", "/example"):
        raise ValueError("Choose /, /annotate, or /example")
    stop()
    import serve_philadelphia_screening as app
    importlib.invalidate_caches()
    app = importlib.reload(app)
    # The OS selects a free loopback port. Existing notebooks and servers remain
    # intact; URLs must come from this function instead of assuming port 8765.
    server = ThreadingHTTPServer(("127.0.0.1", 0), app.Handler)
    server.daemon_threads = True
    thread = threading.Thread(target=server.serve_forever, daemon=True, name="scope-local-ui")
    thread.start()
    _server, _thread = server, thread
    url = f"http://127.0.0.1:{server.server_address[1]}{page}"
    print("SCOPE:", url)
    print("현재 소스:", app.__file__)
    print("이 주소를 사용하세요. 이전 8765 주소는 구버전 서버일 수 있습니다.")
    if open_browser:
        webbrowser.open(url)
    return url
