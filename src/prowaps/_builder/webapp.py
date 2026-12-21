"""A real web page for the builder, served from localhost.

The notebook widget path (``jupyter.py``) depends on the ipywidgets model
registration handshake, which is what breaks in some frontends -- VS Code
notably, where the failure is reported by the *frontend's* renderer and there
is nothing the Python side can do about it.

This backend sidesteps that whole layer. Python runs a small HTTP server on
localhost; the browser gets an ordinary page with an ordinary ``keydown``
listener and talks back over ``fetch``. No comms, no widget manager, no
frontend cooperation of any kind -- so arrow keys work in a real browser tab
regardless of what the notebook's widget stack is doing, and the same page
embeds in a notebook cell as an ``<iframe>`` where the frontend allows it.

The state machine still lives in Python and is untouched: this is another
display, exactly like the terminal and the widget, consuming the same
:class:`~prowaps._builder.canvas.Canvas`.

The server binds to 127.0.0.1 only and every request must carry a token
generated at startup -- it can write files, so it should not answer anything
but the page it opened.

A bug in a screen's handler must never look like a network problem. Left
uncaught, an exception in ``Runner.send`` would propagate into
``ThreadingHTTPServer``'s request thread, which drops the connection rather
than answering it -- the browser's own ``fetch()`` then rejects, and the page
reports "lost contact with the kernel", which is technically true and
practically useless: indistinguishable from a real network fault, and it
throws away the traceback. ``BuilderServer.press`` therefore never lets an
exception leave it; see the comments there for what it does instead.
"""

from __future__ import annotations

import json
import logging
import secrets
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from .jupyter import _CSS, to_html
from .keys import from_js

log = logging.getLogger(__name__)

_PAGE = """<!doctype html>
<html><head><meta charset="utf-8"><title>prowaps plot builder</title>
<style>
  body {{ margin: 0; background: #f4f6f8; font-family: ui-monospace, Menlo, Consolas, monospace; }}
  #wrap {{ padding: 14px; }}
  #hint {{ font: 12px ui-monospace, monospace; color: #556; margin: 0 0 10px; }}
  #hint b {{ color: #0072B2; }}
  #panel:focus {{ outline: none; border-color: #0072B2 !important;
                  box-shadow: 0 0 0 3px rgba(0,114,178,.18) !important; }}
  #done {{ display: none; margin-top: 12px; padding: 10px 12px; border-radius: 6px;
           background: #e6f4ec; border: 1px solid #00795c; color: #00432f;
           font: 13px ui-monospace, monospace; white-space: pre-wrap; }}
{css}
</style></head>
<body><div id="wrap">
  <p id="hint">Click the panel, then use the <b>arrow keys</b>.</p>
  <div id="panel" class="prowaps-builder" tabindex="0">{initial}</div>
  <div id="done"></div>
</div>
<script>
const TOKEN = {token!r};
const panel = document.getElementById('panel');
const done  = document.getElementById('done');
const SWALLOW = ['ArrowUp','ArrowDown','ArrowLeft','ArrowRight',' ','Enter','Backspace','Tab','Escape'];
let busy = false;
// Set once the session quits. Distinct from `busy` (which only guards one
// in-flight request): once closed, no further request is sent at all --
// quit was pressed once and did nothing visible before this fix, because
// nothing here ever looked at the "running" flag the server already sent.
let closed = false;
let writtenCount = 0;

function showDone(lines) {{
  done.style.display = 'block';
  // Append rather than replace: a "quit" right after "generate" must not
  // erase the file paths the user just needed to see.
  done.textContent = (done.textContent ? done.textContent + '\\n\\n' : '') + lines.join('\\n');
}}

async function send(key, shift) {{
  if (busy || closed) return;
  busy = true;
  try {{
    const res = await fetch('/key?token=' + TOKEN, {{
      method: 'POST',
      headers: {{'Content-Type': 'application/json'}},
      body: JSON.stringify({{key: key, shift: shift}}),
    }});
    const data = await res.json();
    panel.innerHTML = data.html;
    const written = data.protocol ? data.written.slice(writtenCount) : data.written;
    if (written && written.length) {{
      showDone(['Written:', ...written.map((p) => '  ' + p)]);
    }}
    if (data.protocol) writtenCount = data.written.length;
    if (data.running === false) {{
      closed = true;
      panel.setAttribute('tabindex', '-1');
      panel.blur();
      if (data.close_requested) {{
        if (window.top === window) window.close();
        document.getElementById('hint').hidden = true;
        panel.hidden = true;
      }} else if (!data.protocol) {{
        showDone(['Session ended -- you can close this tab.']);
      }}
    }}
  }} catch (err) {{
    done.style.display = 'block';
    done.textContent = 'Lost contact with the kernel: ' + err;
  }} finally {{ busy = false; }}
}}

panel.addEventListener('keydown', (e) => {{
  if (closed) return;
  if (SWALLOW.includes(e.key)) e.preventDefault();
  send(e.key, e.shiftKey);
}});
panel.focus();
window.addEventListener('load', () => panel.focus());
</script></body></html>
"""


class _Handler(BaseHTTPRequestHandler):
    server_version = "prowaps"

    # BaseHTTPRequestHandler logs every request to stderr, which in a notebook
    # means a line of noise per keystroke.
    def log_message(self, fmt, *args):
        log.debug("%s - %s", self.address_string(), fmt % args)

    @property
    def _app(self):
        return self.server.app  # type: ignore[attr-defined]

    def _authorised(self) -> bool:
        token = parse_qs(urlparse(self.path).query).get("token", [""])[0]
        return secrets.compare_digest(token, self._app.token)

    def _send(self, payload: dict, status: int = 200) -> None:
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if not self._authorised():
            self._send({"error": "bad token"}, 403)
            return
        if urlparse(self.path).path != "/":
            self._send({"error": "not found"}, 404)
            return
        page = self._app.page().encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(page)))
        self.end_headers()
        self.wfile.write(page)

    def do_POST(self) -> None:
        if not self._authorised() or urlparse(self.path).path != "/key":
            self._send({"error": "bad request"}, 403)
            return
        length = int(self.headers.get("Content-Length", 0))
        try:
            payload = json.loads(self.rfile.read(length) or b"{}")
        except ValueError:
            self._send({"error": "bad json"}, 400)
            return
        self._send(self._app.press(payload.get("key", ""), bool(payload.get("shift"))))


class BuilderServer:
    """Serves one runner's interface on localhost."""

    def __init__(self, runner):
        self.runner = runner
        self.token = secrets.token_urlsafe(16)
        # Every keystroke mutates the runner; the HTTP server is threaded, so
        # serialise them rather than risk two arriving at once.
        self._lock = threading.Lock()
        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self._httpd.app = self  # type: ignore[attr-defined]
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)

    @property
    def url(self) -> str:
        host, port = self._httpd.server_address[:2]
        return f"http://{host}:{port}/?token={self.token}"

    def start(self) -> "BuilderServer":
        self._thread.start()
        return self

    def stop(self) -> None:
        self._httpd.shutdown()

    def _fragment(self) -> str:
        return to_html(self.runner.frame(92, 30))

    def page(self) -> str:
        return _PAGE.format(css=_CSS, initial=self._fragment(), token=self.token)

    def press(self, key: str, shift: bool) -> dict:
        """Handle one key. Never raises -- see the module docstring's note
        on why a bug here must not look like a dropped connection.
        """
        with self._lock:
            if key:
                try:
                    self.runner.send(from_js(key, shift=shift))
                except Exception:
                    # An uncaught exception here would otherwise propagate
                    # into ThreadingHTTPServer's request thread, which drops
                    # the connection rather than returning a response. The
                    # browser's fetch() then rejects, and the page reports
                    # "lost contact with the kernel" -- true, but useless: it
                    # reads as a network problem, not as "there is a bug in
                    # this screen". Recovering here and reporting it through
                    # the interface's own message line, in the vocabulary the
                    # user is already looking at, is far more diagnosable.
                    log.exception("error handling key %r", key)
                    self.runner.state.note(
                        "internal error handling that key -- see the kernel's log for a "
                        "traceback. The rest of the interface should still work.", "error")
            try:
                html = self._fragment()
            except Exception:
                # Rendering itself failing is rarer and worse: state.note()
                # above may not even be visible if the render is what broke.
                # Fall back to plain, dependency-free HTML so the page still
                # shows *something* rather than going permanently blank.
                log.exception("error rendering the interface")
                html = (
                    "<div style='color:#B04A00;font-weight:600'>"
                    "Something went wrong rendering the interface.<br>"
                    "Check the kernel's log/terminal output for a traceback.</div>"
                )
            return {
                "html": html,
                "written": [str(p) for p in self.runner.written],
                "running": self.runner.state.running,
                "protocol": hasattr(self.runner, "close_requested"),
                "close_requested": getattr(self.runner, "close_requested", False),
            }


def run_web(runner, *, open_browser: bool = False, show_iframe: bool = True):
    """Serve the builder and embed it in the notebook cell.

    Returns the runner; ``.figure`` and ``.written`` fill in when you
    generate, exactly as with the other non-blocking displays.

    ``open_browser`` defaults to off: the embedded iframe already takes
    keyboard focus and delivers arrow keys, so a separate tab is redundant
    for the common case of editing entirely inside the notebook. Pass
    ``open_browser=True`` for a bigger window, or on a frontend that cannot
    render the iframe (the printed URL always works either way).
    """
    server = BuilderServer(runner).start()
    runner.server = server  # type: ignore[attr-defined]
    url = server.url

    if show_iframe:
        try:
            from IPython.display import HTML, display

            display(HTML(
                f'<p style="font:13px ui-monospace,monospace;margin:0 0 6px">'
                f'Builder running at <a href="{url}" target="_blank">{url}</a> &mdash; '
                f'click inside the frame below, then use the arrow keys.</p>'
                f'<iframe src="{url}" width="100%" height="560" '
                f'style="border:1px solid #c9c9c9;border-radius:6px"></iframe>'
            ))
        except ImportError:
            pass

    if open_browser:
        try:
            webbrowser.open(url)
        except Exception:  # headless, no browser configured
            log.debug("could not open a browser", exc_info=True)

    if hasattr(runner, "close_requested"):
        print(f"Protocol builder: {url}")
    else:
        print(f"Plot builder: {url}\n"
              f"Arrow keys work there. The figure appears on this object's .figure once you generate.")
    return runner
