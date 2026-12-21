"""The notebook display, on top of ``anywidget``.

Same state machine, same :class:`~prowaps._builder.canvas.Canvas`; only the
surface changes. A focusable ``<div>`` forwards ``keydown`` to Python and
renders the canvas as styled HTML, so arrow keys drive the builder inside a
notebook cell exactly as they do in a terminal.

``anywidget`` rather than the older ``ipywidgets`` + ``ipyevents`` pairing:
one ESM implementation works in JupyterLab, Notebook 7, VS Code notebooks and
Colab, where ipyevents' behaviour varies by frontend.

Unlike the terminal, this does not block. The cell finishes immediately and
the widget stays live, so the figure appears on the returned
:class:`~prowaps.plot.tui.run.Runner` once you press generate -- not as the
cell's return value.

Notebook widget stacks are the least reliable part of this: a mismatch
between the frontend and the kernel can leave a widget that never renders,
with an error from the *frontend's* renderer rather than from anything
Python did. :func:`run_html` is the answer to that -- the same interface, the
same state machine, rendered as ordinary HTML output and driven by
``Runner.press("<down><enter>")`` instead of by live keystrokes. It needs no
widget machinery at all, so it works in any frontend, and
:func:`run_notebook` falls back to it automatically when the widget cannot be
built.
"""

from __future__ import annotations

import html as _html
import json

from .keys import from_js
from .canvas import Canvas, Span

_ESM = """
function render({ model, el }) {
  const box = document.createElement("div");
  box.className = "prowaps-builder";
  box.tabIndex = 0;

  const paint = () => { box.innerHTML = model.get("html"); };
  model.on("change:html", paint);
  paint();

  // Arrows, space and backspace scroll or navigate the page by default,
  // which would make the interface unusable inside a notebook cell.
  const swallow = ["ArrowUp", "ArrowDown", "ArrowLeft", "ArrowRight",
                   " ", "Enter", "Backspace", "Tab", "Escape"];
  let n = 0;
  box.addEventListener("keydown", (event) => {
    if (swallow.includes(event.key)) event.preventDefault();
    n += 1;
    model.set("keypress", JSON.stringify({
      key: event.key, shift: event.shiftKey, n: n,
    }));
    model.save_changes();
  });

  box.addEventListener("focus", () => box.classList.add("has-focus"));
  box.addEventListener("blur", () => box.classList.remove("has-focus"));

  el.appendChild(box);
  box.focus();
}
export default { render };
"""

_CSS = """
.prowaps-builder {
  font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  font-size: 12.5px; line-height: 1.25;
  white-space: pre; overflow-x: auto;
  padding: 10px 12px; border: 1px solid #c9c9c9; border-radius: 6px;
  background: #ffffff; color: #111111;
  outline: none;
}
.prowaps-builder.has-focus { border-color: #0072B2; box-shadow: 0 0 0 2px rgba(0,114,178,0.18); }
.prowaps-builder .hint { color: #666666; }
.prowaps-builder .rule { color: #bbbbbb; }
.prowaps-builder .sel  { background: #111111; color: #ffffff; }
.prowaps-builder .b    { font-weight: 650; }
.prowaps-builder .warn { color: #E69F00; font-weight: 650; }
.prowaps-builder .err  { color: #D55E00; font-weight: 650; }
.prowaps-builder .info { color: #0072B2; font-weight: 650; }
"""


def to_html(canvas: Canvas) -> str:
    """A canvas as HTML, mirroring what ``term.paint`` does with ANSI."""
    parts = [f"<span class='b'>{_html.escape(canvas.title)}</span>"]
    if canvas.subtitle:
        parts.append(f"<span class='hint'>{_html.escape(canvas.subtitle)}</span>")
    parts.append("<span class='rule'>" + "-" * 92 + "</span>")
    for line in canvas.lines:
        parts.append("".join(_span_html(s) for s in line).rstrip())
    parts.append("<span class='rule'>" + "-" * 92 + "</span>")
    for footer in canvas.footer:
        parts.append(f"<span class='hint'>{_html.escape(footer)}</span>")
    if canvas.message:
        kind = {"error": "err", "warn": "warn"}.get(canvas.message_kind, "info")
        parts.append(f"<span class='{kind}'>  {_html.escape(canvas.message)}</span>")
    return "\n".join(parts)


def _span_html(span: Span) -> str:
    text = _html.escape(span.text)
    classes = []
    styles = []
    if span.invert:
        classes.append("sel")
    if span.bold:
        classes.append("b")
    if span.dim:
        classes.append("hint")
    if span.colour and not span.invert:
        styles.append(f"color:{span.colour}")
    if not classes and not styles:
        return text
    attrs = ""
    if classes:
        attrs += f" class='{' '.join(classes)}'"
    if styles:
        attrs += f" style='{';'.join(styles)}'"
    return f"<span{attrs}>{text}</span>"


def build_widget(runner):
    """The live widget. Separated from :func:`run_notebook` so it is testable."""
    try:
        import anywidget
        import traitlets
    except ImportError as exc:  # pragma: no cover - depends on the install
        raise RuntimeError(
            "the notebook display needs anywidget. Install the extra: "
            "pip install 'prowaps[notebook]'"
        ) from exc

    class BuilderWidget(anywidget.AnyWidget):
        _esm = _ESM
        _css = _CSS
        html = traitlets.Unicode("").tag(sync=True)
        keypress = traitlets.Unicode("").tag(sync=True)

    widget = BuilderWidget()

    def repaint() -> None:
        widget.html = to_html(runner.frame(92, 30))

    def on_key(change) -> None:
        if not change["new"]:
            return
        try:
            payload = json.loads(change["new"])
        except ValueError:  # pragma: no cover - defensive
            return
        if not runner.state.running:
            return
        runner.send(from_js(payload.get("key", ""), shift=bool(payload.get("shift"))))
        repaint()

    widget.observe(on_key, names="keypress")
    # So `runner.press(...)` repaints the widget too, not just the HTML display.
    runner.on_change = lambda r: repaint()
    repaint()
    return widget


def run_notebook(runner):
    """Show the builder as a live widget, falling back to HTML if it cannot be.

    Returns the runner, which is also what the caller gets back from
    :func:`~prowaps.plot.tui.run.build_plot` -- ``.figure`` and ``.written``
    fill in once you generate.
    """
    from IPython.display import display

    try:
        widget = build_widget(runner)
    except RuntimeError as exc:
        print(f"{exc}\nFalling back to the widget-free display.\n")
        return run_html(runner)

    display(widget)
    print("Click the panel, then use the arrow keys.\n"
          "If nothing appears above, your notebook's widget stack cannot render it -- "
          "use backend='html' instead.\n"
          "The figure appears on this object's .figure once you generate.")
    return runner


def run_html(runner):
    """The widget-free notebook display: HTML output, driven by ``press``.

    No ipywidgets, no anywidget, no comms -- just an output area this
    rewrites in place. Live keystrokes are not possible without a widget, so
    keys arrive through ``runner.press("<down><enter>")``, which repaints.
    """
    from IPython.display import HTML, display

    # display_id gives a handle that can be updated in place. Outside a live
    # frontend (a plain script, a bare REPL) there is nothing to update and it
    # returns None, so fall back to appending a fresh frame.
    handle = display(HTML(_frame_html(runner)), display_id=True)

    def repaint(r) -> None:
        frame = HTML(_frame_html(r))
        if handle is None:
            display(frame)
        else:
            handle.update(frame)

    runner.on_change = repaint
    print("Drive it with .press(\"<down><enter>\") -- named keys in angle brackets\n"
          "  <up> <down> <left> <right> <enter> <esc> <back> <space>, anything else typed literally.\n"
          "The panel above repaints in place. The figure appears on .figure once you generate.")
    return runner


def _frame_html(runner) -> str:
    return f"<style>{_CSS}</style><div class='prowaps-builder'>{to_html(runner.frame(92, 30))}</div>"
