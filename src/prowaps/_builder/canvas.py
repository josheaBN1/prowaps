"""Display-independent builder frames and list scrolling."""

from dataclasses import dataclass, field
from dataclasses import replace

@dataclass(frozen=True)
class Span:
    text: str
    colour: str = ""
    bold: bool = False
    invert: bool = False
    dim: bool = False


Line = list[Span]


@dataclass
class Canvas:
    title: str = ""
    subtitle: str = ""
    lines: list[Line] = field(default_factory=list)
    footer: list[str] = field(default_factory=list)
    message: str = ""
    message_kind: str = "info"

    def plain(self) -> list[str]:
        """The whole canvas as text, for tests and for a dumb terminal."""
        return ["".join(s.text for s in line) for line in self.lines]


def clip_line(line: Line, width: int) -> Line:
    out: Line = []
    used = 0
    for span in line:
        if used >= width:
            break
        text = span.text[: width - used]
        out.append(span if len(text) == len(span.text) else replace(span, text=text))
        used += len(text)
    if used < width:
        out.append(Span(" " * (width - used)))
    return out


def window(cursor: int, total: int, height: int) -> range:
    if total <= height:
        return range(total)
    start = max(0, min(cursor - height // 2, total - height))
    return range(start, start + height)


def side_by_side(left: list[Line], right: list[Line], left_width: int) -> list[Line]:
    out: list[Line] = []
    for i in range(max(len(left), len(right))):
        line: Line = list(left[i]) if i < len(left) else []
        # A row's own text -- a long detail line, a long source path -- can
        # run past left_width. Clip it here rather than just padding when
        # short, or an overlong row pushes the divider and the schematic
        # sideways for that one line only, breaking the vertical alignment
        # every other line relies on.
        line = clip_line(line, left_width)
        line.append(Span(" | ", dim=True))
        if i < len(right):
            line.extend(right[i])
        out.append(line)
    return out
