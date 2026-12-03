"""HTML -> a flat list of text blocks (stdlib only).

Each block is a dict: {"tag": "h2" | "p" | "li" | "tr" | ..., "text": str, "ids": [ids of
enclosing elements, outermost first]}. Table rows become one block whose cells are joined
with " | " (or a space for GDPR-style "(a) text" point rows, see `row_sep`).
"""

import html
import re
from html.parser import HTMLParser

BLOCK_TAGS = {"h1", "h2", "h3", "h4", "h5", "h6", "p", "li", "tr", "dt", "dd", "blockquote", "pre",
              "caption", "figcaption"}
SKIP_TAGS = {"script", "style", "noscript", "svg", "nav", "header", "footer", "form", "button",
             "select", "template", "iframe"}
VOID_TAGS = {"br", "img", "hr", "meta", "link", "input", "col", "area", "base", "wbr", "source"}
SPACE = re.compile(r"\s+")


class _Parser(HTMLParser):
    def __init__(self, row_sep):
        super().__init__(convert_charrefs=True)
        self.row_sep = row_sep
        self.blocks = []
        self.stack = []          # (tag, id) of open elements
        self.skip = 0            # depth inside SKIP_TAGS
        self.current = None      # block being collected
        self.cells = None        # cells of the current table row

    def _ids(self):
        return [i for _, i in self.stack if i]

    def _flush(self):
        if self.current is not None:
            text = SPACE.sub(" ", "".join(self.current["parts"])).strip()
            if text:
                self.blocks.append({"tag": self.current["tag"], "text": text, "ids": self.current["ids"]})
            self.current = None

    def handle_starttag(self, tag, attrs):
        if tag in VOID_TAGS:
            if tag == "br" and self.current is not None:
                self.current["parts"].append(" ")
            return
        attrs = dict(attrs)
        self.stack.append((tag, attrs.get("id")))
        if tag in SKIP_TAGS or "display:none" in (attrs.get("style") or "").replace(" ", ""):
            self.skip += 1
            return
        if self.skip:
            return
        if tag == "tr":
            self._flush()
            self.cells = []
            return
        if tag in ("td", "th") and self.cells is not None:
            self.cells.append([])
            return
        if tag in BLOCK_TAGS and self.cells is None:
            # A block inside a block (p inside li): start a new block.
            self._flush()
            self.current = {"tag": tag, "parts": [], "ids": self._ids()}

    def handle_endtag(self, tag):
        if tag in VOID_TAGS:
            return
        # Pop to the matching open tag (tolerates unclosed <p>, <li>).
        for k in range(len(self.stack) - 1, -1, -1):
            if self.stack[k][0] == tag:
                popped = self.stack[k:]
                del self.stack[k:]
                break
        else:
            return
        for t, _ in popped:
            if t in SKIP_TAGS:
                self.skip = max(0, self.skip - 1)
        if self.skip:
            return
        if tag == "tr" and self.cells is not None:
            cells = [SPACE.sub(" ", "".join(c)).strip() for c in self.cells]
            text = self.row_sep.join(c for c in cells if c)
            if text:
                self.blocks.append({"tag": "tr", "text": text, "ids": self._ids()})
            self.cells = None
        elif tag in BLOCK_TAGS and self.cells is None:
            self._flush()

    def handle_data(self, data):
        if self.skip:
            return
        if self.cells is not None:
            if self.cells:
                self.cells[-1].append(data)
            return
        if self.current is None:
            if not data.strip():
                return
            # Loose text directly inside a div/section: its own paragraph.
            self.current = {"tag": "p", "parts": [], "ids": self._ids()}
        self.current["parts"].append(data)

    def close(self):
        super().close()
        self._flush()


def blocks(markup, row_sep=" | "):
    p = _Parser(row_sep)
    p.feed(markup)
    p.close()
    return p.blocks


def clean(text):
    return SPACE.sub(" ", html.unescape(text)).strip()
