"""Make untrusted text safe to print to a terminal.

Model output and file names can carry text from ingested PDFs. Escape
sequences or other control characters in that text could clear the screen,
rewrite earlier lines or change the window title, so they are removed before
anything is written to stdout or stderr. Newlines and tabs are kept.
"""

import re

_CONTROL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]")


def safe_for_terminal(text: str) -> str:
    """``text`` without C0/C1 control characters (``\\n`` and ``\\t`` are kept)."""
    return _CONTROL.sub("", text)
