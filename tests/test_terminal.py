import pytest

from pdfrag import cli, factory
from pdfrag.terminal import safe_for_terminal
from tests.stubs import StubGenerator
from tests.test_cli import geo, stubs, test_db  # noqa: F401  (fixtures)

ESC = "\x1b"


def test_strips_escape_sequences_and_control_chars():
    text = f"ok{ESC}[2J{ESC}]0;title\x07\rfake\x00\x08\x9bend"
    cleaned = safe_for_terminal(text)
    assert ESC not in cleaned and "\r" not in cleaned and "\x07" not in cleaned
    assert "\x00" not in cleaned and "\x08" not in cleaned and "\x9b" not in cleaned
    assert cleaned.startswith("ok") and cleaned.endswith("end")


def test_keeps_newlines_tabs_and_unicode():
    text = "line one\n\tindented — café 日本 ✓"
    assert safe_for_terminal(text) == text


@pytest.mark.db
def test_ask_output_has_no_control_chars(geo, monkeypatch, capsys):
    tokens = [f"Basalt {ESC}[31mlava", " erupts\r [1].\x07"]
    monkeypatch.setattr(factory, "make_generator", lambda settings: StubGenerator(tokens))
    assert cli.main(["ask", "Volcanoes erupt molten basalt lava from deep magma chambers?"]) == 0
    out = capsys.readouterr().out
    assert ESC not in out and "\r" not in out and "\x07" not in out
    assert "Basalt [31mlava erupts [1]." in out


def test_error_messages_are_sanitized(capsys):
    assert cli._fail(f"bad {ESC}[2Jname") == 1
    assert ESC not in capsys.readouterr().err
