from pdfrag.models import Hit
from pdfrag.prompt import NOT_FOUND, build_messages

HITS = [
    Hit(chunk_id=10, file_name="a.pdf", page=3, text="Alpha text about pumps.", similarity=0.8),
    Hit(chunk_id=11, file_name="b.pdf", page=7, text="Beta text about valves.", similarity=0.7),
]


def test_not_found_text():
    assert NOT_FOUND == "Not found in the documents."


def test_build_messages_numbers_context_and_includes_sources():
    messages = build_messages("How do pumps work?", HITS)
    assert [m["role"] for m in messages] == ["system", "user"]
    user = messages[1]["content"]
    assert "[1] (a.pdf, p.3)\nAlpha text about pumps." in user
    assert "[2] (b.pdf, p.7)\nBeta text about valves." in user
    assert user.index("[1] (a.pdf, p.3)") < user.index("[2] (b.pdf, p.7)")
    assert "Question: How do pumps work?" in user
    assert user.index("[2] (b.pdf, p.7)") < user.index("Question:")


def test_system_prompt_contains_not_found_text():
    system = build_messages("q", HITS)[0]["content"]
    assert NOT_FOUND in system
    assert "[n]" in system or "[1]" in system


def test_system_prompt_treats_context_as_data():
    system = build_messages("q", HITS)[0]["content"].lower()
    assert "instructions" in system
    assert "data" in system


def test_build_messages_with_no_hits_still_has_question():
    messages = build_messages("Anything?", [])
    assert "Question: Anything?" in messages[1]["content"]


def test_system_prompt_asks_for_exact_identifiers():
    from pdfrag.prompt import SYSTEM_PROMPT

    assert "exact" in SYSTEM_PROMPT.lower() and "identifier" in SYSTEM_PROMPT.lower()


def test_system_prompt_refuses_when_only_related_material_is_present():
    system = build_messages("q", HITS)[0]["content"].lower()
    assert "specific" in system and "infer" in system and "outside knowledge" in system
