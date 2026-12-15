"""Preserve native turn-taking labels without exposing transcripts."""

import pytest

from llm_platform.serving.easy_turn import parse_turn


@pytest.mark.parametrize(("label", "expected"), [
    ("INCOMPLETE", "continue"), ("COMPLETE", "complete"), ("BACKCHANNEL", "backchannel"), ("WAIT", "wait"),
])
def test_native_label_mapping(label: str, expected: str) -> None:
    event = parse_turn(f"Private speech <{label}>\n")
    assert event.model_dump(exclude_none=True) == {"type": "turn", "state": expected}


def test_native_label_must_be_terminal() -> None:
    with pytest.raises(ValueError, match="terminal label"):
        parse_turn("<complete> is not a terminal label")


def test_native_end_of_text_marker_is_ignored() -> None:
    assert parse_turn("Synthetic example <complete><|endoftext|>").state == "complete"
