import pytest
from pydantic import ValidationError

from app.harness.tools import TicketInput, ToolPolicy, ToolUnavailable, register_tool


def test_write_exec_and_unapproved_draft_are_rejected_at_registration():
    registry = {}
    for risk, approved in [("write_exec", True), ("write_draft", False)]:
        with pytest.raises(ToolUnavailable):
            register_tool(registry, ToolPolicy("other", "Test tool", TicketInput, risk, approved, 1))
    assert registry == {}


def test_ticket_input_rejects_unsupported_fields_and_blank_summary():
    with pytest.raises(ValidationError):
        TicketInput(summary="  ")
    with pytest.raises(ValidationError):
        TicketInput(summary="设备故障", dispatch=True)
