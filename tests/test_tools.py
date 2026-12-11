import pytest
from app.agent.tools import execute_tool


def test_tool_registry_rejects_unregistered_tools():
    with pytest.raises(ValueError):
        execute_tool("run_shell_command", {"command": "whoami"})


def test_document_metadata_tool_returns_not_found():
    result = execute_tool("get_document_metadata", {"document_id": "no-such-document"})
    assert result["found"] is False
