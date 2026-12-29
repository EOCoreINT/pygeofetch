"""
Tests that the monitor command group is registered on the main CLI.

Regression test: pygeofetch/cli/monitor_commands.py defined the group,
but cli/main.py never registered it, so `pygeofetch monitor --help`
failed with "No such command 'monitor'".
"""

from __future__ import annotations

import pytest
from click.testing import CliRunner

from pygeofetch.cli.main import cli


@pytest.mark.parametrize(
    "args",
    [
        ["monitor", "--help"],
        ["monitor", "run", "--help"],
        ["monitor", "history", "--help"],
    ],
)
def test_monitor_help(args):
    result = CliRunner().invoke(cli, args)
    assert result.exit_code == 0, result.output


def test_monitor_listed_in_main_help():
    result = CliRunner().invoke(cli, ["--help"])
    assert result.exit_code == 0
    assert "monitor" in result.output
