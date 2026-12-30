"""Apply configuration as CLI defaults without overriding explicit flags."""

from pathlib import Path
from typing import Any

import click
from click.core import ParameterSource

from pygeofetch.config.settings import configured_value


def config_path() -> Path | None:
    ctx = click.get_current_context(silent=True)
    filename = (ctx.obj or {}).get("config_file") if ctx else None
    return Path(filename).resolve() if filename else None


def cli_default(section: str, field: str, param: str, value: Any) -> Any:
    ctx = click.get_current_context()
    if ctx.get_parameter_source(param) is ParameterSource.DEFAULT:
        return configured_value(section, field, value, config_path())
    return value


def client_kwargs() -> dict[str, Any]:
    """Forward the CLI's explicit config path and chosen log level."""
    ctx = click.get_current_context()
    obj = ctx.obj or {}
    result: dict[str, Any] = {}
    path = config_path()
    if path is not None:
        result["config_path"] = path
    if obj.get("log_level") is not None:
        result["log_level"] = obj["log_level"]
    return result
