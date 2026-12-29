"""pygeofetch monitor is registered and searches a real provider (#58)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from click.testing import CliRunner

import pygeofetch
from pygeofetch.cli.main import cli


class FakeClient:
    calls: list = []
    scenes: list = []

    def search(self, query, providers=None):
        FakeClient.calls.append((query, providers))
        return FakeClient.scenes


def _scene(day, track=73):
    return SimpleNamespace(datetime=f"2023-01-{day:02d}T05:00:00", relative_orbit=track)


@pytest.fixture
def invoke(monkeypatch, tmp_path):
    monkeypatch.setattr(pygeofetch, "PyGeoFetch", FakeClient)
    FakeClient.calls = []

    def _invoke(command, *args):
        base = ["monitor", command, "--state-db", str(tmp_path / "state.db")]
        if command == "run":
            base += ["--bbox", "16,48,17,49"]
        return CliRunner().invoke(cli, [*base, *args], obj={})

    return _invoke


@pytest.mark.parametrize("args", [[], ["run"], ["history"]])
def test_help(args):
    assert CliRunner().invoke(cli, ["monitor", *args, "--help"], obj={}).exit_code == 0


def test_run_searches_a_provider_and_history_shows_the_status(invoke):
    FakeClient.scenes = [_scene(1), _scene(13), _scene(25)]
    r = invoke("run", "--relative-orbit", "73", "--start-date", "2023-01-01")
    assert r.exit_code == 0, r.output
    assert "2023-01-13" in r.output
    query, providers = FakeClient.calls[0]
    assert providers == ["alaska_satellite_facility"]
    assert query.relative_orbit == 73 and str(query.start_date)[:10] == "2023-01-01"
    assert "[success]" in invoke("history").output


def test_scenes_from_two_tracks_are_refused(invoke):
    FakeClient.scenes = [_scene(1, 73), _scene(2, 124)]
    r = invoke("run")
    assert r.exit_code != 0 and "--relative-orbit" in r.output


def test_a_full_result_page_is_reported(invoke):
    FakeClient.scenes = [_scene(1), _scene(13)]
    assert "dates may be" in invoke("run", "--max-results", "2").output
