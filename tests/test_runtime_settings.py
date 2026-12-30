"""Regression coverage for configuration reaching the runtime (#57)."""

import os
from pathlib import Path
from unittest.mock import patch

import pytest
from click.testing import CliRunner

from pygeofetch.cli.main import cli
from pygeofetch.config.settings import get_settings, reset_settings
from pygeofetch.core.cache_manager import CacheManager
from pygeofetch.core.engine import PyGeoFetch
from pygeofetch.models import DownloadOptions, SearchQuery


@pytest.fixture(autouse=True)
def isolated_config(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.chdir(tmp_path)
    for name in list(os.environ):
        if name.upper().startswith("PYGEOFETCH_"):
            monkeypatch.delenv(name)
    reset_settings()
    yield home
    reset_settings()


def test_no_config_preserves_model_defaults():
    assert get_settings().download.parallel == 2
    assert get_settings().download.verify_checksum is True
    opts = DownloadOptions()
    assert (opts.parallel, opts.verify_checksum, opts.chunk_size_mb) == (4, False, 16.0)


def test_file_env_and_explicit_model_values(isolated_config, monkeypatch):
    folder = isolated_config / ".pygeofetch"
    folder.mkdir()
    (folder / "config.yaml").write_text(
        "download:\n  parallel: 5\n  verify_checksum: true\n"
        "search:\n  max_results: 42\n",
        encoding="utf-8",
    )
    assert DownloadOptions().parallel == 5
    assert DownloadOptions().verify_checksum is True
    assert SearchQuery().max_results == 42
    Path(".pygeofetch.yaml").write_text("download:\n  parallel: 6\n", encoding="utf-8")
    reset_settings()
    assert DownloadOptions().parallel == 6
    monkeypatch.setenv("PYGEOFETCH_DOWNLOAD__PARALLEL", "7")
    assert DownloadOptions().parallel == 6  # cached until reset
    reset_settings()
    assert get_settings().download.parallel == 7
    assert get_settings().download.verify_checksum is True
    assert DownloadOptions().parallel == 7
    assert DownloadOptions(parallel=4, verify_checksum=False).parallel == 4
    assert DownloadOptions(verify_checksum=False).verify_checksum is False
    assert SearchQuery(max_results=100).max_results == 100


def test_cli_search_defaults_and_explicit_flag(monkeypatch):
    monkeypatch.setenv("PYGEOFETCH_SEARCH__MAX_RESULTS", "7")
    runner = CliRunner()
    with patch(
        "pygeofetch.core.searcher.FederatedSearcher.search", return_value=[]
    ) as search:
        result = runner.invoke(cli, ["search", "run"])
        assert result.exit_code == 0, result.output
        assert search.call_args.args[0].max_results == 7
        result = runner.invoke(cli, ["search", "run", "--max-results", "100"])
        assert result.exit_code == 0, result.output
        assert search.call_args.args[0].max_results == 100


def test_cli_config_set_and_download_options(tmp_geojson):
    runner = CliRunner()
    assert (
        runner.invoke(cli, ["config", "set", "download.parallel", "7"]).exit_code == 0
    )
    assert (
        runner.invoke(
            cli, ["config", "set", "download.verify_checksum", "true"]
        ).exit_code
        == 0
    )
    with patch(
        "pygeofetch.core.downloader.AdaptiveDownloader.download_many", return_value=[]
    ) as download:
        command = ["download", "run", "--from-search", str(tmp_geojson)]
        result = runner.invoke(cli, command)
        assert result.exit_code == 0, result.output
        options = download.call_args.args[2]
        assert (options.parallel, options.verify_checksum) == (7, True)
        result = runner.invoke(
            cli,
            command
            + [
                "--parallel",
                "2",
                "--no-verify-checksum",
                "--retry",
                "0",
                "--retry-delay",
                "0",
            ],
        )
        assert result.exit_code == 0, result.output
        options = download.call_args.args[2]
        assert (options.parallel, options.verify_checksum) == (2, False)
        assert (options.retry_attempts, options.retry_delay_seconds) == (0, 0)


def test_explicit_config_file_at_engine_and_cli(
    tmp_path, sample_satellite_data, monkeypatch
):
    path = tmp_path / "custom.yaml"
    path.write_text(
        "download:\n  parallel: 8\n  retry_attempts: 0\n"
        "search:\n  max_results: 33\n  page_size: 19\n  cache_ttl_seconds: 14\n"
        "cache:\n  enabled: false\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("PYGEOFETCH_DOWNLOAD__PARALLEL", "9")
    sb = PyGeoFetch(config_path=path)
    assert sb.searcher.cache.ttl == 14
    with patch.object(sb.searcher, "search", return_value=[]) as search:
        q = SearchQuery()
        sb.search(q)
        resolved = search.call_args.args[0]
        assert (resolved.max_results, resolved.page_size) == (33, 19)
        assert resolved.to_stac_filter()["limit"] == 19
        assert search.call_args.kwargs["use_cache"] is False
        sb.search(SearchQuery(max_results=100), use_cache=True)
        assert search.call_args.args[0].max_results == 100
        assert search.call_args.kwargs["use_cache"] is True
        assert q.max_results == 100
    with patch.object(sb.downloader, "download_many", return_value=[]) as download:
        sb.download(sample_satellite_data, tmp_path)
        options = download.call_args.args[2]
        assert (options.parallel, options.retry_attempts) == (9, 0)
        sb.download(
            sample_satellite_data,
            tmp_path,
            DownloadOptions(parallel=4, retry_attempts=3),
        )
        options = download.call_args.args[2]
        assert (options.parallel, options.retry_attempts) == (4, 3)
    with patch(
        "pygeofetch.core.searcher.FederatedSearcher.search", return_value=[]
    ) as search:
        result = CliRunner().invoke(
            cli, ["--config", str(path), "search", "run", "--cache"]
        )
        assert result.exit_code == 0, result.output
        assert search.call_args.args[0].max_results == 33
        assert search.call_args.args[0].page_size == 19
        assert search.call_args.kwargs["use_cache"] is True


def test_disk_cache_and_ttl_cli(tmp_path):
    runner = CliRunner()
    assert runner.invoke(cli, ["cache", "ttl", "set", "42"]).exit_code == 0
    assert "42 seconds" in runner.invoke(cli, ["cache", "ttl", "show"]).output
    manager = CacheManager(cache_dir=tmp_path)
    assert manager.ttl == 42
    assert CacheManager(cache_dir=tmp_path, ttl_seconds=0).ttl == 0


def test_config_reset_and_legacy_settings():
    runner = CliRunner()
    result = runner.invoke(cli, ["config", "set", "search.sort_by", "cloud_cover"])
    assert result.exit_code == 0
    assert "no runtime effect" in result.output
    assert (
        "cloud_cover" in runner.invoke(cli, ["config", "get", "search.sort_by"]).output
    )
    assert SearchQuery().sort_by == "datetime"
    assert "verify_ssl" in runner.invoke(cli, ["config", "show", "--json"]).output
    result = runner.invoke(cli, ["config", "set", "download.parallel", "0"])
    assert result.exit_code != 0
    assert (
        runner.invoke(cli, ["config", "set", "download.parallel", "7"]).exit_code == 0
    )
    assert DownloadOptions().parallel == 7
    assert runner.invoke(cli, ["config", "reset", "--yes"]).exit_code == 0
    assert DownloadOptions().parallel == 4


def test_cli_unconfigured_defaults(tmp_geojson):
    runner = CliRunner()
    with patch(
        "pygeofetch.core.downloader.AdaptiveDownloader.download_many", return_value=[]
    ) as download:
        result = runner.invoke(
            cli, ["download", "run", "--from-search", str(tmp_geojson)]
        )
        assert result.exit_code == 0, result.output
        options = download.call_args.args[2]
        assert (
            options.parallel,
            options.retry_delay_seconds,
            options.verify_checksum,
        ) == (2, 5.0, False)


def test_configured_deduplicate(monkeypatch, sample_satellite_data):
    from pygeofetch.core.searcher import FederatedSearcher

    monkeypatch.setenv("PYGEOFETCH_SEARCH__DEDUPLICATE", "false")
    searcher = FederatedSearcher()
    with patch.object(
        searcher,
        "_search_provider",
        return_value=[sample_satellite_data, sample_satellite_data],
    ):
        assert len(searcher.search(SearchQuery(), providers=["usgs"])) == 2
    searcher = FederatedSearcher(deduplicate=True)
    with patch.object(
        searcher,
        "_search_provider",
        return_value=[sample_satellite_data, sample_satellite_data],
    ):
        assert len(searcher.search(SearchQuery(), providers=["usgs"])) == 1


def test_download_config_reaches_actual_worker_pool(
    monkeypatch, sample_results, successful_download_result, tmp_path
):
    from concurrent.futures import ThreadPoolExecutor

    from pygeofetch.core.downloader import AdaptiveDownloader

    monkeypatch.setenv("PYGEOFETCH_DOWNLOAD__PARALLEL", "7")
    downloader = AdaptiveDownloader()
    with (
        patch.object(downloader, "download", return_value=successful_download_result),
        patch(
            "pygeofetch.core.downloader.ThreadPoolExecutor", wraps=ThreadPoolExecutor
        ) as executor,
    ):
        results = downloader.download_many(sample_results, tmp_path)
        assert len(results) == len(sample_results)
        assert all(r.success for r in results)
        executor.assert_called_once_with(max_workers=7)


def test_configured_search_limit_reaches_actual_results(monkeypatch, sample_results):
    from pygeofetch.core.searcher import FederatedSearcher

    monkeypatch.setenv("PYGEOFETCH_SEARCH__MAX_RESULTS", "2")
    searcher = FederatedSearcher()
    with patch.object(searcher, "_search_provider", return_value=sample_results):
        assert len(searcher.search(SearchQuery(), providers=["usgs"])) == 2
        assert len(searcher.search(SearchQuery(max_results=4), providers=["usgs"])) == 4


def test_cache_enabled_and_explicit_use_cache(monkeypatch, sample_satellite_data):
    monkeypatch.setenv("PYGEOFETCH_CACHE__ENABLED", "false")
    sb = PyGeoFetch()
    provider = sb.searcher._get_provider("usgs")
    query = SearchQuery()
    with patch.object(provider, "search", return_value=[sample_satellite_data]) as run:
        sb.search(query, ["usgs"])
        sb.search(query, ["usgs"])
        assert run.call_count == 2
        sb.search(query, ["usgs"], use_cache=True)
        sb.search(query, ["usgs"], use_cache=True)
        assert run.call_count == 3
        sb.search(query, ["usgs"], use_cache=False)
        assert run.call_count == 4


def test_client_overrides_are_local(tmp_path):
    first = tmp_path / "first.yaml"
    second = tmp_path / "second.yaml"
    first.write_text("search:\n  max_results: 12\n  cache_ttl_seconds: 22\n")
    second.write_text("search:\n  max_results: 27\n")
    a = PyGeoFetch(config_path=first, cache_ttl=0)
    b = PyGeoFetch(config_path=second)
    assert a.searcher.cache.ttl == 0
    query = SearchQuery()
    for client, limit in [(a, 12), (b, 27), (a, 12)]:
        with patch.object(client.searcher, "search", return_value=[]) as search:
            client.search(query)
            assert search.call_args.args[0].max_results == limit
    assert query.max_results == SearchQuery().max_results == 100


def test_config_file_and_explicit_download_flags(tmp_path, tmp_geojson):
    path = tmp_path / "custom.yaml"
    path.write_text(
        "general:\n  output_dir: from-file\n  log_level: DEBUG\n"
        "download:\n  parallel: 8\n  retry_attempts: 2\n  overwrite: true\n"
        "  chunk_size_mb: 3\n  timeout_seconds: 12\n"
    )
    runner = CliRunner()
    base = ["--config", str(path)]
    run = ["download", "run", "--from-search", str(tmp_geojson)]
    with (
        patch("pygeofetch.core.engine.setup_logging") as logging,
        patch(
            "pygeofetch.core.downloader.AdaptiveDownloader.download_many",
            return_value=[],
        ) as download,
    ):
        result = runner.invoke(cli, base + run)
        assert result.exit_code == 0, result.output
        _, dest, opts = download.call_args.args
        assert logging.call_args.kwargs["level"] == "DEBUG"
        assert dest == Path("from-file")
        assert (
            opts.parallel,
            opts.overwrite,
            opts.chunk_size_mb,
            opts.timeout_seconds,
        ) == (8, True, 3, 12)
        result = runner.invoke(
            cli,
            base
            + ["--log-level", "INFO"]
            + run
            + ["--output", "explicit", "--no-overwrite", "--retry", "0"],
        )
        assert result.exit_code == 0, result.output
        _, dest, opts = download.call_args.args
        assert logging.call_args.kwargs["level"] == "INFO"
        assert dest == Path("explicit")
        assert opts.overwrite is False
        assert opts.retry_attempts == 0


def test_zero_ttl_and_file_env_precedence(tmp_path, monkeypatch):
    path = tmp_path / "ttl.yaml"
    path.write_text("cache:\n  ttl_seconds: 60\n")
    runner = CliRunner()
    command = ["--config", str(path), "cache", "ttl", "show"]
    assert "60 seconds" in runner.invoke(cli, command).output
    monkeypatch.setenv("PYGEOFETCH_CACHE__TTL_SECONDS", "0")
    reset_settings()
    assert "Cache TTL: 0 seconds" in runner.invoke(cli, command).output
    assert CacheManager(cache_dir=tmp_path).ttl == 0
    assert CacheManager(cache_dir=tmp_path, ttl_seconds=86400).ttl == 86400


@pytest.mark.parametrize(
    "key, value", [("search.max_results", "0"), ("download.retry_attempts", "11")]
)
def test_invalid_model_defaults_are_not_saved(isolated_config, key, value):
    result = CliRunner().invoke(cli, ["config", "set", key, value])
    assert result.exit_code != 0
    assert "Invalid value" in result.output
    assert not (isolated_config / ".pygeofetch" / "config.yaml").exists()
