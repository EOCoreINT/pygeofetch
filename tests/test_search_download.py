"""
Integration tests for PyGeoFetch search and download flows.

These tests use mocked HTTP responses to avoid real API calls.
"""

from __future__ import annotations

import time
from unittest.mock import MagicMock, patch

import pytest
from click.testing import CliRunner

from pygeofetch.cli.main import cli
from pygeofetch.core.engine import PyGeoFetch
from pygeofetch.core.searcher import FederatedSearcher
from pygeofetch.models.download_task import DownloadOptions
from pygeofetch.models.search_query import BoundingBox, SearchQuery
from pygeofetch.providers.base import SearchError
from pygeofetch.utils.retry_handler import CircuitBreakerOpenError


@pytest.fixture
def engine():
    return PyGeoFetch(log_level="WARNING")


@pytest.fixture
def query():
    return SearchQuery(
        bbox=BoundingBox.from_string("-74.1,40.6,-73.7,40.9"),
        start_date="2024-01-01",
        end_date="2024-03-01",
        cloud_cover_max=30.0,
        max_results=5,
    )


class TestFederatedSearch:
    @pytest.mark.parametrize("policy, attempts", [("skip", 1), ("retry", 3)])
    def test_persistent_failure_keeps_other_results(
        self, query, sample_satellite_data, policy, attempts
    ):
        query.on_provider_failure = policy
        searcher = FederatedSearcher()
        provider = searcher._get_provider("aws_earth")
        searcher.cache.set(query, "usgs", [sample_satellite_data])
        with (
            patch.object(
                provider, "search", side_effect=RuntimeError("offline")
            ) as run,
            patch("pygeofetch.utils.retry_handler.time.sleep"),
        ):
            assert searcher.search(query, ["aws_earth", "usgs"]) == [
                sample_satellite_data
            ]
        assert run.call_count == attempts

    def test_retry_recovers_and_caches_results(self, query, sample_satellite_data):
        query.on_provider_failure = "retry"
        searcher = FederatedSearcher()
        provider = searcher._get_provider("usgs")
        with (
            patch.object(
                provider,
                "search",
                side_effect=[TimeoutError(), [sample_satellite_data]],
            ) as run,
            patch("pygeofetch.utils.retry_handler.time.sleep"),
        ):
            assert searcher.search(query, ["usgs"]) == [sample_satellite_data]
            assert searcher.search(query, ["usgs"]) == [sample_satellite_data]
        assert run.call_count == 2

    def test_skip_does_not_retry_after_timeout(self, query):
        searcher = FederatedSearcher()
        provider = searcher._get_provider("usgs")
        with patch.object(provider, "search", side_effect=[TimeoutError(), []]) as run:
            assert searcher.search(query, ["usgs"]) == []
        run.assert_called_once()

    def test_abort_names_the_provider_and_preserves_the_cause(self, query):
        query.on_provider_failure = "abort"
        searcher = FederatedSearcher()
        provider = searcher._get_provider("usgs")
        timeout = TimeoutError()
        with patch.object(provider, "search", side_effect=[timeout, []]) as run:
            with pytest.raises(SearchError, match="usgs") as error:
                searcher.search(query, ["usgs"])
        assert error.value.__cause__ is timeout
        run.assert_called_once()

    def test_retry_with_a_slow_provider_keeps_other_results(
        self, query, sample_satellite_data
    ):
        """Three slow attempts must not run past the limit for the whole search."""
        query.on_provider_failure = "retry"
        searcher = FederatedSearcher(timeout_per_provider=0.2)
        slow = searcher._get_provider("aws_earth")
        searcher.cache.set(query, "usgs", [sample_satellite_data])

        def time_out(_query):
            time.sleep(0.18)
            raise TimeoutError

        with (
            patch.object(slow, "search", side_effect=time_out) as run,
            patch(
                "pygeofetch.utils.retry_handler.RetryConfig.get_delay", return_value=0
            ),
            patch("pygeofetch.core.searcher._RETRY_BACKOFF_SECONDS", 0),
        ):
            assert searcher.search(query, ["aws_earth", "usgs"]) == [
                sample_satellite_data
            ]
        assert run.call_count == 3

    def test_retry_respects_open_circuit(self, query):
        query.on_provider_failure = "retry"
        searcher = FederatedSearcher()
        with patch.object(
            searcher, "_search_provider", side_effect=CircuitBreakerOpenError("open")
        ) as run:
            assert searcher.search(query, ["usgs"]) == []
        run.assert_called_once()

    def test_cli_abort_reports_the_failed_provider(self):
        with patch.object(
            FederatedSearcher, "_search_provider", side_effect=RuntimeError("offline")
        ) as run:
            result = CliRunner().invoke(
                cli,
                [
                    "search",
                    "run",
                    "--providers",
                    "aws_earth",
                    "--on-provider-failure",
                    "abort",
                ],
            )
        assert result.exit_code == 1
        assert "Error: Search failed for aws_earth: offline" in result.output
        assert "No results found" not in result.output
        run.assert_called_once()

    def test_search_with_no_providers_returns_empty(self, engine, query):
        query.providers = []
        results = engine.search(query, providers=[])
        assert results == []

    def test_search_result_cache(self, engine, query, sample_results):
        """Second identical search should hit the cache."""
        searcher = engine.searcher
        searcher.cache.clear()

        # Pre-populate cache manually
        searcher.cache.set(query, "aws_earth", sample_results)
        cached = searcher.cache.get(query, "aws_earth")
        assert cached == sample_results

    def test_deduplicate_removes_dupes(self, engine, sample_results):
        # Add duplicates
        duped = sample_results + sample_results
        deduped = engine.searcher._deduplicate(duped)
        assert len(deduped) == len(sample_results)

    def test_score_results(self, engine, query, sample_results):
        scored = engine.searcher._score_results(sample_results, query)
        assert all(s.score is not None for s in scored)
        assert all(0 <= s.score <= 1.0 for s in scored)

    def test_save_and_load_results(self, engine, sample_results, tmp_path):
        path = tmp_path / "results.geojson"
        engine.searcher.save_results(sample_results, path)
        assert path.exists()

        loaded = FederatedSearcher.load_results(path)
        assert len(loaded) == len(sample_results)

    def test_to_geojson(self, engine, sample_results):
        fc = engine.searcher.to_geojson(sample_results)
        assert fc["type"] == "FeatureCollection"
        assert len(fc["features"]) == len(sample_results)


class TestDownloadFlow:
    def test_download_from_file(self, engine, tmp_geojson, tmp_path):
        """download_from_file should call downloader with loaded items."""
        options = DownloadOptions(parallel=1, retry_attempts=0)

        # Mock the actual provider download to avoid network calls
        mock_result = MagicMock()
        mock_result.success = True
        mock_result.bytes_downloaded = 1024
        mock_result.total_size_mb = 0.001
        mock_result.duration_seconds = 0.1
        mock_result.output_paths = []

        with patch.object(
            engine.downloader, "download_many", return_value=[mock_result]
        ) as mock_dl:
            results = engine.download_from_file(tmp_geojson, tmp_path, options)
            assert mock_dl.called
            assert results == [mock_result]

    # def test_download_single_item(self, engine, sample_satellite_data, tmp_path):
    #     """download() with a single SatelliteData wraps it in a list."""
    #     mock_result = MagicMock()
    #     mock_result.success = True
    #     mock_result.output_paths = []

    #     with patch.object(engine.downloader, "download_many", return_value=[mock_result]) as mock_dl:

    #         call_args = mock_dl.call_args
    #         data_arg = call_args[0][0]
    #         assert isinstance(data_arg, list)
    #         assert len(data_arg) == 1


class TestEngineStatus:
    def test_status_keys(self, engine):
        status = engine.status()
        assert "version" in status
        assert "providers_authenticated" in status
        assert "providers_free" in status
        assert "cache_entries" in status

    def test_clear_cache(self, engine, query, sample_results):
        engine.searcher.cache.set(query, "aws_earth", sample_results)
        count = engine.clear_cache()
        assert count >= 1

    def test_add_credentials(self, engine):
        # Should not raise
        engine.add_credentials("usgs", username="u", password="p")
        entries = engine.auth.list()
        providers = [e["provider"] for e in entries]
        assert "usgs" in providers
