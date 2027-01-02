"""
Federated search engine for PyGeoFetch.

Provides parallel search across multiple providers with result deduplication,
relevance scoring, caching, and STAC-compliant output.

Example::

    from pygeofetch.core.searcher import FederatedSearcher
    from pygeofetch.models.search_query import SearchQuery

    searcher = FederatedSearcher()
    results = searcher.search(
        SearchQuery(
            bbox=(-74.1, 40.6, -73.7, 40.9),
            start_date="2024-01-01",
            end_date="2024-06-01",
            cloud_cover_max=20,
        ),
        providers=["usgs", "copernicus", "aws_earth"],
    )

    # Export as GeoJSON FeatureCollection
    geojson = searcher.to_geojson(results)
"""

from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError, as_completed
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from pygeofetch.config.settings import get_settings
from pygeofetch.core.logging import (
    get_logger,
    print_provider_progress,
    print_search_header,
    print_search_results,
)
from pygeofetch.models.satellite_data import SatelliteData
from pygeofetch.providers.base import SearchError
from pygeofetch.utils.retry_handler import (
    CircuitBreakerOpenError,
    RetryConfig,
    retry_on_failure,
)

if TYPE_CHECKING:
    from pygeofetch.models.search_query import SearchQuery

logger = get_logger(__name__)

# "retry" policy: attempts per provider, and the longest total wait between them (1 s + 2 s).
_RETRY_ATTEMPTS = 3
_RETRY_BACKOFF_SECONDS = 3.0

# Providers searched only when named: esa_scihub was closed by ESA in 2023,
# google_earth_engine is not implemented, geoserver_generic needs a server
# address, and digitalglobe walks a whole catalogue (about 50 s per search).
_NOT_SEARCHED_BY_DEFAULT = (
    "esa_scihub",
    "google_earth_engine",
    "geoserver_generic",
    "digitalglobe",
)


class SearchCache:
    """Simple in-memory search result cache with TTL."""

    def __init__(self, ttl_seconds: int = 3600) -> None:
        self.ttl = ttl_seconds
        self._cache: dict[str, tuple[float, list[SatelliteData]]] = {}

    def _key(self, query: SearchQuery, provider: str) -> str:
        """Generate cache key from query and provider.

        Every field that can change what a provider returns is part of the key. The key used to cover only the bbox,
        dates, cloud range, satellites, collections and max_results, so two searches that differed only in
        ``product_type`` (S2MSI1C vs S2MSI2A, SLC vs GRD), polarisation, pass direction, processing levels or
        geometry got the first search's results back from the cache.
        """
        import hashlib

        try:
            fields = query.model_dump(
                mode="json", exclude={"timeout_seconds", "on_provider_failure"}
            )
        except (
            AttributeError
        ):  # not a pydantic model (duck-typed query objects in tests)
            fields = {k: v for k, v in vars(query).items() if not k.startswith("_")}
        data = json.dumps(
            {"provider": provider, "query": fields}, sort_keys=True, default=str
        )
        return hashlib.md5(data.encode()).hexdigest()

    def get(self, query: SearchQuery, provider: str) -> list[SatelliteData] | None:
        """Return cached results or None if expired/missing.

        Args:
            query: Search the results belong to.
            provider: Provider name.
        """
        key = self._key(query, provider)
        entry = self._cache.get(key)
        if entry is None:
            return None
        timestamp, results = entry
        if time.time() - timestamp > self.ttl:
            del self._cache[key]
            return None
        return results

    def set(
        self, query: SearchQuery, provider: str, results: list[SatelliteData]
    ) -> None:
        """Cache results for a query/provider pair."""
        key = self._key(query, provider)
        self._cache[key] = (time.time(), results)

    def clear(self) -> int:
        """Clear all cached entries. Returns number removed."""
        count = len(self._cache)
        self._cache.clear()
        return count


class FederatedSearcher:
    """
    Federated search engine that queries multiple providers in parallel.
    """

    def __init__(
        self,
        auth_manager: Any | None = None,
        cache_ttl: int | None = None,
        max_workers: int = 8,
        timeout_per_provider: int = 60,
        deduplicate: bool | None = None,
    ) -> None:
        self.auth_manager = auth_manager
        if cache_ttl is None:
            cache_ttl = get_settings().search.cache_ttl_seconds
        self.cache = SearchCache(ttl_seconds=cache_ttl)
        self.deduplicate = (
            get_settings().search.deduplicate if deduplicate is None else deduplicate
        )
        self.max_workers = max_workers
        self.timeout_per_provider = timeout_per_provider
        self._provider_instances: dict[str, Any] = {}

    def search(
        self,
        query: SearchQuery,
        providers: list[str] | None = None,
        use_cache: bool | None = None,
    ) -> list[SatelliteData]:
        """
        Execute a federated search across multiple providers.

        Failed providers are skipped by default. With ``retry``, each gets up
        to three attempts. With ``abort``, raise SearchError on the first failure.

        Args:
            query: What to search for.
            providers: Provider IDs to search. None uses ``query.providers``, or
                every provider that is free or has stored credentials. An empty
                list searches nothing.
            use_cache: Reuse saved results of the same search. None follows the
                settings.
        """
        if use_cache is None:
            use_cache = get_settings().cache.enabled
        if providers is None:
            providers = query.providers or self._get_available_providers()

        if not providers:
            logger.warning("No providers specified for search")
            return []

        # ── clean search header ───────────────────────────────────────────────
        import time as _st

        _t0_search = _st.time()
        _bbox = query.bbox or None
        _sd = getattr(query, "start_date", "—")
        _ed = getattr(query, "end_date", "—")

        # FIX: Robustly fetch the cloud cover limit, checking both possible
        # attribute names used in different versions of the SearchQuery model.
        _cc = (
            getattr(query, "cloud_cover_max", getattr(query, "cloud_cover", 100)) or 100
        )
        _pt = getattr(query, "product_type", None) or "any"

        print_search_header(providers, _bbox, _sd, _ed, _cc, _pt)

        all_results: list[SatelliteData] = []
        policy = getattr(query, "on_provider_failure", "skip")
        search_provider = self._search_provider
        search_timeout: float = self.timeout_per_provider * 2
        if policy == "retry":
            config = RetryConfig(
                attempts=_RETRY_ATTEMPTS, reraise_on=(CircuitBreakerOpenError,)
            )
            search_provider = retry_on_failure(config)(search_provider)
            # Leave time for every attempt. Otherwise one slow provider runs past
            # the limit and the results of all the others are lost.
            search_timeout = search_timeout * _RETRY_ATTEMPTS + _RETRY_BACKOFF_SECONDS

        with ThreadPoolExecutor(
            max_workers=min(self.max_workers, len(providers))
        ) as executor:
            futures = {
                executor.submit(
                    search_provider, provider_id, query, use_cache
                ): provider_id
                for provider_id in providers
            }

            for future in as_completed(futures, timeout=search_timeout):
                provider_id = futures[future]
                try:
                    results = future.result()
                except Exception as exc:
                    message = "timed out" if isinstance(exc, TimeoutError) else str(exc)
                    print_provider_progress(provider_id, "error", error=message[:60])
                    if policy == "abort":
                        for pending in futures:
                            pending.cancel()
                        raise SearchError(
                            f"Search failed for {provider_id}: {message}"
                        ) from exc
                    continue
                _pdur = _st.time() - _t0_search
                print_provider_progress(provider_id, "ok", len(results), _pdur)
                all_results.extend(results)

        # Deduplicate, score, and sort
        deduped = self._deduplicate(all_results) if self.deduplicate else all_results
        scored = self._score_results(deduped, query)
        sorted_results = sorted(scored, key=lambda x: x.score, reverse=True)

        # FIX: STRICT CLIENT-SIDE ENFORCEMENT
        # Some providers (like aws_earth) may ignore server-side cloud cover filters.
        # We must enforce the limit locally to guarantee the user's constraint is met.
        cloud_limit = (
            getattr(query, "cloud_cover_max", getattr(query, "cloud_cover", 100)) or 100
        )
        if cloud_limit < 100:
            filtered_results = [
                item
                for item in sorted_results
                if item.cloud_cover is None or item.cloud_cover <= cloud_limit
            ]
            # Note: We slice after filtering to ensure we return up to max_results
            # of VALID scenes, rather than padding with cloudy scenes.
            final = filtered_results[: query.max_results]
        else:
            final = sorted_results[: query.max_results]

        _elapsed = _st.time() - _t0_search
        print_search_results(final, elapsed=_elapsed)

        return final

    def _search_provider(
        self, provider_id: str, query: SearchQuery, use_cache: bool
    ) -> list[SatelliteData]:
        """Search a single provider, using cache if available."""
        if use_cache:
            cached = self.cache.get(query, provider_id)
            if cached is not None:
                logger.debug(
                    f"  {provider_id}: using cached results ({len(cached)} items)"
                )
                return cached

        provider = self._get_provider(provider_id)

        with provider._circuit_breaker:
            results = provider.search(query.copy_for_provider(provider_id))

        if use_cache:
            self.cache.set(query, provider_id, results)

        return results

    def _get_provider(self, provider_id: str) -> Any:
        """Get a provider instance with a fresh auth session."""
        from pygeofetch.providers import get_provider

        if provider_id in self._provider_instances:
            return self._provider_instances[provider_id]

        prov = get_provider(provider_id)
        if self.auth_manager and prov.REQUIRES_AUTH:
            try:
                session = self.auth_manager.authenticate(provider_id)
                prov.set_session(session)
            except Exception as exc:
                logger.warning(f"Auth for {provider_id} failed: {exc}")
        self._provider_instances[provider_id] = prov
        return prov

    def _get_available_providers(self) -> list[str]:
        """
        Return the providers searched when none are named: those that need no
        login, and those with stored credentials.

        Providers in ``_NOT_SEARCHED_BY_DEFAULT`` are left out. They are still
        searched when named.
        """
        from pygeofetch.providers import get_free_providers

        available = [
            p for p in get_free_providers() if p not in _NOT_SEARCHED_BY_DEFAULT
        ]
        if self.auth_manager:
            for item in self.auth_manager.list():
                provider = item["provider"]
                if provider not in available + list(_NOT_SEARCHED_BY_DEFAULT):
                    available.append(provider)
        return available

    def _deduplicate(self, results: list[SatelliteData]) -> list[SatelliteData]:
        """Remove duplicate scenes, preferring the first occurrence."""
        seen: dict[str, SatelliteData] = {}
        for item in results:
            key = f"{item.provider}:{item.id}"
            if key not in seen:
                seen[key] = item
        return list(seen.values())

    def _score_results(
        self, results: list[SatelliteData], query: SearchQuery
    ) -> list[SatelliteData]:
        """
        Assign relevance scores to results based on query matching.
        """
        if not results:
            return results

        now = datetime.utcnow()

        for item in results:
            score = 0.5  # Neutral baseline

            # Cloud cover score (0-100% → 0-0.4)
            if item.cloud_cover is not None:
                cloud_score = (100 - item.cloud_cover) / 100 * 0.4
                score = score * 0.6 + cloud_score

            # Recency score (within 1 year = 0-0.3)
            if item.datetime:
                try:
                    dt = (
                        item.datetime
                        if item.datetime.tzinfo is None
                        else item.datetime.replace(tzinfo=None)
                    )
                    days_old = max(0, (now - dt).days)
                    recency = max(0, 1 - days_old / 365) * 0.3
                    score += recency
                except Exception:
                    pass

            # Processing level score (higher = 0.1 bonus)
            from pygeofetch.models.satellite_data import ProcessingLevel

            high_levels = {
                ProcessingLevel.L2,
                ProcessingLevel.L2A,
                ProcessingLevel.L2SP,
                ProcessingLevel.ANALYSIS_READY,
            }
            if item.processing_level in high_levels:
                score += 0.1

            item.score = min(1.0, score)

        return results

    def to_geojson(self, results: list[SatelliteData]) -> dict[str, Any]:
        """Export results as a STAC-compatible GeoJSON FeatureCollection."""
        return {
            "type": "FeatureCollection",
            "features": [item.to_stac_item() for item in results],
        }

    def save_results(self, results: list[SatelliteData], path: Path) -> None:
        """Save search results to a GeoJSON file.

        Args:
            path: File to write.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        geojson = self.to_geojson(results)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(geojson, f, indent=2, default=str)
        logger.info(f"Saved {len(results)} results to {path}")

    @staticmethod
    def load_results(path: Path) -> list[SatelliteData]:
        """Load search results from a saved GeoJSON file.

        Args:
            path: File written by :meth:`save_results`.
        """
        with open(path, encoding="utf-8") as f:
            geojson = json.load(f)
        results = []
        for feature in geojson.get("features", []):
            provider = (
                (feature.get("properties") or {})
                .get("providers", [{}])[0]
                .get("name", "unknown")
            )
            results.append(SatelliteData.from_stac_item(feature, provider))
        return results
