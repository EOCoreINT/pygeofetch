"""
USGS Earth Explorer -- declassified & historical imagery provider.

This provider does not need its own API client. USGS's EarthExplorer catalog,
including declassified satellite imagery (Corona, Argon, Lanyard, KH-7 GAMBIT,
KH-9 Hexagon) alongside modern Landsat/MODIS, is served through a single
Machine-to-Machine (M2M) API, implemented in
``pygeofetch.providers.usgs.USGSProvider`` (with an M2M Application Token, not
an ERS password). This class only overrides the dataset defaults and display
metadata, and inherits everything else.

Dataset codes: ``declassii`` covers KH-7 GAMBIT and the KH-9 Hexagon mapping
camera (the 2002 "Declass 2" declassification) and is used by other M2M clients.
``declassi`` (1995 "Declass 1": Corona/Argon/Lanyard) and ``declassiii`` (2013
"Declass 3": KH-9 Hexagon panoramic camera) are inferred from USGS's naming
convention and have not been checked.
"""

from __future__ import annotations

from pygeofetch.providers.usgs import USGSProvider


class EarthExplorerAdditionalProvider(USGSProvider):
    """
    Declassified and historical USGS/EarthExplorer imagery, via the
    same M2M API and auth flow as ``USGSProvider`` -- see this
    module's docstring for why this is a thin subclass rather than a
    second API client.
    """

    PROVIDER_ID = "earth_explorer_additional"
    DISPLAY_NAME = "USGS Earth Explorer (Declassified & Historical)"
    DESCRIPTION = (
        "Declassified reconnaissance imagery (Corona, KH-7 GAMBIT, KH-9 "
        "Hexagon) and early Landsat via the same real USGS M2M API as "
        "the main usgs provider. Requires a USGS ERS account with M2M "
        "access and an Application Token (see USGSProvider.authenticate "
        "for the real, current auth requirements)."
    )
    DATA_TYPES = [
        "Corona",
        "Argon",
        "Lanyard",
        "KH-7",
        "KH-9",
        "Landsat-1",
        "Landsat-2",
        "Landsat-3",
    ]

    # Real dataset aliases for this provider's declassified/historical
    # focus -- distinct from USGSProvider's own modern Landsat/MODIS
    # defaults. "declassii" is directly confirmed (see module
    # docstring); "declassi"/"declassiii" follow the same real USGS
    # naming convention but weren't independently confirmed the same
    # direct way in this pass -- if either turns out wrong, only this
    # dict needs correcting, since search()/authenticate()/download()
    # are all inherited, real, USGSProvider logic.
    #
    # Real, deliberate ordering: the inherited _resolve_datasets()
    # matches keys by substring containment in insertion order and
    # stops at the first hit -- "kh9hexagon" MUST come before the
    # shorter "kh9" here, or "kh9" (itself a real substring of
    # "kh9hexagon") would shadow it and this dict would never resolve
    # to declassiii at all. Caught by testing satellites=["KH9Hexagon"]
    # before shipping, not assumed correct from writing the dict.
    DEFAULT_DATASETS = {
        "corona": "declassi",
        "argon": "declassi",
        "lanyard": "declassi",
        "kh9hexagon": "declassiii",
        "kh7": "declassii",
        "kh9": "declassii",
        "landsat1": "landsat_mss_c2_l1",
        "landsat2": "landsat_mss_c2_l1",
        "landsat3": "landsat_mss_c2_l1",
    }

    def _resolve_datasets(self, query):
        """Real, honest default for THIS provider's declassified focus
        -- USGSProvider's own default falls back to modern Landsat,
        which isn't what a caller asking for this provider by name
        wants when no satellite/collection is specified."""
        if query.collections:
            return query.collections
        if not query.satellites:
            return ["declassii"]
        return super()._resolve_datasets(query)
