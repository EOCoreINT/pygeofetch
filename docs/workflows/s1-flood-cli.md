# Sentinel-1 flood mapping from the command line

This page takes a flood event from search to exposure statistics using only `pygeofetch`
commands. No SNAP, ISCE or Google Earth Engine is needed. Each step writes a file the next step
reads, so you can inspect it before going on. The Python calls behind each command are described
in [SAR processing](../processing/sar-insar/sar.md) and
[Post-processing](../processing/optical/postprocessing.md).

Replace the bounding box, dates and file names with your own. The pre-event and post-event images
must come from the **same track** (relative orbit and direction), so their geometry matches.

## 1. Find and download the images

```bash
pygeofetch search run --bbox 35.0,-16.5,35.6,-15.9 --start-date 2026-01-01 --end-date 2026-03-01 --providers copernicus --product-type GRD --mode IW --pass-direction ascending --relative-orbit 6 --output scenes.json
```

```bash
pygeofetch download run --from-search scenes.json --output data/
```

Downloading needs an account with the provider (`pygeofetch auth add copernicus`).

## 2. Orbits and DEM

```bash
pygeofetch sar orbit data/S1A_IW_GRDH_post.zip
```

```bash
pygeofetch dem get --bbox 35.0,-16.5,35.6,-15.9 --output dem.tif
```

Both are also fetched automatically by `terrain-correct` when not given.

## 3. Calibrate, flatten and geocode both dates

```bash
pygeofetch sar terrain-correct data/S1A_IW_GRDH_post.zip --output post.tif --output-type gamma0_T --dem dem.tif --resolution 20 --crs EPSG:32736 --mask
```

```bash
pygeofetch sar terrain-correct data/S1A_IW_GRDH_pre.zip --output pre.tif --output-type gamma0_T --dem dem.tif --resolution 20 --crs EPSG:32736
```

- **Terrain flattening.** `gamma0_T` removes the brightness that slopes add.
- **The mask.** `--mask` also writes `post_mask.tif`, the layover/shadow mask.
- **The same grid.** Give both dates the same `--crs` and `--resolution`.

## 4. Reduce speckle

```bash
pygeofetch sar quegan-yu pre.tif post.tif --output-dir filtered/
```

The Quegan–Yu filter uses both dates and keeps each date's own level. With a single date, use
`pygeofetch sar despeckle post.tif --filter lee --window 5` instead. Change detection on raw
4-look data loses about a tenth of the flood.

## 5. Classify the flood

```bash
pygeofetch dem ancillary hand filtered/post_qy.tif --output hand.tif
```

```bash
pygeofetch sar flood-classify filtered/post_qy.tif --output classes.tif --pre filtered/pre_qy.tif --layover-shadow-mask post_mask.tif --hand hand.tif --min-area 2000 --ratio-output ratio.tif
```

The output classes are 0 not flooded, 1 open flood water, 2 permanent water, 3 backscatter
increase (only with `--increase`), and 255 no data. The thresholds are found from the images and
written to the output's tags and provenance sidecar.

## 6. Clean up and vectorise

```bash
pygeofetch post clean-mask classes.tif --output classes_clean.tif --morphology open --radius 1
```

```bash
pygeofetch post vectorize classes.tif --values 1 --output flood.geojson
```

## 7. Validate

Against a reference outline (for example a Copernicus EMS delineation) or a Sentinel-2 water mask:

```bash
pygeofetch post rasterize reference.gpkg classes.tif --output reference.tif --extent reference_aoi.gpkg
```

```bash
pygeofetch post water-reference B03.tif B11.tif --output s2_water.tif --scl SCL.tif --offset -1000
```

```bash
pygeofetch post accuracy classes.tif reference.tif --prediction-classes "dry=0,3;water=1,2" --reference-classes "dry=0;water=1" --output accuracy.json
```

## 8. Exposure

```bash
pygeofetch dem ancillary worldcover classes.tif --output worldcover.tif
```

```bash
pygeofetch post exposure classes.tif --output exposure.csv --classes 1 --zones districts.gpkg --zone-field name --population population.tif --landcover worldcover.tif
```

Areas are true ground areas. People in no-data areas are counted as unmapped, not as safe.

## As one pipeline

`pygeofetch proc-pipeline template flood_map` writes the same chain as a YAML pipeline:
terrain correction with the mask, despeckling, flood classes with automatic thresholds, and flood
polygons. `proc-pipeline validate` checks it, including the order of the SAR steps.
