# Fire products and event-based downloads

Covers `viirs_active_fires`, `firms_nrt` and `modis_fire_locations`, and the `--locations` event mode of `modis_majortom.eo_data.pipeline_data`.

## Event-based download (e.g. wildfire activations) from a locations file

```bash
python -m modis_majortom.eo_data.pipeline_data \
  --product viirs_active_fires \
  --locations locations.json \
  --event_buffer_deg 1.0 \
  --majortom_grid \
  -d
```

`locations.json` is a list of `{"name", "centroid": "POINT (lon lat)", "activationTime", "lastUpdate"}`.
Each event becomes one bbox (centroid ± `--event_buffer_deg`) downloaded from its activation date to its last update
(`--event_days_before N` adds a pre-event baseline); the tiling and land filter are skipped. VIIRS fire swaths are written
as daily max composites (MOD14A1 convention) on the MODIS sinusoidal pixel grid at 375 m:
`patches/fire_mask/<date>/<grid_id>` (uint8 VNP14IMG classes, 0 = not observed, 7–9 = fire) and
`patches/frp/<date>/<grid_id>` (float32 MW, NaN = not observed). Each swath needs its VNP03IMG geolocation granule
(~185 MB), downloaded to a temp dir and deleted after reading. `VNP14IMG_NRT` only covers the last ~week, so archive
events need `VNP14IMG`.

`--product firms_nrt` with the same arguments rasterises the *operational* NRT detections onto the same 375 m grid,
one time step per overpass (`patches/frp/<YYYY-MM-DDTHHMM>/<grid_id>`, `patches/confidence/...` with 1/2/3 =
low/nominal/high). Points don't record where the satellite looked, so 0 means "no detection" (cloud and unobserved
included) and only patches with at least one detection are written. Raw points are kept as CSV under
`data/modis/VIIRS_NRT_FIRMS_nrt/<bbox>/points/`. Needs `MAP_KEY` (FIRMS API) and, for ≤ 2021, GEE credentials
(`GEE_PROJECT`, plus a service-account key at `GEE_SERVICE_ACCOUNT_KEY`, default `gee-key.json`). 2022–2024-01 has no
archived NRT source.

`--product modis_fire_locations` does the same for MCD14ML, the MODIS Collection 6.1 monthly fire-location archive
(FIRMS `MODIS_SP`, 2000-11 onward, needs `MAP_KEY`), on the MODIS 1 km sinusoidal grid. Patches are 104 px (≈ 96 km,
about the `viirs_active_fires` footprint) on the same MajorTOM cells. `confidence` keeps MCD14ML's 0–100 % with
255 = no detection; optional variables are `brightness`, `bright_t31` and `type` (0 vegetation fire, 1 volcano,
2 static land source, 3 offshore). Output: `data/modis/MCD14ML_dataset.zarr`.
