# Vegetation implementation notes

This fork extends Karttapullautin with vegetation vector tile output. This document is the developer entry point for the implementation and its command-line interface.

## Code map

- `src/vegetation.rs`, `src/process.rs`, `src/config.rs`, `pullauta.default.ini` — vegetation classification and vegetation-only processing options.
- `src/vectortiles/` — raster composition, connected-component indexing, polygonisation, tile writing, PMTiles encoding, and tile packaging.
- `examples/laz-to-pmtiles.sh` — generic example that classifies a folder of LAZ files and creates vector tiles.
- `doc/vectortiles.md` — supported command-line interface, tile schema, and coordinate systems.
- `doc/optimizations.md` — implementation-level performance notes and measurements.

## Design facts useful when changing the implementation

1. Green levels depend on the minimum class of an entire connected green component. Independently polygonising spatial subsets can change levels and geometry.
2. `--tile-owner` limits which output tiles are written. It does not limit which supplied sheets are polygonised.
3. Point-cloud neighbour coverage and raster morphology padding are separate concerns. The default strip morphology reads up to 12 coarse rows (36 m) on either side.
4. `--raster-strip-cache` reuses raster preparation. Component indexes, masks, vector features, and tile generation are still rebuilt for each invocation.
