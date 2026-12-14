# Vector tiles from karttapullautin: `pullauta vectortiles`

Karttapullautin can turn its output straight into **vector tiles** (MVT in a PMTiles archive) for web maps, with no intermediate
GeoJSON step. Contours, form lines, cliffs, knolls and the vegetation (as polygons) of many sheets become one `map.pmtiles`.
Measured on an 8-core workstation: nine 3 x 3 km sheets (81 km2) take **5 s and 313 MB** to tile, after the sheets themselves
(about 7 s and 300 MB each, 8 M points). Details and measurements of every optimisation: [optimizations.md](optimizations.md).

## Quick start

```bash
cargo build --release
examples/laz-to-pmtiles.sh my-laz-sheets/ out/ --crs tm35fin --scan-year 2020     # sheets -> out/out/map.pmtiles
```

[examples/laz-to-pmtiles.sh](../examples/laz-to-pmtiles.sh) runs the whole chain below: `pullauta` on every sheet in parallel (with `vector_output = 1`),
then `pullauta vectortiles`.

## Pipeline

```text
LAZ/LAS sheets --pullauta (vector_output=1)--> temp/*.dxf.bin, vegetation.png, water.txt   (the temp folder of each run)
run folders    --pullauta vectortiles-------> map.pmtiles (+ metadata.json, tiles/z/x/y.pbf)
```

1. In `pullauta.ini` set `vector_output = 1` (and `output_dxf = 0`; both are described in the file). The run then skips the PNG maps and writes, in `temp/`, the layers as
   `out2.dxf.bin` (contours), `formlines.dxf.bin`, `c2g.dxf.bin` and `c3g.dxf.bin` (cliffs), `dotknolls.dxf.bin`, the vegetation raster
   `vegetation.png` + `vegetation.pgw` (1 m pixels, indexed PNG) and `water.txt` (the 3 m cells that contain water-class points).
2. `pullauta vectortiles <run folder> <output folder> [options]`. The **run folder** is where the `temp` folders of the runs are. Any of these layouts works:

   | Layout | How it is made | Command |
   |---|---|---|
   | one folder per laser file, each with its `temp` folder | run `pullauta sheet1.laz` in `runs/sheet1/`, `pullauta sheet2.laz` in `runs/sheet2/` (`examples/laz-to-pmtiles.sh` does this) | `pullauta vectortiles runs out` |
   | **the batch mode's saved temp folders** `temp_<name of the laser file>_dir` | `batch = 1` with `vector_output = 1` and **`savetempfolders = 1`**: after each file the whole temp folder is copied to `temp_<name>_dir` in the working directory | `pullauta vectortiles . out` in that directory |
   | a single run | the folder that has the `temp` folder (also a `temp` folder renamed from `temp1`) | `pullauta vectortiles . out` |

   In batch mode the threads' own `temp1`, `temp2` ... folders are overwritten by every file and hold only the last one of the thread, so give `savetempfolders = 1`.
   Where `temp_<name>_dir` folders exist, they are used and the `temp*` folders of the threads are left out (the same files would be in the tiles twice).
   A laser file's year (shown in the attribution of a web map) is read from a `scan_year.txt` in the folder, or from the file name when it starts with `yYY` (`y25g017-...` = 2025).

For a split classification batch, use `batch-targets <filename-list>` with `batch=1`. List exact target filenames, including the `.las` or `.laz` extension, one per line in UTF-8. Neighbour sheets can supply points near each target boundary; only listed target sheets are generated. This command-line feature does not prescribe how a larger job is planned or orchestrated.

| Option | Meaning |
|---|---|
| `--no-tile-files` | write only `map.pmtiles` and `metadata.json`, not `tiles/z/x/y.pbf` |
| `--threads N` | threads for vegetation polygons and MVT encoding (default 2, 0 = all cores, 1 = one); tiles are written in visit order, so the output is byte-identical for every N |
| `--crs <name>` | the coordinate system of the runs, **any projected CRS in metres** (default `tm35fin`): an EPSG code (`3067`, `EPSG:25832`), a UTM zone (`utm33n`, `utm35s`, `etrs89utm32`), `tm35fin`, `sweref99tm` or a PROJ string (`"+proj=utm +zone=33 +ellps=GRS80 +units=m"`); see below |
| `--overview-zoom N\|none` | a lighter, simplified zoom N below z14 (default 13); `none` = only z14 |
| `--grid-alignment 1\|3` | align mosaic edges to source CRS multiples of this many metres (default 1). Use 3 for a shared 3 m block grid across builds |
| `--tile-owner z/x/y` | write this parent tile and its descendants only. Its zoom must be at or below every output zoom. Inputs must include the surrounding context |
| `--raster-strip-rows N` | compose and reduce N coarse rows at a time. With the default 3 m cells, 256 means a 768 m high raster strip. The default uses the full mosaic |
| `--raster-strip-cache DIR` | save completed strips and reuse them on retry. Requires `--raster-strip-rows` |

Overlapping vegetation pixels are composed with the highest class value before the 3 m block vote. Background (0) cannot erase open land (1) or green (2+); among green classes, the higher value is the denser, darker class. Water cells from all sheets are still combined and removed from vegetation after the class mosaic is built.
Water removal and open-land closing process strips with neighboring rows. With the default filters, each strip reads up to 12 coarse rows (36 m) on either side.
Use `--raster-strip-rows 256` to reduce full-resolution raster memory. Smaller values reduce the strip buffer and may decode each source PNG more times.
Keep the classification inputs fixed during a run. On retry, use the same strip settings and cache directory. Keep the cache directory between invocations to reuse completed strips.
The cache uses the ordered PNG and world-file contents, alignment, block size and strip height as its key. It verifies each strip and rebuilds missing or damaged strips.
It stores both the reduced raster and the strips prepared by water removal and open-land closing. Water cells and filter settings select the prepared cache. A water change can reuse the reduced raster and recompute the prepared strips.
With the cache enabled, connected component indexing reads the prepared class grid in row order. Nested vegetation reads class values from the corresponding strips. Polygonisation and tile generation run on every invocation.
The component index, masks of individual connected areas, and generated vector features use RAM. The two cache stages together store about two bytes per coarse cell, plus one checksum per strip in each stage, for a single set of inputs and settings.

For example, `--tile-owner 13/7274/3225 --grid-alignment 3` writes that z13 tile and its z14 children. Ownership restricts the output after polygon generation; each invocation still reads and polygonises all supplied sheets. Callers that split work are responsible for choosing surrounding context and validating seams.

The tile writer walks the selected tiles in Hilbert order. It encodes and gzips each batch on the thread pool, writes that batch, and encodes the next batch while the write is in progress. Tile bytes do not depend on the thread count. References for tiles not yet written stay allocated until their batch is encoded.

`map.pmtiles` is written to a temporary file in the output directory. The writer flushes and syncs the file before replacing the destination. Tile data is also spooled to a temporary file, so allow disk space for the spool, the archive being written, and any previous archive.
`metadata.json` is published separately after the archive. Optional `tiles/z/x/y.pbf` files are written during processing. Use a fresh output directory per build when publishing these files as a set.
An interrupted process can leave files ending in `.partial`. A later run creates its own temporary files.
Class levels depend on the lightest cell of a whole connected green area. Independently polygonising spatial subsets can therefore change the levels even with aligned grids and neighboring input sheets.
Project-specific wide-area plans and pilot records are maintained with the consumer pipeline.

The default path joins the input images into a mosaic at one byte per square metre. The strip and cache options above reduce raster allocations. The component index, connected areas, and vector geometries still affect the maximum practical input size. Choose processing extents using measured resource use and check boundaries when adjacent areas are polygonised independently.

`pullauta pack-vegetation-tiles <output-directory> <tile-roots-list>` accepts a
UTF-8 list with one raw vegetation `z/x/y.pbf` root per line, and supports
zooms 13–14. It rejects duplicate tile IDs and writes the tiles in Hilbert
order. Use roots generated by the vegetation-only pipeline.

## Tiles

Web Mercator, **z14** with all the detail and **z13**, a lighter overview (main contours, large cliffs, bigger and simpler vegetation polygons, no form
lines or knolls). An application overzooms z14.

| Layer | Geometry | Properties |
|---|---|---|
| `contour` | line | `kind`: `normal`, `index`, `intermed`, `depression`, `depression_intermed`, `small_depression`, `slope`; `ele` |
| `formline` | line | - |
| `cliff` | line | `kind`: `cliff2`, `cliff3`, `cliff4`; `size`: 1 a single piece, 2 a cluster of 2-5 pieces, 3 a larger cluster (a higher cliff) |
| `knoll` | point | `kind`: `dotknoll`, `uglydotknoll`, `udepression`, `uglyudepression` |
| `vegetation` | polygon | `kind`: `open` or `green`; `level` 1-7 for green (density), 0 for open |

- **Vegetation** is vectorised from `vegetation.png`: 3 m grid, water removed (water-class points, closed over gaps), open land closed over gaps up to 15 m,
  nested greens (a darker level is drawn only where it is at least two levels denser than the colour already drawn, and always inside the lighter one),
  polygons and holes under 36 m2 dropped, smoothed (sigma 6 m) and simplified (2 m). White (ordinary forest) is not drawn.
- **Cliffs** come from Karttapullautin as short pieces. Pieces of the same kind with vertices within 3 m of each other form a cluster, and a cluster becomes
  **one short, nearly straight line** along its principal axis (bins of 6 m, simplified by 1.5 m, cut at 40 m), with the `size` class above for the renderer
  to draw it thicker. (Joining the pieces into chains, as an earlier version did, made back-and-forth zigzags.)
- **Laser scanning years.** Every tile carries the first and last scanning year of the sheets it covers as **one empty layer of 8 bytes**: the layer's *name*
  is two characters, `'0' + (first - 2000)` and `'0' + (last - first)` (years 2000-2063), plus the version field. No real layer has a two-character
  name, MVT readers that list the layers they want never read it, and a tile server that merges two archives' tiles keeps both layers, so a reader takes the
  union. The year of a sheet is the number in `scan_year.txt` in the sheet's folder, or the two digits after the `y` that starts the name of a
  Lantmäteriet sheet (`y25g017-...` = 2025). An application can show "Laser scanning 2022-2026" from it.

## PMTiles

PMTiles v3 written directly (Hilbert tile ids, root and leaf directories, gzip); the tile data streams to a temporary file, so memory does not grow with the
number of tiles. An area built in blocks (see above) can be served by a tile server that serves every `*.pmtiles` of a directory and merges the tiles that two archives share.
Tested with the Python `pmtiles` reader, such a tile server, and OpenLayers' MVT format.

## Coordinate systems

The coordinates of the pullauta output are in the CRS of the laser data (they come out of the LAZ file as they are), and `vectortiles` projects them to Web Mercator
with [proj4rs](https://github.com/3liz/proj4rs), a pure Rust port of PROJ.4 (no C library). `--crs` takes an EPSG code with or without the `EPSG:` prefix (the
definitions of the `crs-definitions` database, about 6 000 codes), a UTM zone name (`utm33n`, `utm33s`, `wgs84utm33n` for WGS 84; `etrs89utm32` for ETRS89, zones 28-38),
the short names `tm35fin` (EPSG:3067, Finland, the default) and `sweref99tm` (EPSG:3006, Sweden), or any PROJ string that starts with `+`. A geographic CRS
(longitude/latitude, e.g. `4326`) is refused: the output of pullauta, its tolerances and the pixel size of the vegetation are in metres.

A datum shift uses the 3 or 7 parameters of the definition, not grid files (NTv2 and the like): for ETRS89, SWEREF 99 and WGS 84 based systems the result matches PROJ
to a millimetre; national grids on an older datum (British National Grid, Dutch RD, Swiss LV03) are within a metre or two, which is far below one pixel of a z14 tile (9 m).
For a CRS with a datum that needs a grid, give a PROJ string with the best `+towgs84` you have, or transform the laser data first.

## Sweden

`--crs sweref99tm` reads Lantmäteriet's open laser data (Laserdata Skog, COPC-LAZ, 2.5 km sheets) as it is. Measured: 467 sheets processed with 4 parallel
`pullauta` runs in 2462 s (5.3 s per sheet, 0.85 s per km2), the tiles of 40 blocks (528 sheets) in 186 s.

## Tests

`cargo test --release`: the projection against pyproj (1 mm), the MVT and PMTiles encoders (round trips, large archives), vegetation rules, cliff
clusters, scan years, the run folder layouts. The measurements of the whole pipeline are in [optimizations.md](optimizations.md).
