//! Vector tiles (MVT in a PMTiles archive) straight from pullautin's output.
//!
//! Reads the `.dxf.bin` files of the layers (contours, formlines, cliffs, dot knolls) of every sheet run under one folder, cuts them into
//! Web Mercator tiles of one zoom level, and writes the tiles as a PMTiles archive (and optionally as `z/x/y.pbf` files).

mod components;
pub mod features;
pub mod mvt;
mod pack;
pub mod pmtiles;
pub mod project;
pub mod raster;
pub mod simplify;
mod strip_cache;
pub mod tiler;
pub mod vegetation;

use features::Features;
use log::info;
use rayon::prelude::*;
use std::path::{Path, PathBuf};

pub(super) fn thread_pool(threads: usize) -> anyhow::Result<rayon::ThreadPool> {
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .map_err(|error| anyhow::anyhow!("thread pool: {error}"))
}
use tiler::{LayerCounts, TileBuilder};

pub use pack::pack_vegetation_tiles;

pub struct BuildOptions {
    /// the detail zoom
    pub zoom: u8,
    pub vegetation_only: bool,
    /// a lighter overview zoom below it (`Features::overview`: fewer and simpler features), None = only the detail zoom
    pub overview_zoom: Option<u8>,
    /// also write every tile as `<out>/tiles/<z>/<x>/<y>.pbf`
    pub tile_files: bool,
    /// threads for vegetation polygons and tile encoding, 0 = all cores
    pub threads: usize,
    /// the coordinate system of the pullautin output
    pub crs: project::Crs,
    /// Optional output ownership. Inputs must still cover the surrounding context.
    pub tile_owner: Option<tiler::TileOwner>,
    /// Mosaic edge alignment in source CRS metres, 1 (legacy) or 3 (shared block grid).
    pub grid_alignment: usize,
    /// Number of coarse rows composed per raster strip, None = full mosaic.
    pub raster_strip_rows: Option<usize>,
    /// Optional directory for reusing completed coarse raster strips.
    pub raster_strip_cache: Option<PathBuf>,
}

impl Default for BuildOptions {
    fn default() -> Self {
        Self {
            zoom: 14,
            vegetation_only: false,
            overview_zoom: Some(13),
            tile_files: true,
            threads: 2,
            crs: project::Crs::default(),
            tile_owner: None,
            grid_alignment: 1,
            raster_strip_rows: None,
            raster_strip_cache: None,
        }
    }
}

#[derive(Debug, Default)]
pub struct BuildStats {
    pub sheets: usize,
    /// tiles and bytes of the detail zoom
    pub tiles: usize,
    /// tiles and bytes of the overview zoom (0 without one)
    pub overview_tiles: usize,
    pub overview_bytes: usize,
    pub layer_counts: LayerCounts,
    pub tile_bytes: usize,
}

fn write_tile_file(
    columns: &mut std::collections::HashMap<(u8, u32), PathBuf>,
    out_dir: &Path,
    zoom: u8,
    tx: u32,
    ty: u32,
    bytes: &[u8],
) -> std::io::Result<()> {
    let column = match columns.entry((zoom, tx)) {
        std::collections::hash_map::Entry::Occupied(entry) => entry.into_mut(),
        std::collections::hash_map::Entry::Vacant(entry) => {
            let dir = out_dir
                .join("tiles")
                .join(zoom.to_string())
                .join(tx.to_string());
            std::fs::create_dir_all(&dir)?;
            entry.insert(dir)
        }
    };
    std::fs::write(column.join(format!("{ty}.pbf")), bytes)
}

/// The year of the laser scanning of a sheet: the number in `scan_year.txt` of the sheet's folder (or its `temp` folder), else the two digits
/// after the `y` that starts the sheet's name (Lantmäteriet's `y25g017-...` is 2025), else None
pub fn sheet_scan_year(folder: &Path) -> Option<u16> {
    let valid = |y: u16| (2000..=2063).contains(&y).then_some(y);
    for path in [
        folder.join("scan_year.txt"),
        raster::temp_of(folder).join("scan_year.txt"),
    ] {
        if let Ok(text) = std::fs::read_to_string(path)
            && let Some(year) = text.split_whitespace().next().and_then(|t| t.parse().ok())
        {
            return valid(year);
        }
    }
    let name = folder.file_name()?.to_str()?;
    // a folder saved by the batch mode (`savetempfolders`) is called `temp_<name of the laser file>_dir`
    let name = name
        .strip_prefix("temp_")
        .map_or(name, |n| n.strip_suffix("_dir").unwrap_or(n));
    match name.as_bytes() {
        [b'y', a, b, rest @ ..]
            if a.is_ascii_digit()
                && b.is_ascii_digit()
                && !rest.first().is_some_and(|c| c.is_ascii_digit()) =>
        {
            valid(2000 + ((a - b'0') as u16) * 10 + (b - b'0') as u16)
        }
        _ => None,
    }
}

/// Index the bounds of each dated sheet in the target zoom's tile coordinates.
fn scan_year_ranges(
    sheets: &[PathBuf],
    projection: &project::Projection,
    zoom: u8,
) -> rstar::RTree<tiler::TileRange<u16>> {
    let mut years = Vec::new();
    for sheet in sheets {
        let (Some(year), Ok((x0, y0, x1, y1))) =
            (sheet_scan_year(sheet), raster::sheet_bounds(sheet))
        else {
            continue;
        };
        let corners =
            [(x0, y0), (x0, y1), (x1, y0), (x1, y1)].map(|(x, y)| projection.to_mercator(x, y));
        let bounds = (
            corners.iter().map(|c| c.0).fold(f64::MAX, f64::min),
            corners.iter().map(|c| c.1).fold(f64::MAX, f64::min),
            corners.iter().map(|c| c.0).fold(f64::MIN, f64::max),
            corners.iter().map(|c| c.1).fold(f64::MIN, f64::max),
        );
        let (xs, ys) = tiler::tiles_of_bounds(bounds, zoom);
        years.push(tiler::TileRange::new(xs, ys, year));
    }
    rstar::RTree::bulk_load(years)
}

/// The pullautin runs of `runs`, in name order. A run is a folder with a `temp` folder (one folder per laser file), or a temp folder itself (it has the
/// `vegetation.png` of a `vector_output = 1` run): the `temp_<name>_dir` folders that the batch mode saves with `savetempfolders = 1`, or the `temp`/`temp1`
/// folders of the working directory. When none of the sub-folders is a run but `runs` itself is one (it has a `temp` folder), `runs` is the only run.
fn sheet_folders(runs: &Path) -> std::io::Result<Vec<PathBuf>> {
    let mut sheets: Vec<PathBuf> = std::fs::read_dir(runs)?
        .map(|entry| entry.map(|entry| entry.path()))
        .collect::<Result<_, _>>()?;
    sheets.retain(|path| path.is_dir() && raster::is_run(path));
    sheets.sort();
    // the working directory of a batch run also has the `temp`, `temp1` ... folders of its threads, which hold the same files as the last
    // `temp_<name>_dir` of each thread: where the saved folders exist, only they are used (a file would be in the tiles twice)
    let saved = |p: &PathBuf| {
        p.file_name()
            .and_then(|n| n.to_str())
            .is_some_and(|n| n.starts_with("temp_") && n.ends_with("_dir"))
    };
    if sheets.iter().any(saved) {
        sheets.retain(saved);
    }
    if sheets.is_empty() && raster::is_run(runs) {
        sheets.push(runs.to_path_buf());
    }
    Ok(sheets)
}

/// Sheet layers are independent. Results are concatenated in sheet order so tile bytes do not depend on the thread count.
fn read_sheet_features(
    sheets: &[PathBuf],
    projection: &project::Projection,
    pool: &rayon::ThreadPool,
) -> anyhow::Result<Features> {
    if sheets.len() <= 1 || pool.current_num_threads() == 1 {
        let mut features = Features::default();
        for sheet in sheets {
            features.add_sheet(&raster::temp_of(sheet), projection)?;
        }
        return Ok(features);
    }
    let parts: Vec<Features> = pool.install(|| {
        sheets
            .par_iter()
            .map(|sheet| {
                let mut features = Features::default();
                features.add_sheet(&raster::temp_of(sheet), projection)?;
                Ok(features)
            })
            .collect::<anyhow::Result<_>>()
    })?;
    let mut features = Features::default();
    for part in parts {
        features.append(part);
    }
    Ok(features)
}

fn no_runs_message(runs: &Path) -> String {
    format!(
        "no pullautin runs in {}.\n\
         A run folder is a folder that has one sub-folder per laser file, each with the `temp` folder of a pullauta run made with `vector_output = 1`:\n\
         \x20   runs/sheet1/temp/vegetation.png, runs/sheet2/temp/...   (run `pullauta sheet1.laz` in runs/sheet1, and so on)\n\
         or, from the batch mode (`batch = 1`), the folders `temp_<name>_dir` that `savetempfolders = 1` saves in the working directory:\n\
         \x20   pullauta vectortiles . out   (in the folder that has temp_<name>_dir folders)\n\
         A single run also works: the folder that has the `temp` folder. The batch mode's own `temp1`, `temp2` ... folders hold only the last file of each \
         thread, so use `savetempfolders = 1`. See doc/vectortiles.md.",
        runs.display()
    )
}

fn mercator_to_degrees(x: f64, y: f64) -> (f64, f64) {
    const R: f64 = 6_378_137.0;
    ((x / R).to_degrees(), (y / R).sinh().atan().to_degrees())
}

pub fn build(runs: &Path, out_dir: &Path, options: &BuildOptions) -> anyhow::Result<BuildStats> {
    anyhow::ensure!(
        options.raster_strip_cache.is_none() || options.raster_strip_rows.is_some(),
        "--raster-strip-cache requires --raster-strip-rows"
    );
    anyhow::ensure!(options.zoom <= 31, "detail zoom must be 0..31");
    anyhow::ensure!(
        options.overview_zoom.is_none_or(|z| z <= 31),
        "overview zoom must be 0..31"
    );
    anyhow::ensure!(
        options.grid_alignment == 1 || options.grid_alignment == 3,
        "grid alignment must be 1 or 3 metres"
    );
    if let Some(owner) = options.tile_owner {
        owner.validate_zoom(options.zoom)?;
        if let Some(z) = options.overview_zoom.filter(|&z| z < options.zoom) {
            owner.validate_zoom(z)?;
        }
    }
    let started = std::time::Instant::now();
    let projection = options.crs.projection();
    let sheets = sheet_folders(runs)?;
    anyhow::ensure!(!sheets.is_empty(), "{}", no_runs_message(runs));
    let pool = thread_pool(options.threads)?;

    let mut features = if options.vegetation_only {
        Features::default()
    } else {
        read_sheet_features(&sheets, &projection, &pool)?
    };
    info!(
        "read {} sheets: {} contours, {} formlines, {} cliffs, {} knolls ({:.1?})",
        sheets.len(),
        features.contour.len(),
        features.formline.len(),
        features.cliff.len(),
        features.knoll.len(),
        started.elapsed()
    );

    let params = vegetation::Params::default();
    // Sheet years only need the world files. Resolve them while polygons are built.
    let sheets_ref = &sheets;
    let projection_ref = &projection;
    let (vegetation, overview_years, detail_years) = std::thread::scope(|scope| {
        let overview_years = options
            .overview_zoom
            .filter(|&z| z < options.zoom)
            .map(|zoom| scope.spawn(move || scan_year_ranges(sheets_ref, projection_ref, zoom)));
        let detail_years =
            scope.spawn(move || scan_year_ranges(sheets_ref, projection_ref, options.zoom));
        let vegetation = if let Some(rows) = options.raster_strip_rows {
            info!("vegetation raster: {rows} coarse rows per strip");
            if let Some(directory) = &options.raster_strip_cache {
                let reader = raster::BlockStripReader::new(
                    &sheets,
                    options.grid_alignment,
                    params.block,
                    rows,
                    Some(directory),
                )?;
                vegetation::polygons_from_cached_strips(reader, &params, &projection, &pool)?
            } else {
                vegetation::polygons_from_sheets_on(
                    &sheets,
                    options.grid_alignment,
                    rows,
                    &params,
                    &projection,
                    &pool,
                )?
            }
        } else {
            let mosaic = raster::read_mosaic_aligned(&sheets, options.grid_alignment)?;
            info!(
                "vegetation mosaic: {}x{} pixels",
                mosaic.width, mosaic.height
            );
            vegetation::polygons_on(mosaic, &params, &projection, &pool)?
        };
        Ok::<_, anyhow::Error>((
            vegetation,
            overview_years.map(|job| job.join().expect("scan year range panicked")),
            detail_years.join().expect("scan year range panicked"),
        ))
    })?;
    features.vegetation = vegetation;
    info!(
        "vegetation: {} polygons ({:.1?})",
        features.vegetation.len(),
        started.elapsed()
    );

    std::fs::create_dir_all(out_dir)?;
    let mut writer = pmtiles::PmtilesWriter::create(&out_dir.join("map.pmtiles"))?;
    let mut stats = BuildStats {
        sheets: sheets.len(),
        ..Default::default()
    };
    let (mut min_x, mut min_y, mut max_x, mut max_y) = (u32::MAX, u32::MAX, 0u32, 0u32);

    // The tile ids of a lower zoom are smaller (PMTiles orders the tiles by id), so the overview goes first.
    let overview = options
        .overview_zoom
        .filter(|&z| z < options.zoom)
        .map(|z| (z, features.overview_on(&pool)));
    if let Some((z, lighter)) = &overview {
        let years = overview_years
            .as_ref()
            .expect("overview scan years were resolved with the overview zoom");
        let builder = TileBuilder {
            features: lighter,
            zoom: *z,
        };
        let counts = write_encoded_tiles(
            &mut writer,
            out_dir,
            options,
            &builder,
            years,
            &pool,
            |tile| {
                stats.overview_tiles += 1;
                stats.overview_bytes += tile.raw_len;
            },
        )?;
        info!(
            "overview z{z}: {} tiles, {:.2} MB raw, layer features {:?} ({:.1?})",
            stats.overview_tiles,
            stats.overview_bytes as f64 / 1e6,
            counts.0,
            started.elapsed()
        );
    }

    let min_zoom = overview
        .as_ref()
        .filter(|_| stats.overview_tiles > 0)
        .map(|(z, _)| *z)
        .unwrap_or(options.zoom);
    drop(overview);
    let years = &detail_years;
    let builder = TileBuilder {
        features: &features,
        zoom: options.zoom,
    };
    let counts = write_encoded_tiles(
        &mut writer,
        out_dir,
        options,
        &builder,
        years,
        &pool,
        |tile| {
            stats.tiles += 1;
            stats.tile_bytes += tile.raw_len;
            (min_x, min_y, max_x, max_y) = (
                min_x.min(tile.x),
                min_y.min(tile.y),
                max_x.max(tile.x),
                max_y.max(tile.y),
            );
        },
    )?;
    stats.layer_counts = counts;
    anyhow::ensure!(stats.tiles > 0, "no tiles: the sheets hold no features");

    finish_archive(
        writer,
        out_dir,
        min_zoom,
        options.zoom,
        (min_x, min_y, max_x, max_y),
        options.vegetation_only,
    )?;
    info!(
        "{} tiles, {:.2} MB raw, layer features {:?} ({:.1?})",
        stats.tiles,
        stats.tile_bytes as f64 / 1e6,
        stats.layer_counts.0,
        started.elapsed()
    );
    Ok(stats)
}

fn write_encoded_tiles(
    writer: &mut pmtiles::PmtilesWriter,
    out_dir: &Path,
    options: &BuildOptions,
    builder: &TileBuilder,
    years: &rstar::RTree<tiler::TileRange<u16>>,
    pool: &rayon::ThreadPool,
    mut accept: impl FnMut(&tiler::CompressedTile),
) -> anyhow::Result<tiler::LayerCounts> {
    let mut columns = std::collections::HashMap::new();
    tiler::consume_encoded_tiles(
        builder,
        builder.zoom,
        options.tile_owner,
        pool,
        years,
        options.tile_files,
        |tile| {
            writer.write_compressed_tile(tile.id, &tile.gzip)?;
            if let Some(raw) = &tile.raw {
                write_tile_file(&mut columns, out_dir, builder.zoom, tile.x, tile.y, raw)?;
            }
            accept(&tile);
            Ok(())
        },
    )
}

fn finish_archive(
    writer: pmtiles::PmtilesWriter,
    out_dir: &Path,
    min_zoom: u8,
    zoom: u8,
    (min_x, min_y, max_x, max_y): (u32, u32, u32, u32),
    vegetation_only: bool,
) -> anyhow::Result<()> {
    let size = tiler::tile_size(zoom);
    let corner = |tx: u32, ty: u32| {
        mercator_to_degrees(
            -project::MERCATOR_ORIGIN + tx as f64 * size,
            project::MERCATOR_ORIGIN - ty as f64 * size,
        )
    };
    let (min_lon, max_lat) = corner(min_x, min_y);
    let (max_lon, min_lat) = corner(max_x + 1, max_y + 1);
    let header = pmtiles::Header {
        min_zoom,
        max_zoom: zoom,
        min_lon,
        min_lat,
        max_lon,
        max_lat,
        center_zoom: zoom,
        center_lon: (min_lon + max_lon) / 2.0,
        center_lat: (min_lat + max_lat) / 2.0,
    };
    let metadata = format!(
        concat!(
            "{{\"name\":\"pullautin vector tiles\",\"format\":\"pbf\",\"minzoom\":{minz},\"maxzoom\":{z},\"type\":\"overlay\",",
            "\"vector_layers\":[",
            "{other_layers}",
            "{{\"id\":\"vegetation\",\"fields\":{{\"kind\":\"String\",\"level\":\"Number\"}}}}",
            "],\"bounds\":[{min_lon},{min_lat},{max_lon},{max_lat}]}}"
        ),
        other_layers = if vegetation_only {
            ""
        } else {
            r#"{"id":"contour","fields":{"kind":"String","ele":"Number"}},{"id":"formline","fields":{}},{"id":"cliff","fields":{"kind":"String","size":"Number"}},{"id":"knoll","fields":{"kind":"String"}},"#
        },
        z = zoom,
        minz = min_zoom,
        min_lon = min_lon,
        min_lat = min_lat,
        max_lon = max_lon,
        max_lat = max_lat,
    );
    let metadata_path = out_dir.join("metadata.json");
    let (mut metadata_file, pending_metadata) =
        pmtiles::PendingFile::create(&metadata_path, "metadata")?;
    let metadata_result = {
        use std::io::Write;
        metadata_file
            .write_all(metadata.as_bytes())
            .and_then(|()| metadata_file.sync_all())
    };
    drop(metadata_file);
    metadata_result?;
    writer.finish(&header, &metadata)?;
    pending_metadata.publish(&metadata_path)?;
    Ok(())
}

#[cfg(test)]
mod scan_year_tests {
    use super::*;

    fn folder(name: &str) -> PathBuf {
        let p = std::env::temp_dir().join(format!("vt_scan_year_{}_{name}", std::process::id()));
        std::fs::create_dir_all(p.join("temp")).unwrap();
        p
    }

    #[test]
    fn the_scan_year_is_in_scan_year_txt_or_in_the_name_of_a_lantmateriet_sheet() {
        let named = std::env::temp_dir().join("y25g017-71750_7825_25");
        assert_eq!(sheet_scan_year(&named), Some(2025));
        assert_eq!(
            sheet_scan_year(&std::env::temp_dir().join("y20f036-70850_7550_25")),
            Some(2020)
        );
        // an MML sheet name has no year
        assert_eq!(sheet_scan_year(&std::env::temp_dir().join("M4211E1")), None);
        // the file wins over the name, in the folder or in temp
        let f = folder("file");
        std::fs::write(f.join("scan_year.txt"), "2008\n").unwrap();
        assert_eq!(sheet_scan_year(&f), Some(2008));
        let g = folder("temp");
        std::fs::write(g.join("temp").join("scan_year.txt"), "2019 laser").unwrap();
        assert_eq!(sheet_scan_year(&g), Some(2019));
        // a year the encoding cannot hold is no year
        let h = folder("bad");
        std::fs::write(h.join("scan_year.txt"), "1985").unwrap();
        assert_eq!(sheet_scan_year(&h), None);
        for p in [f, g, h] {
            let _ = std::fs::remove_dir_all(p);
        }
    }
}

#[cfg(test)]
mod run_folder_tests {
    use super::*;

    fn tree(name: &str, files: &[&str]) -> PathBuf {
        let root = std::env::temp_dir().join(format!("vt_runs_{}_{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        for f in files {
            let path = root.join(f);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(path, b"").unwrap();
        }
        root
    }

    fn names(runs: &Path) -> Vec<String> {
        sheet_folders(runs)
            .unwrap()
            .iter()
            .map(|p| p.file_name().unwrap().to_string_lossy().into_owned())
            .collect()
    }

    #[test]
    fn a_folder_of_run_folders_each_with_a_temp_folder() {
        let r = tree(
            "folders",
            &[
                "a/temp/vegetation.png",
                "b/temp/vegetation.png",
                "out/notes.txt",
            ],
        );
        assert_eq!(names(&r), ["a", "b"]);
        let _ = std::fs::remove_dir_all(r);
    }

    #[test]
    fn a_single_run_folder_is_its_own_run() {
        // the run folder itself is given: it has the temp folder (here without a vegetation.png, so that the temp folder is not taken for a run)
        let r = tree("single", &["temp/out2.dxf.bin"]);
        let sheets = sheet_folders(&r).unwrap();
        assert_eq!(sheets, std::slice::from_ref(&r));
        assert_eq!(raster::temp_of(&sheets[0]), r.join("temp"));
        let _ = std::fs::remove_dir_all(r);
    }

    #[test]
    fn a_working_directory_with_a_temp_folder_that_was_renamed_from_temp1() {
        // the batch run's temp1 renamed to temp, run as `pullauta vectortiles . out`
        let r = tree("renamed", &["temp/vegetation.png", "pullautus1.png"]);
        let sheets = sheet_folders(&r).unwrap();
        assert_eq!(sheets.len(), 1);
        assert_eq!(raster::temp_of(&sheets[0]), sheets[0]);
        let _ = std::fs::remove_dir_all(r);
    }

    #[test]
    fn the_folders_saved_by_the_batch_mode_win_over_the_thread_folders() {
        let r = tree(
            "batch",
            &[
                "temp_y25g017-71750_7825_25_dir/vegetation.png",
                "temp_y25g017-71775_7825_25_dir/vegetation.png",
                "temp1/vegetation.png",
                "temp2/vegetation.png",
                "temp/vegetation.png",
            ],
        );
        assert_eq!(
            names(&r),
            [
                "temp_y25g017-71750_7825_25_dir",
                "temp_y25g017-71775_7825_25_dir"
            ]
        );
        // the folder is the temp folder itself, and its year is in the name of the laser file
        let first = &sheet_folders(&r).unwrap()[0];
        assert_eq!(raster::temp_of(first), *first);
        assert_eq!(sheet_scan_year(first), Some(2025));
        let _ = std::fs::remove_dir_all(r);
    }

    #[test]
    fn nothing_found_says_what_a_run_folder_is() {
        let r = tree("none", &["x/readme.txt"]);
        assert!(sheet_folders(&r).unwrap().is_empty());
        let message = no_runs_message(&r);
        assert!(message.contains("temp_<name>_dir") && message.contains("savetempfolders"));
        let _ = std::fs::remove_dir_all(r);
    }
}
