use anyhow::Context;
use image::{GrayImage, RgbImage, RgbaImage};
use itertools::izip;
use las::{PointDataBuilder, Reader};
use log::debug;
use log::info;
use rand::prelude::*;
use rayon::prelude::*;
use rustc_hash::FxHashMap as HashMap;
use std::collections::hash_map::Entry;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::thread;
use std::time::Duration;

use web_time::Instant;

use crate::blocks;
use crate::cliffs;
use crate::config::Config;
use crate::constants::{
    CROP_CANVAS_MARGIN_PX, GRID_PIXEL_SIZE_M, LAZ_BUFFER_MEMORY_BYTES, PX_PER_M,
    TILE_EXTRACTION_PADDING_M,
};
use crate::contours;
use crate::crop;
use crate::io::fs::FileSystem;
use crate::io::xyz::XyzInternalWriter;
use crate::io::xyz::XyzRecord;
use crate::knolls;
use crate::merge;
use crate::palette::{BLACK_LUMA, TRANSPARENT_BLACK_RGBA, TRANSPARENT_WHITE_RGBA, WHITE_RGB};
use crate::plan::InputFileIndex;
use crate::plan::Operation;
use crate::plan::Plan;
use crate::plan::Rect;
use crate::render;
use crate::util::Consumer;
use crate::util::Timing;
use crate::util::read_lines_no_alloc;
use crate::vegetation;

// compute the number of elements we can buffer for 50MB of memory usage during LAZ -> XyzRecord conversion
const LAZ_BUFFER_SIZE: usize =
    LAZ_BUFFER_MEMORY_BYTES / (size_of::<las::Point>() + size_of::<XyzRecord>());

#[derive(Clone)]
pub struct PreparedTile {
    tile: InputFileIndex,
    bounds: Option<contours::PointBounds>,
}

impl From<InputFileIndex> for PreparedTile {
    fn from(tile: InputFileIndex) -> Self {
        Self { tile, bounds: None }
    }
}

/// Optional tile-run inputs when the point cloud is already staged or scanned.
#[derive(Default)]
struct ProcessTileExtras {
    prepared_in_place: bool,
    bounds: Option<contours::PointBounds>,
}

fn fan_out_unthinned(
    points: &[XyzRecord],
    destinations: &[(InputFileIndex, crate::plan::Rect, bool)],
    routed: &mut [Vec<XyzRecord>],
    bounds: &mut [contours::PointBounds],
) {
    for point in points {
        for ((_, rect, to_self), bucket, bound) in
            izip!(destinations.iter(), routed.iter_mut(), bounds.iter_mut())
        {
            if *to_self || rect.contains(point.x, point.y) {
                bound.add(point.x, point.y, point.z);
                bucket.push(*point);
            }
        }
    }
}

// returned when zip (shapefile) inputs are given to a build without the `shapefile` feature
const SHAPEFILE_FEATURE_DISABLED: &str =
    "Zip files were given, but pullauta was built without the `shapefile` feature";

/// Launches threads and coordinates the logic for processing multiple files in parallell.
/// When it returns, all files have been processed and output files have been generated according to
/// the Config.
pub fn launch_threads<F: FileSystem + Send + Sync + Clone + 'static>(
    fs: F,
    config: Arc<Config>,
    zip_files: &[String],
) -> anyhow::Result<()> {
    launch_threads_for_targets(fs, config, zip_files, None)
}

pub fn launch_threads_for_targets<F: FileSystem + Send + Sync + Clone + 'static>(
    fs: F,
    config: Arc<Config>,
    zip_files: &[String],
    targets: Option<&[&str]>,
) -> anyhow::Result<()> {
    // first unzip all zip files (if any) to a temporary folder, so that the threads can access the
    // shapefiles without having to worry about unzipping them in parallel
    let shapefiletmpdir = PathBuf::from("temp_shapefiles");
    fs.create_dir_all(&shapefiletmpdir)
        .context("Could not create temporary folder for shapefiles")?;
    if !zip_files.is_empty() {
        if !cfg!(feature = "shapefile") {
            anyhow::bail!(SHAPEFILE_FEATURE_DISABLED);
        }
        #[cfg(feature = "shapefile")]
        crate::shapefile::unzip_shapefiles(&fs, zip_files)
            .map_err(|error| anyhow::anyhow!(error.to_string()))?;
    }

    // TODO: this is hard-coded but should maybe be configurable?
    let padding = TILE_EXTRACTION_PADDING_M;

    // folder where we store temporary extracted files to process later
    let staging_folder = Path::new("temp_staging");
    fs.create_dir_all(staging_folder)
        .context("Could not create staging folder")?;

    let timing = Timing::start_now("create_plan");
    let mut plan = crate::plan::Plan::new_from_input_files(
        fs.clone(),
        &config.lazfolder,
        &config.batchoutfolder,
        staging_folder,
        padding,
    )
    .context("creating plan")?;
    if let Some(targets) = targets {
        plan.retain_targets(targets)?;
    }
    drop(timing);

    if plan.files_to_process().is_empty() {
        info!("No files to process, exiting");
        return Ok(());
    }

    let plan = Arc::new(plan);

    // make sure the output directory exists
    fs.create_dir_all(&config.batchoutfolder)
        .context("Could not create output folder")?;

    // we only need to launch maximum as many threads as there are files to process
    let num_threads = config.processes.min(plan.files_to_process().len() as u64) as usize;

    // Create a queue where we send the files that are ready to process to the worker threads.
    // Bound it based on the number of threads so that we cannot have too many files converted
    // waiting for processing at a time.
    // TODO: make it configurable?
    let (tx, rx) = crate::util::make_bounded_queue::<PreparedTile>((num_threads / 2).max(1));

    // do the processing
    let mut handles: Vec<thread::JoinHandle<anyhow::Result<()>>> = Vec::with_capacity(num_threads);
    for i in 0..num_threads {
        let config = config.clone();
        let fs = fs.clone();
        let rx = rx.clone();
        let has_zip = !zip_files.is_empty();
        let arc_plan = plan.clone();

        let handle = thread::Builder::new()
            .name(format!("worker_{i}"))
            .spawn(move || {
                info!("Starting thread");
                batch_process(&config, &fs, &format!("{}", i + 1), has_zip, arc_plan, rx)
            })
            .context("Could not spawn worker thread")?;
        handles.push(handle);
    }

    let extraction_result = (|| -> anyhow::Result<()> {
        let mut planner = plan.extract_once_planner();

        let mut writers: HashMap<InputFileIndex, XyzInternalWriter<_>> = HashMap::default();
        let mut bounds_by_tile: HashMap<InputFileIndex, contours::PointBounds> = HashMap::default();

        let options = las::ReaderOptions::default().with_laz_parallelism(if config.laz_parallel {
            las::LazParallelism::Yes
        } else {
            las::LazParallelism::No
        });
        log::debug!("Using LAZ parallelism: {:?}", config.laz_parallel);

        // prepare buffers needed for extraction of LAZ files based on the planned operations
        let mut records = Vec::with_capacity(LAZ_BUFFER_SIZE);

        let &Config {
            zoff, thinfactor, ..
        } = &*config;

        let mut rng = rand::rng();
        let randdist = rand::distr::Bernoulli::new(thinfactor)?;
        let profile_extract = std::env::var_os("PULLAUTA_PROFILE_EXTRACT").is_some();
        let extract_pool = if config.extract_threads > 1 {
            Some(
                rayon::ThreadPoolBuilder::new()
                    .num_threads(config.extract_threads)
                    .build()
                    .context("creating extraction routing thread pool")?,
            )
        } else {
            None
        };
        log::debug!(
            "Using {} extraction routing threads",
            config.extract_threads
        );

        while let Some(ops) = planner.next_operation() {
            for op in ops {
                match op {
                    Operation::Extract { from, to } => {
                        log::trace!("Extracting from {from:?} to {to:?}");

                        let laz_p = plan.get_input_file(from);
                        let extract_started = profile_extract.then(Instant::now);
                        let mut decode_time = Duration::ZERO;
                        let mut route_time = Duration::ZERO;
                        let mut write_time = Duration::ZERO;
                        let mut points_read = 0u64;
                        let mut records_routed = 0u64;

                        let mut reader = Reader::with_options(fs.open(&laz_p.path)?, options)?;

                        let mut pd = PointDataBuilder::new().for_header(reader.header()).build();
                        let destinations = to
                            .iter()
                            .map(|&to_i| {
                                (
                                    to_i,
                                    plan.get_input_file(to_i).header.bounds.expand(padding),
                                    to_i == from,
                                )
                            })
                            .collect::<Vec<_>>();
                        let mut routed_sets = vec![Vec::<XyzRecord>::new(); destinations.len()];
                        let mut decoded = Vec::<XyzRecord>::new();

                        loop {
                            let decode_started = profile_extract.then(Instant::now);
                            let n = reader.fill_points(LAZ_BUFFER_SIZE as u64, &mut pd)?;
                            if let Some(started) = decode_started {
                                decode_time += started.elapsed();
                            }
                            if n == 0 {
                                break;
                            }
                            points_read += n;

                            if destinations.len() > 1 {
                                // Decode each point once, then test every destination. The previous
                                // path decoded the whole chunk again for each tile.
                                let route_started = profile_extract.then(Instant::now);
                                decoded.clear();
                                for (
                                    pt_x,
                                    pt_y,
                                    pt_z,
                                    pt_classification,
                                    pt_number_of_returns,
                                    pt_return_number,
                                ) in izip!(
                                    pd.x(),
                                    pd.y(),
                                    pd.z(),
                                    pd.classification(),
                                    pd.number_of_returns(),
                                    pd.return_number()
                                ) {
                                    decoded.push(XyzRecord {
                                        x: pt_x,
                                        y: pt_y,
                                        z: (pt_z + zoff) as f32,
                                        classification: pt_classification,
                                        number_of_returns: pt_number_of_returns,
                                        return_number: pt_return_number,
                                        ..Default::default()
                                    });
                                }
                                for bucket in &mut routed_sets {
                                    bucket.clear();
                                }
                                let mut chunk_bounds =
                                    vec![contours::PointBounds::default(); destinations.len()];
                                if thinfactor == 1.0
                                    && config.extract_threads > 1
                                    && decoded.len() >= 8192
                                {
                                    let chunk_len = decoded.len().div_ceil(config.extract_threads);
                                    let partials = extract_pool
                                        .as_ref()
                                        .expect("routing pool created for parallel extraction")
                                        .install(|| {
                                            decoded
                                                .par_chunks(chunk_len)
                                                .map(|chunk| {
                                                    let mut local_routed =
                                                        vec![Vec::new(); destinations.len()];
                                                    let mut local_bounds = vec![
                                                        contours::PointBounds::default();
                                                        destinations.len()
                                                    ];
                                                    fan_out_unthinned(
                                                        chunk,
                                                        &destinations,
                                                        &mut local_routed,
                                                        &mut local_bounds,
                                                    );
                                                    (local_routed, local_bounds)
                                                })
                                                .collect::<Vec<_>>()
                                        });
                                    for (local_routed, local_bounds) in partials {
                                        for (dst, src) in routed_sets.iter_mut().zip(local_routed) {
                                            dst.extend_from_slice(&src);
                                        }
                                        for (dst, src) in chunk_bounds.iter_mut().zip(local_bounds)
                                        {
                                            dst.merge(src);
                                        }
                                    }
                                } else if thinfactor == 1.0 {
                                    fan_out_unthinned(
                                        &decoded,
                                        &destinations,
                                        &mut routed_sets,
                                        &mut chunk_bounds,
                                    );
                                } else {
                                    // Thinning keeps the per-destination random stream: every point
                                    // of one tile is sampled before the next tile.
                                    for (index, (_, rect, to_self)) in
                                        destinations.iter().enumerate()
                                    {
                                        for point in &decoded {
                                            if (*to_self || rect.contains(point.x, point.y))
                                                && rng.sample(randdist)
                                            {
                                                chunk_bounds[index].add(point.x, point.y, point.z);
                                                routed_sets[index].push(*point);
                                            }
                                        }
                                    }
                                }
                                if let Some(started) = route_started {
                                    route_time += started.elapsed();
                                }
                                for (index, (to_i, _, _)) in destinations.iter().enumerate() {
                                    bounds_by_tile
                                        .entry(*to_i)
                                        .or_default()
                                        .merge(chunk_bounds[index]);
                                    let to_file = plan.get_input_file(*to_i);
                                    records_routed += routed_sets[index].len() as u64;
                                    let write_started = profile_extract.then(Instant::now);
                                    let writer = match writers.entry(*to_i) {
                                        Entry::Occupied(e) => e.into_mut(),
                                        Entry::Vacant(e) => {
                                            let writer = XyzInternalWriter::new(
                                                fs.create(&to_file.staging_path)
                                                    .context("Could not create output file")?,
                                            );
                                            e.insert(writer)
                                        }
                                    };
                                    writer.write_records(&routed_sets[index])?;
                                    if let Some(started) = write_started {
                                        write_time += started.elapsed();
                                    }
                                }
                            } else {
                                // For thinning, preserve the current per-destination random stream.
                                // For one destination, retain the allocation-reusing serial path.
                                for &to_i in &to {
                                    let to_file = plan.get_input_file(to_i);
                                    let padded_bounds = to_file.header.bounds.expand(padding);

                                    let to_self = to_i == from;

                                    // convert all read points to records
                                    let route_started = profile_extract.then(Instant::now);
                                    records.clear();
                                    let mut bounds = contours::PointBounds::default();
                                    for (
                                        pt_x,
                                        pt_y,
                                        pt_z,
                                        pt_classification,
                                        pt_number_of_returns,
                                        pt_return_number,
                                    ) in izip!(
                                        pd.x(),
                                        pd.y(),
                                        pd.z(),
                                        pd.classification(),
                                        pd.number_of_returns(),
                                        pd.return_number()
                                    ) {
                                        if (to_self || padded_bounds.contains(pt_x, pt_y))
                                            && (thinfactor == 1.0 || rng.sample(randdist))
                                        {
                                            bounds.add(pt_x, pt_y, (pt_z + zoff) as f32);
                                            records.push(crate::io::xyz::XyzRecord {
                                                x: pt_x,
                                                y: pt_y,
                                                z: (pt_z + zoff) as f32,
                                                classification: pt_classification,
                                                number_of_returns: pt_number_of_returns,
                                                return_number: pt_return_number,
                                                ..Default::default()
                                            });
                                        }
                                    }
                                    if let Some(started) = route_started {
                                        route_time += started.elapsed();
                                    }
                                    records_routed += records.len() as u64;
                                    bounds_by_tile.entry(to_i).or_default().merge(bounds);

                                    // get or create the writer for this file
                                    let write_started = profile_extract.then(Instant::now);
                                    let writer = match writers.entry(to_i) {
                                        Entry::Occupied(e) => e.into_mut(),
                                        Entry::Vacant(e) => {
                                            let outfile = &to_file.staging_path;
                                            let writer = XyzInternalWriter::new(
                                                fs.create(outfile)
                                                    .context("Could not create output file")?,
                                            );
                                            e.insert(writer)
                                        }
                                    };

                                    // write all at once
                                    writer.write_records(&records)?;
                                    if let Some(started) = write_started {
                                        write_time += started.elapsed();
                                    }
                                }
                            }
                        }

                        if let Some(started) = extract_started {
                            debug!(
                                "[extract profile] input={} points_read={} destinations={} records_routed={} decode={:.3?} route={:.3?} write={:.3?} total={:.3?}",
                                laz_p.path.display(),
                                points_read,
                                to.len(),
                                records_routed,
                                decode_time,
                                route_time,
                                write_time,
                                started.elapsed(),
                            );
                        }
                    }
                    Operation::Process { tile } => {
                        log::trace!("Processing tile {tile:?}");
                        let finalize_started = profile_extract.then(Instant::now);

                        // make sure we close the file for this tile
                        if let Some(mut w) = writers.remove(&tile) {
                            w.finish().context("Could not finish writer")?;
                        } else {
                            anyhow::bail!("Internal error: missing writer for tile {tile:?}");
                        };
                        let finalize_time = finalize_started.map(|started| started.elapsed());
                        let staging_path = &plan.get_input_file(tile).staging_path;
                        let staging_bytes = if profile_extract {
                            Some(fs.file_size(staging_path)?)
                        } else {
                            None
                        };

                        // finally post output file for processing!
                        // This will block the main thread if the queue is full to provide backpressure.
                        let queue_started = profile_extract.then(Instant::now);
                        tx.push(PreparedTile {
                            tile,
                            bounds: Some(bounds_by_tile.remove(&tile).unwrap_or_default()),
                        });
                        if let Some(started) = finalize_started {
                            debug!(
                                "[extract profile] staged_tile={tile:?} bytes={} finalize={:.3?} queue_wait={:.3?} total={:.3?}",
                                staging_bytes.unwrap_or_default(),
                                finalize_time.unwrap_or_default(),
                                queue_started
                                    .map(|start| start.elapsed())
                                    .unwrap_or_default(),
                                started.elapsed(),
                            );
                        }
                    }
                }
            }
        }
        Ok(())
    })();

    // we are done, close the producer and wait for all threads to exit
    drop(tx);
    let mut worker_error = None;
    for handle in handles {
        match handle.join() {
            Ok(Ok(())) => {}
            Ok(Err(error)) => {
                worker_error.get_or_insert(error);
            }
            Err(_) => {
                worker_error.get_or_insert_with(|| anyhow::anyhow!("batch worker panicked"));
            }
        };
    }
    extraction_result?;
    if let Some(error) = worker_error {
        return Err(error);
    }

    // cleanup extracted shapefiles
    fs.remove_dir_all(&shapefiletmpdir)
        .context("Could not remove temporary shapefile folder")?;
    Ok(())
}

pub fn process_zip(
    fs: &impl FileSystem,
    config: &Config,
    thread: &String,
    tmpfolder: &Path,
    filenames: &[String],
    batch: bool,
) -> anyhow::Result<()> {
    let mut timing = Timing::start_now("process_zip");
    let &Config {
        pnorthlineswidth,
        pnorthlinesangle,
        ..
    } = config;
    #[cfg(feature = "shapefile")]
    {
        if !batch && !filenames.is_empty() {
            info!("Rendering shape files");
            timing.start_section("unzip and render shape files");
            crate::shapefile::unzip_and_render(fs, config, tmpfolder, filenames)
                .map_err(|error| anyhow::anyhow!(error.to_string()))?;
        } else {
            crate::shapefile::render(fs, config, tmpfolder, true)
                .map_err(|error| anyhow::anyhow!(error.to_string()))?;
        }
    }
    if !cfg!(feature = "shapefile") && !batch && !filenames.is_empty() {
        return Err(anyhow::anyhow!(SHAPEFILE_FEATURE_DISABLED));
    }

    info!("Rendering png maps");
    timing.start_section("Rendering png map with depressions");
    render::render_both(
        fs,
        config,
        thread,
        tmpfolder,
        pnorthlinesangle,
        pnorthlineswidth,
    )
    .map_err(|error| anyhow::anyhow!(error.to_string()))?;

    Ok(())
}

fn parse_xyz_value<T: std::str::FromStr>(
    value: Option<&str>,
    line_number: usize,
    field: &str,
) -> std::io::Result<T> {
    value
        .ok_or_else(|| {
            std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("line {line_number}: missing {field}"),
            )
        })?
        .parse()
        .map_err(|_| {
            std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("line {line_number}: invalid {field}"),
            )
        })
}

fn parse_xyz_line(line: &str, line_number: usize) -> std::io::Result<Option<XyzRecord>> {
    if line.trim().is_empty() {
        return Ok(None);
    }
    let mut parts = line.split_whitespace();
    let x: f64 = parse_xyz_value(parts.next(), line_number, "x coordinate")?;
    let y: f64 = parse_xyz_value(parts.next(), line_number, "y coordinate")?;
    let z: f64 = parse_xyz_value(parts.next(), line_number, "elevation")?;
    if !(x.is_finite() && y.is_finite() && z.is_finite() && (z as f32).is_finite()) {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("line {line_number}: coordinates and elevation must be finite"),
        ));
    }
    let classification = parts.next().map_or(Ok(2), |value| {
        parse_xyz_value(Some(value), line_number, "classification")
    })?;
    let number_of_returns = parts.next().map_or(Ok(0), |value| {
        parse_xyz_value(Some(value), line_number, "number of returns")
    })?;
    let return_number = parts.next().map_or(Ok(0), |value| {
        parse_xyz_value(Some(value), line_number, "return number")
    })?;
    Ok(Some(XyzRecord {
        x,
        y,
        z: z as f32,
        classification,
        number_of_returns,
        return_number,
        ..Default::default()
    }))
}

pub(crate) fn read_world_file(fs: &impl FileSystem, path: &Path) -> anyhow::Result<[f64; 6]> {
    let text = fs.read_to_string(path)?;
    let values: Vec<f64> = text
        .split_whitespace()
        .map(str::parse)
        .collect::<Result<_, _>>()?;
    anyhow::ensure!(
        values.len() == 6 && values.iter().all(|value| value.is_finite()),
        "{} must contain six finite world-file values",
        path.display()
    );
    Ok([
        values[0], values[1], values[2], values[3], values[4], values[5],
    ])
}

fn crop_canvas_dimension(extent: f64, scalefactor: f64) -> anyhow::Result<u32> {
    anyhow::ensure!(
        extent.is_finite() && extent >= 0.0 && scalefactor.is_finite() && scalefactor > 0.0,
        "invalid map bounds or scale for crop canvas"
    );
    checked_image_dimension(extent * PX_PER_M / scalefactor + CROP_CANVAS_MARGIN_PX)
}

fn checked_image_dimension(pixels: f64) -> anyhow::Result<u32> {
    anyhow::ensure!(
        pixels.is_finite() && pixels > 0.0 && pixels <= f64::from(u32::MAX),
        "image dimensions exceed the supported range"
    );
    Ok(pixels as u32)
}

/// Points kept while converting input, so a vegetation-only run can skip reading them back.
struct ReusedPoints {
    points: Option<Vec<XyzRecord>>,
}

impl ReusedPoints {
    fn new(enabled: bool) -> Self {
        Self {
            points: enabled.then(Vec::new),
        }
    }

    fn reserve(&mut self, count: u64) {
        if count == 0 {
            return;
        }
        let Some(points) = &mut self.points else {
            return;
        };
        let Some(capacity) = contours::reusable_point_capacity(count) else {
            self.points = None;
            return;
        };
        if points.try_reserve_exact(capacity).is_err() {
            self.points = None;
        }
    }

    fn push(&mut self, record: XyzRecord) {
        let Some(points) = &mut self.points else {
            return;
        };
        let next = (points.len() as u64).saturating_add(1);
        if contours::reusable_point_capacity(next).is_none() {
            self.points = None;
            return;
        }
        points.push(record);
    }

    fn into_vec(self) -> Option<Vec<XyzRecord>> {
        self.points.filter(|points| !points.is_empty())
    }
}

pub fn process_tile(
    fs: &(impl FileSystem + Sync),
    config: &Config,
    thread: &String,
    tmpfolder: &Path,
    input_file: &Path,
    skip_rendering: bool,
) -> anyhow::Result<()> {
    process_tile_inner(
        fs,
        config,
        thread,
        tmpfolder,
        input_file,
        skip_rendering,
        ProcessTileExtras::default(),
    )
}

fn process_tile_inner(
    fs: &(impl FileSystem + Sync),
    config: &Config,
    thread: &String,
    tmpfolder: &Path,
    input_file: &Path,
    skip_rendering: bool,
    extras: ProcessTileExtras,
) -> anyhow::Result<()> {
    let ProcessTileExtras {
        prepared_in_place,
        bounds,
    } = extras;
    let mut timing = Timing::start_now("process_tile");
    fs.create_dir_all(tmpfolder)?;

    let &Config {
        pnorthlinesangle,
        pnorthlineswidth,
        skipknolldetection,
        ..
    } = config;

    timing.start_section("preparing input file");
    info!("Preparing input file");

    let filename = input_file
        .file_name()
        .ok_or_else(|| anyhow::anyhow!("No extension for input file {}", input_file.display()))?
        .to_string_lossy()
        .to_lowercase();

    let target_file = tmpfolder.join("xyztemp.xyz.bin");
    // Single-file conversion already sees every stored point. Recording the
    // bounds here lets the heightmap skip a second read of xyztemp.xyz.bin.
    // When the copy fits, vegetation reuses those points and skips that read.
    let mut converted_bounds = None;
    let mut reused_points = ReusedPoints::new(config.vegeonly);

    if filename.ends_with(".xyz") {
        // if we are here we don't know if the file has at least 6 columns, but we assume that it is in the format
        // x y z classification number_of_returns return_number

        info!("Converting points from .xyz to internal binary format");

        debug!("Writing records to {:?}", target_file);
        let mut writer = XyzInternalWriter::new(fs.create(&target_file)?);
        let mut line_number = 0usize;
        read_lines_no_alloc(fs, input_file, |line| {
            line_number += 1;
            if let Some(record) = parse_xyz_line(line, line_number)? {
                if bounds.is_none() {
                    converted_bounds
                        .get_or_insert_with(contours::PointBounds::default)
                        .add(record.x, record.y, record.z);
                }
                reused_points.push(record);
                writer.write_records(&[record])?;
            }
            Ok(())
        })
        .with_context(|| format!("reading XYZ input {}", input_file.display()))?;
        writer.finish()?;
    } else if filename.ends_with(".laz") || filename.ends_with(".las") {
        info!("Converting points from .laz/laz to internal binary format");
        let &Config {
            thinfactor,
            xfactor,
            yfactor,
            zfactor,
            zoff,
            ..
        } = config;

        if thinfactor != 1.0 {
            info!("Using thinning factor {thinfactor}");
        }

        let mut rng = rand::rng();
        let randdist = rand::distr::Bernoulli::new(thinfactor)?;

        let options = las::ReaderOptions::default().with_laz_parallelism(if config.laz_parallel {
            las::LazParallelism::Yes
        } else {
            las::LazParallelism::No
        });
        let mut reader = Reader::with_options(fs.open(input_file)?, options)?;
        reused_points.reserve(reader.header().number_of_points());

        debug!("Writing records to {:?}", target_file);
        let mut writer = XyzInternalWriter::new(fs.create(&target_file)?);

        let mut records = Vec::with_capacity(LAZ_BUFFER_SIZE);
        let mut pd = PointDataBuilder::new().for_header(reader.header()).build();
        loop {
            let n = reader.fill_points(LAZ_BUFFER_SIZE as u64, &mut pd)?;

            if n == 0 {
                break;
            }

            // convert all read points to records
            records.clear();
            for (pt_x, pt_y, pt_z, pt_classification, pt_number_of_returns, pt_return_number) in izip!(
                pd.x(),
                pd.y(),
                pd.z(),
                pd.classification(),
                pd.number_of_returns(),
                pd.return_number()
            ) {
                if thinfactor == 1.0 || rng.sample(randdist) {
                    let record = crate::io::xyz::XyzRecord {
                        x: pt_x * xfactor,
                        y: pt_y * yfactor,
                        z: (pt_z * zfactor + zoff) as f32,
                        classification: pt_classification,
                        number_of_returns: pt_number_of_returns,
                        return_number: pt_return_number,
                        ..Default::default()
                    };
                    if bounds.is_none() {
                        converted_bounds
                            .get_or_insert_with(contours::PointBounds::default)
                            .add(record.x, record.y, record.z);
                    }
                    reused_points.push(record);
                    records.push(record);
                }
            }

            // write all at once
            writer.write_records(&records)?;
        }
        writer.finish()?;
    } else if filename.ends_with(".xyz.bin") {
        if prepared_in_place {
            anyhow::ensure!(input_file == target_file, "prepared input path mismatch");
            debug!("Using prepared input file in place");
        } else {
            info!("Copying input file");
            fs.copy(input_file, target_file)?;
        }
    } else {
        return Err(anyhow::anyhow!(
            "Unsupported input file: {}",
            input_file.display()
        ));
    }

    info!("Done");

    let &Config {
        scalefactor,
        vegeonly,
        cliffsonly,
        contoursonly,
        ..
    } = config;

    // The ground grid is what vegetation interpolates. Contours and knolls are not part of it.
    if vegeonly {
        info!("Ground heightmap");
        timing.start_section("ground heightmap");
    } else {
        info!("Knoll detection part 1");
        timing.start_section("knoll detection part 1");
    }

    let point_bounds = bounds.or(converted_bounds);
    let contours::HeightmapBuild {
        heightmap: xyz_03,
        points: retained_points,
    } = if let Some(points) = reused_points.into_vec() {
        debug!(
            "Building ground heightmap from {} converted points",
            points.len()
        );
        let heightmap = contours::heightmap_from_points(config, &points, point_bounds)
            .map_err(|error| anyhow::anyhow!(error.to_string()))?;
        contours::HeightmapBuild {
            heightmap,
            points: Some(points),
        }
    } else {
        contours::xyz2heightmap_with_bounds(
            fs,
            config,
            tmpfolder,
            "xyztemp.xyz.bin", //point cloud in
            point_bounds,
            vegeonly && !cliffsonly && !contoursonly,
        )
        .map_err(|error| anyhow::anyhow!(error.to_string()))?
    };
    // Later stages read the grid in memory. The file is for cliffs, or for a temp
    // directory that actually keeps it. The vegetation folder copy drops it.
    let save_heightmap = if vegeonly && config.vector_output {
        config.savetempfiles && !(config.batch && config.savetempfolders)
    } else if vegeonly {
        config.savetempfiles || config.savetempfolders
    } else {
        true
    };
    let basemapcontours = config.basemapcontours;

    // Persisting the grid only copies bytes. Contours, knolls and vegetation read the
    // in-memory grid, so they do not wait for those files.
    let primary_path = tmpfolder.join(if vegeonly { "xyz2.hmap" } else { "xyz_03.hmap" });
    let secondary_path = tmpfolder.join("xyz2.hmap");
    std::thread::scope(|scope| -> anyhow::Result<()> {
        let primary_save = save_heightmap.then(|| {
            scope.spawn(|| {
                xyz_03
                    .to_file(fs, &primary_path)
                    .map_err(|error| anyhow::anyhow!(error.to_string()))
            })
        });
        let secondary_save = (save_heightmap && !vegeonly).then(|| {
            scope.spawn(|| {
                xyz_03
                    .to_file(fs, &secondary_path)
                    .map_err(|error| anyhow::anyhow!(error.to_string()))
            })
        });

        if !(vegeonly || cliffsonly) {
            contours::heightmap2contours(
                fs,
                tmpfolder,
                scalefactor * 0.3,
                &xyz_03,
                "contours03.dxf.bin", // dxf curves generated from the heightmap
                config.output_dxf,
            )
            .map_err(|error| anyhow::anyhow!(error.to_string()))?;
        }

        if !vegeonly && !cliffsonly {
            if basemapcontours != 0.0 {
                info!("Basemap contours");
                contours::heightmap2contours(
                    fs,
                    tmpfolder,
                    basemapcontours,
                    &xyz_03,
                    "basemap.dxf.bin", // generate dxf contours
                    config.output_dxf,
                )
                .map_err(|error| anyhow::anyhow!(error.to_string()))?;
            }
            if !skipknolldetection {
                info!("Knoll detection part 2");
                timing.start_section("knoll detection part 2");
                knolls::knolldetector_with_heightmap(fs, config, tmpfolder, Some(&xyz_03))?;
            }
        }

        if vegeonly && !cliffsonly && !contoursonly {
            info!("Vegetation generation");
            timing.start_section("vegetation generation");
            let make_vegetation = if config.vector_output {
                vegetation::makevege_with_water(
                    fs,
                    config,
                    tmpfolder,
                    Some(&xyz_03),
                    retained_points.as_deref(),
                )
            } else {
                vegetation::makevege_reusing_points(
                    fs,
                    config,
                    tmpfolder,
                    Some(&xyz_03),
                    retained_points.as_deref(),
                )
            };
            make_vegetation.map_err(|error| anyhow::anyhow!(error.to_string()))?;
        }

        if let Some(save) = primary_save {
            save.join().expect("heightmap write panicked")?;
        }
        if let Some(save) = secondary_save {
            save.join().expect("heightmap write panicked")?;
        }
        Ok(())
    })?;

    if !vegeonly && !cliffsonly {
        let halfinterval = config.contour_interval / 2.0 * scalefactor;
        info!("Contour generation part 1");
        timing.start_section("contour generation part 1");
        if !skipknolldetection {
            // Smooth and raise knolls in the grid we already have, then contour that result.
            let xyz_knolls = knolls::xyzknolls_with_heightmap(fs, config, tmpfolder, Some(xyz_03))
                .map_err(|error| anyhow::anyhow!(error.to_string()))?;
            info!("Contour generation part 2");
            timing.start_section("contour generation part 2");
            contours::heightmap2contours(
                fs,
                tmpfolder,
                halfinterval,
                &xyz_knolls,
                "out.dxf.bin", // generates dxf curves
                config.output_dxf,
            )
            .map_err(|error| anyhow::anyhow!(error.to_string()))?;
            info!("Contour generation part 3");
            timing.start_section("contour generation part 3");
            merge::smoothjoin_with_heightmap(fs, config, tmpfolder, Some(&xyz_knolls))
                .map_err(|error| anyhow::anyhow!(error.to_string()))?;
        } else {
            info!("Contour generation part 2");
            timing.start_section("contour generation part 2");
            contours::heightmap2contours(
                fs,
                tmpfolder,
                halfinterval,
                &xyz_03,
                "out.dxf.bin", // generate dxf curves
                config.output_dxf,
            )
            .map_err(|error| anyhow::anyhow!(error.to_string()))?;
            info!("Contour generation part 3");
            timing.start_section("contour generation part 3");
            merge::smoothjoin(fs, config, tmpfolder)
                .map_err(|error| anyhow::anyhow!(error.to_string()))?;
        }

        info!("Contour generation part 4");
        timing.start_section("contour generation part 4");
        knolls::dotknolls(fs, config, tmpfolder)
            .map_err(|error| anyhow::anyhow!(error.to_string()))?;
    }

    if !cliffsonly && !contoursonly && !vegeonly {
        info!("Vegetation generation");
        timing.start_section("vegetation generation");
        vegetation::makevege(fs, config, tmpfolder)
            .map_err(|error| anyhow::anyhow!(error.to_string()))?;
    }

    if !vegeonly && !contoursonly {
        info!("Cliff generation");
        timing.start_section("cliff generation");
        cliffs::makecliffs(fs, config, tmpfolder)
            .map_err(|error| anyhow::anyhow!(error.to_string()))?;
    }
    if !vegeonly && !contoursonly && !cliffsonly && config.detectbuildings {
        info!("Detecting buildings");
        timing.start_section("detecting buildings");
        blocks::blocks(fs, tmpfolder).map_err(|error| anyhow::anyhow!(error.to_string()))?;
    }
    if config.vector_output && vegeonly {
        timing.start_section("temporary file cleanup");
        // The per-tile folder copy keeps vegetation.png, its world file, water.txt
        // and scan_year.txt. The point cloud and heightmap are not among them.
        if !config.savetempfiles || (config.batch && config.savetempfolders) {
            fs.remove_file(tmpfolder.join("xyztemp.xyz.bin"))?;
            let heightmap = tmpfolder.join("xyz2.hmap");
            if fs.exists(&heightmap) {
                fs.remove_file(heightmap)?;
            }
        }
    } else if config.vector_output && !vegeonly && !contoursonly && !cliffsonly {
        info!("Vector output");
        // the formlines come from draw_curves, also without an image
        timing.start_section("formlines");
        let mut img = RgbaImage::from_pixel(1, 1, TRANSPARENT_BLACK_RGBA);
        render::draw_curves(fs, config, &mut img, tmpfolder, false, false)
            .map_err(|error| anyhow::anyhow!(error.to_string()))?;
        timing.start_section("water cells");
        vegetation::watercells(fs, config, tmpfolder)
            .map_err(|error| anyhow::anyhow!(error.to_string()))?;
        timing.start_section("dxf of the final layers");
        for name in ["out2", "formlines", "c2g", "c3g", "dotknolls"] {
            let bin = tmpfolder.join(format!("{name}.dxf.bin"));
            if fs.exists(&bin) {
                let dxf = tmpfolder.join(format!("{name}.dxf"));
                crate::io::bin2dxf(fs, &bin.to_string_lossy(), &dxf.to_string_lossy())
                    .map_err(|error| anyhow::anyhow!(error.to_string()))?;
            }
        }
    } else if !skip_rendering && !vegeonly && !contoursonly && !cliffsonly {
        info!("Rendering png maps");
        timing.start_section("rendering png map with depressions");
        render::render_both(
            fs,
            config,
            thread,
            tmpfolder,
            pnorthlinesangle,
            pnorthlineswidth,
        )
        .map_err(|error| anyhow::anyhow!(error.to_string()))?;
    } else if contoursonly {
        info!("Rendering formlines");
        timing.start_section("rendering formlines");
        let mut img = RgbaImage::from_pixel(1, 1, TRANSPARENT_BLACK_RGBA);
        render::draw_curves(fs, config, &mut img, tmpfolder, false, false)
            .map_err(|error| anyhow::anyhow!(error.to_string()))?;
    } else {
        info!("Skipped rendering");
    }
    info!("All done!");
    Ok(())
}

pub fn batch_process<T: Into<PreparedTile>>(
    conf: &Config,
    fs: &(impl FileSystem + Sync),
    thread: &String,
    has_zip: bool,
    plan: Arc<Plan>,
    rx: Consumer<T>,
) -> anyhow::Result<()> {
    let &Config {
        vegeonly,
        cliffsonly,
        contoursonly,
        savetempfolders,
        savetempfiles,
        scalefactor,
        vege_bitmode,
        ..
    } = conf;

    let Config { batchoutfolder, .. } = conf;

    let mut worker_error = None;
    // Keep draining the queue after a failed tile so the producer cannot block
    // forever when all workers have encountered an error.
    while let Some(prepared) = rx.pop() {
        let prepared = prepared.into();
        let laz_path = prepared.tile;
        if worker_error.is_some() {
            continue;
        }
        let tile_name = format!("{laz_path:?}");
        let tile_result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            (|| -> anyhow::Result<()> {
                let file_to_process = plan.get_input_file(laz_path);

                let infile = file_to_process.path.as_path();
                let laz = infile
                    .file_stem()
                    .and_then(|stem| stem.to_str())
                    .ok_or_else(|| {
                        anyhow::anyhow!("invalid input filename {}", infile.display())
                    })?;
                let outfile = file_to_process.output_path.as_path();

                info!("{} -> {}", infile.display(), outfile.display());

                let Rect {
                    minx,
                    miny,
                    maxx,
                    maxy,
                } = file_to_process.header.bounds;

                let tmpfolder = PathBuf::from(format!("temp{thread}"));
                // The worker owns this staged cloud. Put it where the tile reads it
                // instead of keeping a second copy beside the temp folder.
                fs.create_dir_all(&tmpfolder)?;
                let tmp_filename = tmpfolder.join("xyztemp.xyz.bin");
                if fs.exists(&tmp_filename) {
                    fs.remove_file(&tmp_filename)?;
                }
                debug!(
                    "Moving input file {} -> {}",
                    file_to_process.staging_path.display(),
                    tmp_filename.display()
                );
                fs.rename(&file_to_process.staging_path, &tmp_filename)?;

                if !has_zip {
                    // Delete artifacts of a previous run where there would have been a zip
                    let low_file = tmpfolder.join("low.png");
                    if fs.exists(&low_file) {
                        fs.remove_file(low_file)?;
                    }
                    let high_file = tmpfolder.join("high.png");
                    if fs.exists(&high_file) {
                        fs.remove_file(high_file)?;
                    }
                }

                // Process the tile
                process_tile_inner(
                    fs,
                    conf,
                    thread,
                    &tmpfolder,
                    &tmp_filename,
                    has_zip,
                    ProcessTileExtras {
                        prepared_in_place: true,
                        bounds: prepared.bounds,
                    },
                )?;

                if has_zip && !vegeonly && !cliffsonly && !contoursonly {
                    process_zip(fs, conf, thread, &tmpfolder, &[], true)?;
                }

                // Full-map rendering is the only producer of pullautus*.png.
                if !vegeonly {
                    let tfw_in = PathBuf::from(format!("pullautus{thread}.pgw"));
                    if fs.exists(&tfw_in) {
                        let [tfw0, tfw1, tfw2, tfw3, tfw4, tfw5] = read_world_file(fs, &tfw_in)?;

                        let dx = minx - tfw4;
                        let dy = -maxy + tfw5;

                        let mut pgw_file_out = fs.create(&tfw_in)?;
                        write!(
                            &mut pgw_file_out,
                            "{}\r\n{}\r\n{}\r\n{}\r\n{}\r\n{}\r\n",
                            tfw0,
                            tfw1,
                            tfw2,
                            tfw3,
                            minx + tfw0 / 2.0,
                            maxy - tfw0 / 2.0
                        )?;

                        drop(pgw_file_out);
                        fs.copy(
                            Path::new(&format!("pullautus{thread}.pgw")),
                            Path::new(&format!("pullautus_depr{thread}.pgw")),
                        )?;

                        let orig_img = fs.read_image_png(format!("pullautus{thread}.png"))?;
                        let mut img = RgbImage::from_pixel(
                            crop_canvas_dimension(maxx - minx, scalefactor)?,
                            crop_canvas_dimension(maxy - miny, scalefactor)?,
                            WHITE_RGB,
                        );
                        image::imageops::overlay(
                            &mut img,
                            &orig_img.to_rgb8(),
                            (-dx * PX_PER_M / scalefactor) as i64,
                            (-dy * PX_PER_M / scalefactor) as i64,
                        );

                        img.write_to(
                            &mut fs.create(format!("pullautus{thread}.png"))?,
                            image::ImageFormat::Png,
                        )?;

                        let orig_img = fs.read_image_png(format!("pullautus_depr{thread}.png"))?;
                        let mut img = RgbImage::from_pixel(
                            crop_canvas_dimension(maxx - minx, scalefactor)?,
                            crop_canvas_dimension(maxy - miny, scalefactor)?,
                            WHITE_RGB,
                        );
                        image::imageops::overlay(
                            &mut img,
                            &orig_img.to_rgb8(),
                            (-dx * PX_PER_M / scalefactor) as i64,
                            (-dy * PX_PER_M / scalefactor) as i64,
                        );

                        img.write_to(
                            &mut fs.create(format!("pullautus_depr{thread}.png"))?,
                            image::ImageFormat::Png,
                        )?;

                        fs.copy(format!("pullautus{thread}.png"), outfile)?;
                        fs.copy(
                            format!("pullautus{thread}.pgw"),
                            format!("{batchoutfolder}/{laz}.pgw"),
                        )?;
                        fs.copy(
                            format!("pullautus_depr{thread}.png"),
                            format!("{batchoutfolder}/{laz}_depr.png"),
                        )?;
                        fs.copy(
                            format!("pullautus_depr{thread}.pgw"),
                            format!("{batchoutfolder}/{laz}_depr.pgw"),
                        )?;
                    }
                }

                if savetempfiles {
                    if !contoursonly && !cliffsonly {
                        let path = format!("temp{thread}/undergrowth.pgw");
                        let tfw_in = Path::new(&path);
                        let [tfw0, tfw1, tfw2, tfw3, tfw4, tfw5] = read_world_file(fs, tfw_in)?;

                        let dx = minx - tfw4;
                        let dy = -maxy + tfw5;

                        let mut pgw_file_out = fs.create(PathBuf::from(&format!(
                            "{batchoutfolder}/{laz}_undergrowth.pgw"
                        )))?;
                        write!(
                            &mut pgw_file_out,
                            "{}\r\n{}\r\n{}\r\n{}\r\n{}\r\n{}\r\n",
                            tfw0,
                            tfw1,
                            tfw2,
                            tfw3,
                            minx + tfw0 / 2.0,
                            maxy - tfw0 / 2.0
                        )?;
                        drop(pgw_file_out);

                        let mut orig_img_reader = image::ImageReader::new(
                            fs.open(format!("temp{thread}/undergrowth.png"))?,
                        );
                        orig_img_reader.set_format(image::ImageFormat::Png);
                        orig_img_reader.no_limits();
                        let orig_img = orig_img_reader.decode()?;
                        let mut img = RgbaImage::from_pixel(
                            crop_canvas_dimension(maxx - minx, scalefactor)?,
                            crop_canvas_dimension(maxy - miny, scalefactor)?,
                            TRANSPARENT_WHITE_RGBA,
                        );
                        image::imageops::overlay(
                            &mut img,
                            &orig_img,
                            (-dx * PX_PER_M / scalefactor) as i64,
                            (-dy * PX_PER_M / scalefactor) as i64,
                        );

                        img.write_to(
                            &mut fs.create(format!("{batchoutfolder}/{laz}_undergrowth.png"))?,
                            image::ImageFormat::Png,
                        )?;

                        let mut orig_img_reader = image::ImageReader::new(
                            fs.open(format!("temp{thread}/vegetation.png"))?,
                        );
                        orig_img_reader.set_format(image::ImageFormat::Png);
                        orig_img_reader.no_limits();
                        let orig_img = orig_img_reader.decode()?;
                        let mut img = RgbImage::from_pixel(
                            checked_image_dimension(maxx - minx + GRID_PIXEL_SIZE_M)?,
                            checked_image_dimension(maxy - miny + GRID_PIXEL_SIZE_M)?,
                            WHITE_RGB,
                        );
                        image::imageops::overlay(
                            &mut img,
                            &orig_img.to_rgb8(),
                            -dx as i64,
                            -dy as i64,
                        );

                        img.write_to(
                            &mut fs.create(format!("{batchoutfolder}/{laz}_vege.png"))?,
                            image::ImageFormat::Png,
                        )?;

                        let mut pgw_file_out =
                            fs.create(format!("{batchoutfolder}/{laz}_vege.pgw"))?;
                        write!(
                            &mut pgw_file_out,
                            "1.0\r\n0.0\r\n0.0\r\n-1.0\r\n{}\r\n{}\r\n",
                            minx + GRID_PIXEL_SIZE_M / 2.0,
                            maxy - GRID_PIXEL_SIZE_M / 2.0
                        )?;

                        drop(pgw_file_out);

                        if vege_bitmode {
                            let orig_img =
                                fs.read_image_png(format!("temp{thread}/vegetation_bit.png"))?;
                            let mut img = GrayImage::from_pixel(
                                checked_image_dimension(maxx - minx + GRID_PIXEL_SIZE_M)?,
                                checked_image_dimension(maxy - miny + GRID_PIXEL_SIZE_M)?,
                                BLACK_LUMA,
                            );
                            image::imageops::overlay(
                                &mut img,
                                &orig_img.to_luma8(),
                                -dx as i64,
                                -dy as i64,
                            );
                            img.write_to(
                                &mut fs.create(format!("{batchoutfolder}/{laz}_vege_bit.png"))?,
                                image::ImageFormat::Png,
                            )?;

                            let orig_img =
                                fs.read_image_png(format!("temp{thread}/undergrowth_bit.png"))?;
                            let mut img = GrayImage::from_pixel(
                                checked_image_dimension(maxx - minx + GRID_PIXEL_SIZE_M)?,
                                checked_image_dimension(maxy - miny + GRID_PIXEL_SIZE_M)?,
                                BLACK_LUMA,
                            );
                            image::imageops::overlay(
                                &mut img,
                                &orig_img.to_luma8(),
                                -dx as i64,
                                -dy as i64,
                            );
                            img.write_to(
                                &mut fs.create(format!(
                                    "{batchoutfolder}/{laz}_undergrowth_bit.png"
                                ))?,
                                image::ImageFormat::Png,
                            )?;

                            fs.copy(
                                format!("{batchoutfolder}/{laz}_vege.pgw"),
                                format!("{batchoutfolder}/{laz}_vege_bit.pgw"),
                            )?;

                            fs.copy(
                                format!("{batchoutfolder}/{laz}_vege.pgw"),
                                format!("{batchoutfolder}/{laz}_undergrowth_bit.pgw"),
                            )?;
                        }
                    }

                    if !vegeonly {
                        let out2_path = PathBuf::from(format!("temp{thread}/out2.dxf.bin"));
                        if fs.exists(&out2_path) {
                            crop::polylinebindxfcrop(
                                fs,
                                &out2_path,
                                Path::new(&format!("{batchoutfolder}/{laz}_contours.dxf.bin")),
                                conf.output_dxf,
                                minx,
                                miny,
                                maxx,
                                maxy,
                            )
                            .map_err(|error| anyhow::anyhow!(error.to_string()))?;
                        }
                        let dxf_files = ["c2g", "c3g", "contours03", "detected", "formlines"];
                        for dxf_file in dxf_files.iter() {
                            let dxf_path =
                                PathBuf::from(format!("temp{thread}/{dxf_file}.dxf.bin"));
                            if fs.exists(&dxf_path) {
                                crop::polylinebindxfcrop(
                                    fs,
                                    &dxf_path,
                                    Path::new(&format!(
                                        "{batchoutfolder}/{laz}_{dxf_file}.dxf.bin"
                                    )),
                                    conf.output_dxf,
                                    minx,
                                    miny,
                                    maxx,
                                    maxy,
                                )
                                .map_err(|error| anyhow::anyhow!(error.to_string()))?;
                            }
                        }
                        let dotknolls_file =
                            PathBuf::from(format!("temp{thread}/dotknolls.dxf.bin"));
                        if fs.exists(&dotknolls_file) {
                            crop::pointbindxfcrop(
                                fs,
                                &dotknolls_file,
                                Path::new(&format!("{batchoutfolder}/{laz}_dotknolls.dxf.bin")),
                                conf.output_dxf,
                                minx,
                                miny,
                                maxx,
                                maxy,
                            )
                            .map_err(|error| anyhow::anyhow!(error.to_string()))?;
                        }
                    }
                }

                if !vegeonly {
                    let basemap_file = PathBuf::from(format!("temp{thread}/basemap.dxf.bin"));
                    if fs.exists(&basemap_file) {
                        crop::polylinebindxfcrop(
                            fs,
                            &basemap_file,
                            Path::new(&format!("{batchoutfolder}/{laz}_basemap.dxf.bin")),
                            conf.output_dxf,
                            minx,
                            miny,
                            maxx,
                            maxy,
                        )
                        .map_err(|error| anyhow::anyhow!(error.to_string()))?;
                    }
                }
                if savetempfolders {
                    fs.create_dir_all(format!("temp_{laz}_dir"))?;
                    for path in fs.list(format!("temp{thread}"))? {
                        if fs.exists(&path) {
                            let Some(filename) = path.file_name().and_then(|name| name.to_str())
                            else {
                                continue;
                            };
                            if vegeonly
                                && conf.vector_output
                                && ![
                                    "vegetation.png",
                                    "vegetation.pgw",
                                    "water.txt",
                                    "scan_year.txt",
                                ]
                                .contains(&filename)
                            {
                                continue;
                            }
                            fs.copy(&path, Path::new(&format!("temp_{laz}_dir/{filename}")))?;
                        }
                    }
                }
                Ok(())
            })()
        }));
        match tile_result {
            Ok(Ok(())) => {}
            Ok(Err(error)) => worker_error = Some(error),
            Err(_) => {
                worker_error = Some(anyhow::anyhow!(
                    "batch worker panicked while processing tile {tile_name}"
                ));
            }
        }
    }
    match worker_error {
        Some(error) => Err(error),
        None => Ok(()),
    }
}

#[cfg(test)]
mod tests {
    use super::{checked_image_dimension, parse_xyz_line, read_world_file};
    use crate::io::fs::{FileSystem, memory::MemoryFileSystem};
    use crate::io::xyz::XyzRecord;
    use std::io::Write;
    use std::path::Path;

    #[test]
    fn xyz_text_parser_accepts_whitespace_and_optional_fields() {
        assert_eq!(
            parse_xyz_line("  10.5\t20.25   3.5  ", 4).unwrap(),
            Some(XyzRecord {
                x: 10.5,
                y: 20.25,
                z: 3.5,
                classification: 2,
                number_of_returns: 0,
                return_number: 0,
                ..Default::default()
            })
        );
        assert_eq!(parse_xyz_line("  \t", 5).unwrap(), None);
    }

    #[test]
    fn xyz_text_parser_reports_malformed_rows() {
        for (line, expected) in [
            ("1 2", "line 7: missing elevation"),
            ("1 nope 3", "line 7: invalid y coordinate"),
            (
                "1 2 NaN",
                "line 7: coordinates and elevation must be finite",
            ),
            (
                "1 2 3e100",
                "line 7: coordinates and elevation must be finite",
            ),
            ("1 2 3 x", "line 7: invalid classification"),
        ] {
            let error = parse_xyz_line(line, 7).unwrap_err();
            assert!(error.to_string().contains(expected), "{error}");
        }
    }

    #[test]
    fn world_file_reader_requires_six_finite_values() {
        let fs = MemoryFileSystem::new();
        let mut file = fs.create("tile.pgw").unwrap();
        file.write_all(b"1\n0\n0\n-1\n10\n20\n").unwrap();
        drop(file);
        assert_eq!(
            read_world_file(&fs, Path::new("tile.pgw")).unwrap(),
            [1.0, 0.0, 0.0, -1.0, 10.0, 20.0]
        );

        for invalid in ["1\n0\n0\n-1\n10\n", "1\n0\n0\n-1\nNaN\n20\n"] {
            let mut file = fs.create("tile.pgw").unwrap();
            file.write_all(invalid.as_bytes()).unwrap();
            drop(file);
            assert!(read_world_file(&fs, Path::new("tile.pgw")).is_err());
        }
    }

    #[test]
    fn image_dimension_check_rejects_invalid_values() {
        assert_eq!(checked_image_dimension(10.9).unwrap(), 10);
        for invalid in [0.0, -1.0, f64::NAN, f64::INFINITY, u32::MAX as f64 + 1.0] {
            assert!(checked_image_dimension(invalid).is_err());
        }
    }
}
