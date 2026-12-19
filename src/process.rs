use anyhow::Context;
use image::{ImageBuffer, Pixel, RgbaImage};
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
use crate::io::xyz::PointRecords;
use crate::io::xyz::XyzInternalReader;
use crate::io::xyz::XyzInternalWriter;
use crate::io::xyz::XyzRecord;
use crate::knolls;
use crate::merge;
use crate::palette::{BLACK_LUMA, TRANSPARENT_BLACK_RGBA, TRANSPARENT_WHITE_RGBA, WHITE_RGB};
use crate::plan::InputFileIndex;
use crate::plan::Operation;
use crate::plan::Plan;
use crate::plan::Planner;
use crate::plan::Rect;
use crate::raster_limits::RasterSize;
use crate::render;
use crate::util::Consumer;
use crate::util::Timing;
use crate::util::read_lines_no_alloc;
use crate::vegetation;

mod staged_points;
use staged_points::{PointBudget, PointStage, StagedPoints};

// compute the number of elements we can buffer for 50MB of memory usage during LAZ -> XyzRecord conversion
const LAZ_BUFFER_SIZE: usize =
    LAZ_BUFFER_MEMORY_BYTES / (size_of::<las::Point>() + size_of::<XyzRecord>());

pub struct PreparedTile {
    tile: InputFileIndex,
    bounds: Option<contours::PointBounds>,
    points: Option<StagedPoints>,
}

impl From<InputFileIndex> for PreparedTile {
    fn from(tile: InputFileIndex) -> Self {
        Self { tile, bounds: None, points: None }
    }
}

/// Optional tile-run inputs when the point cloud is already staged or scanned.
#[derive(Default)]
struct ProcessTileExtras<'a> {
    prepared_in_place: bool,
    bounds: Option<contours::PointBounds>,
    points: Option<PointRecords<'a>>,
}

/// World coordinates of one raw LAS record, read straight from the point bytes.
/// `PointData`'s column iterators walk the buffer once per field, which made
/// converting a chunk several times slower than decoding it.
fn raw_xyz(record: &[u8], scale: [f64; 3], offset: [f64; 3]) -> (f64, f64, f64) {
    let scaled = |start: usize, axis: usize| {
        scale[axis] * f64::from(i32::from_le_bytes(record[start..start + 4].try_into().unwrap()))
            + offset[axis]
    };
    (scaled(0, 0), scaled(4, 1), scaled(8, 2))
}

/// Classification, number of returns and return number from one raw record.
fn raw_returns(record: &[u8], extended: bool) -> (u8, u8, u8) {
    let flags = record[14];
    if extended {
        (record[16], (flags >> 4) & 15, flags & 15)
    } else {
        (record[15] & 0b0001_1111, (flags >> 3) & 7, flags & 7)
    }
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
    launch_threads_for_targets_with_inputs(fs, config, zip_files, targets, None)
}

/// Run a batch using an existing directory listing when the caller has one.
/// The listing must contain every entry in `config.lazfolder`.
pub fn launch_threads_for_targets_with_inputs<F: FileSystem + Send + Sync + Clone + 'static>(
    fs: F,
    config: Arc<Config>,
    zip_files: &[String],
    targets: Option<&[&str]>,
    input_paths: Option<&[PathBuf]>,
) -> anyhow::Result<()> {
    let point_budget = if config.batch_point_memory_bytes > 0 {
        anyhow::ensure!(
            vegetation::vegetation_temp_is_reduced(&config)
                && !config.cliffsonly && !config.contoursonly && !fs.keeps_files_in_memory(),
            "batch_point_memory_mib requires a vegetation-only vector batch with reduced temporary output on the local filesystem"
        );
        Some(Arc::new(PointBudget::new(config.batch_point_memory_bytes)))
    } else {
        None
    };
    // TODO: this is hard-coded but should maybe be configurable?
    let padding = TILE_EXTRACTION_PADDING_M;

    // folder where we store temporary extracted files to process later
    let staging_folder = Path::new("temp_staging");

    let timing = Timing::start_now("create_plan");
    let mut plan = crate::plan::Plan::new_from_input_files_with_threads(
        fs.clone(),
        &config.lazfolder,
        &config.batchoutfolder,
        staging_folder,
        padding,
        config.batch_header_threads,
        crate::plan::PlanSelection { input_paths, targets },
    )
    .context("creating plan")?;
    plan.validate_input_headers(config.raster_max_extent)
        .context("checking batch inputs")?;
    drop(timing);

    if plan.files_to_process().is_empty() {
        info!("No files to process, exiting");
        return Ok(());
    }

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

    fs.create_dir_all(staging_folder)
        .context("Could not create staging folder")?;
    let mut planner = plan.take_extract_once_planner();
    let plan = Arc::new(plan);

    // make sure the output directory exists
    fs.create_dir_all(&config.batchoutfolder)
        .context("Could not create output folder")?;

    // we only need to launch maximum as many threads as there are files to process
    let num_threads = config.processes.min(plan.files_to_process().len() as u64) as usize;
    anyhow::ensure!(num_threads > 0, "batch requires at least one processing worker");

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
    drop(rx);

    let mut direct_tiles = 0;
    let mut spilled_tiles = 0;
    let mut spilled_payload_bytes = 0;
    let extraction_result = (|| -> anyhow::Result<()> {
        let mut writers: HashMap<InputFileIndex, PointStage<_>> = HashMap::default();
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
        let mut staged_write_time = HashMap::<InputFileIndex, Duration>::default();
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
                        let extended = reader.header().point_format().is_extended;
                        let transforms = *reader.header().transforms();
                        let scale = [
                            transforms.x.scale,
                            transforms.y.scale,
                            transforms.z.scale,
                        ];
                        let offset = [
                            transforms.x.offset,
                            transforms.y.offset,
                            transforms.z.offset,
                        ];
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
                                let bytes = pd.resize_for(n as usize);
                                let stride = bytes.len() / n as usize;
                                for record in bytes.chunks_exact(stride) {
                                    let (x, y, z) = raw_xyz(record, scale, offset);
                                    let (classification, number_of_returns, return_number) =
                                        raw_returns(record, extended);
                                    decoded.push(XyzRecord {
                                        x,
                                        y,
                                        z: (z + zoff) as f32,
                                        classification,
                                        number_of_returns,
                                        return_number,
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
                                    let open = || fs.create(&to_file.staging_path);
                                    let writer = match writers.entry(*to_i) {
                                        Entry::Occupied(e) => e.into_mut(),
                                        Entry::Vacant(e) => e.insert(PointStage::new(point_budget.as_ref(), open)?),
                                    };
                                    writer.append(&routed_sets[index], &to_file.path, open)?;
                                    if let Some(started) = write_started {
                                        let elapsed = started.elapsed();
                                        write_time += elapsed;
                                        *staged_write_time.entry(*to_i).or_default() += elapsed;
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
                                    let bytes = pd.resize_for(n as usize);
                                    let stride = bytes.len() / n as usize;
                                    for record in bytes.chunks_exact(stride) {
                                        let (x, y, z) = raw_xyz(record, scale, offset);
                                        if (to_self || padded_bounds.contains(x, y))
                                            && (thinfactor == 1.0 || rng.sample(randdist))
                                        {
                                            let z = (z + zoff) as f32;
                                            bounds.add(x, y, z);
                                            let (
                                                classification,
                                                number_of_returns,
                                                return_number,
                                            ) = raw_returns(record, extended);
                                            records.push(crate::io::xyz::XyzRecord {
                                                x,
                                                y,
                                                z,
                                                classification,
                                                number_of_returns,
                                                return_number,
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
                                    let open = || fs.create(&to_file.staging_path);
                                    let writer = match writers.entry(to_i) {
                                        Entry::Occupied(e) => e.into_mut(),
                                        Entry::Vacant(e) => e.insert(PointStage::new(point_budget.as_ref(), open)?),
                                    };

                                    // write all at once
                                    writer.append(&records, &to_file.path, open)?;
                                    if let Some(started) = write_started {
                                        let elapsed = started.elapsed();
                                        write_time += elapsed;
                                        *staged_write_time.entry(to_i).or_default() += elapsed;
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
                        // ExtractOnce reads each sheet once, into every tile that needs it.
                        // The memory filesystem is holding a copy of the disk file; drop that
                        // copy before the next sheet is decoded.
                        drop(reader);
                        release_memory_file(&fs, &laz_p.path)?;
                    }
                    Operation::Process { tile } => {
                        log::trace!("Processing tile {tile:?}");
                        let finalize_started = profile_extract.then(Instant::now);

                        // make sure we close the file for this tile
                        let points = writers.remove(&tile)
                            .with_context(|| format!("Internal error: missing writer for tile {tile:?}"))?
                            .finish().context("Could not finish staged tile")?;
                        let in_memory = points.is_some();
                        let finalize_time = finalize_started.map(|started| started.elapsed());
                        let bounds = bounds_by_tile.remove(&tile).unwrap_or_default();
                        let payload_bytes = bounds.count as u64 * size_of::<XyzRecord>() as u64;
                        if point_budget.is_some() {
                            if in_memory {
                                direct_tiles += 1;
                            } else {
                                spilled_tiles += 1;
                                spilled_payload_bytes += payload_bytes;
                            }
                        }
                        let staging_bytes = (profile_extract && !in_memory)
                            .then(|| fs.file_size(&plan.get_input_file(tile).staging_path))
                            .transpose()?;

                        // finally post output file for processing!
                        // This will block the main thread if the queue is full to provide backpressure.
                        let queue_started = profile_extract.then(Instant::now);
                        if !tx.push_if_connected(PreparedTile {
                            tile,
                            bounds: Some(bounds),
                            points,
                        }) {
                            // Joining the workers below reports the original failure.
                            return Ok(());
                        }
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
                            info!(
                                "[point cloud profile] stage input={:?} points={} payload_bytes={} limit_bytes={} over_limit={} write_us={} finalize_us={} in_memory={}",
                                plan.get_input_file(tile).path,
                                bounds.count,
                                payload_bytes,
                                contours::REUSABLE_POINT_MAX_BYTES,
                                payload_bytes > contours::REUSABLE_POINT_MAX_BYTES,
                                staged_write_time.remove(&tile).unwrap_or_default().as_micros(),
                                finalize_time.unwrap_or_default().as_micros(),
                                in_memory,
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
    if let Some(budget) = point_budget {
        info!(
            "[point handoff] budget_bytes={} peak_reserved_bytes={} direct_tiles={direct_tiles} spilled_tiles={spilled_tiles} spilled_payload_bytes={spilled_payload_bytes}",
            config.batch_point_memory_bytes,
            budget.peak_reserved_bytes(),
        );
    }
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
    crate::io::world::parse_world_file(&text).map_err(|_| {
        anyhow::anyhow!(
            "{} must contain six finite world-file values",
            path.display()
        )
    })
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
        "image dimension {pixels} exceeds the supported range"
    );
    Ok(pixels as u32)
}

/// Points kept from the temporary cloud when the copy stays within the size cap.
/// Later stages then skip another read of `xyztemp.xyz.bin`.
struct ReusedPoints {
    points: Option<Vec<XyzRecord>>,
    max_points: usize,
}

impl ReusedPoints {
    const MAX_POINTS: usize =
        (contours::REUSABLE_POINT_MAX_BYTES / size_of::<XyzRecord>() as u64) as usize;

    fn new() -> Self {
        Self {
            points: Some(Vec::new()),
            max_points: Self::MAX_POINTS,
        }
    }

    fn from_vec(points: Vec<XyzRecord>, max_points: usize) -> Self {
        Self {
            points: Some(points),
            max_points,
        }
    }

    fn reserve(&mut self, count: u64) {
        if count == 0 {
            return;
        }
        let Some(points) = &mut self.points else {
            return;
        };
        let Some(capacity) = contours::reusable_point_capacity(count)
            .filter(|&capacity| capacity <= self.max_points)
        else {
            self.points = None;
            return;
        };
        if points.try_reserve_exact(capacity.saturating_sub(points.len())).is_err() {
            self.points = None;
        }
    }

    /// Keep the record, or report that the cloud no longer fits in memory.
    /// The points stored so far stay available either way.
    fn push(&mut self, record: XyzRecord) -> bool {
        let Some(points) = &mut self.points else {
            return false;
        };
        if points.len() >= self.max_points {
            return false;
        }
        if points.len() == points.capacity() {
            // Bound geometric growth by the reuse limit and spill if allocation
            // fails, retaining the existing points for the file writer.
            let capacity = points
                .len()
                .saturating_mul(2)
                .max(1024)
                .min(self.max_points);
            if points.try_reserve_exact(capacity - points.len()).is_err() {
                return false;
            }
        }
        points.push(record);
        true
    }

    fn points(&self) -> Option<&[XyzRecord]> {
        self.points.as_deref()
    }

    /// Move the retained prefix into the file before writing further records.
    fn spill<W: std::io::Write + std::io::Seek>(
        &mut self,
        open: impl FnOnce() -> std::io::Result<W>,
    ) -> std::io::Result<XyzInternalWriter<W>> {
        let mut writer = XyzInternalWriter::new(open()?);
        if let Some(points) = self.points() {
            writer.write_records(points)?;
        }
        // A partial in-memory cloud must never be returned as the complete cloud.
        self.points = None;
        Ok(writer)
    }

    /// Keep the record, or append it to the temporary cloud once the copy no
    /// longer fits in memory. The points stored so far are written out first.
    fn store<W: std::io::Write + std::io::Seek>(
        &mut self,
        record: XyzRecord,
        writer: &mut Option<XyzInternalWriter<W>>,
        open: impl FnOnce() -> std::io::Result<W>,
    ) -> std::io::Result<()> {
        if !self.push(record) {
            let writer = match writer.as_mut() {
                Some(writer) => writer,
                None => writer.insert(self.spill(open)?),
            };
            writer.write_records(&[record])?;
        }
        Ok(())
    }

    fn into_vec(self) -> Option<Vec<XyzRecord>> {
        self.points.filter(|points| !points.is_empty())
    }
}

/// Read `xyztemp.xyz.bin` once when the cloud fits in the reuse cap.
fn load_reusable_cloud(
    fs: &impl FileSystem,
    path: &Path,
    max_points: usize,
) -> anyhow::Result<Option<Vec<XyzRecord>>> {
    let mut reader = XyzInternalReader::new(fs.open(path)?)
        .map_err(|error| anyhow::anyhow!(error.to_string()))?;
    let Some(capacity) = contours::reusable_point_capacity(reader.record_count())
        .filter(|&capacity| capacity <= max_points)
    else {
        return Ok(None);
    };
    let mut points = Vec::new();
    if points.try_reserve_exact(capacity).is_err() {
        return Ok(None);
    }
    while let Some(chunk) = reader
        .next_chunk()
        .map_err(|error| anyhow::anyhow!(error.to_string()))?
    {
        points.extend_from_slice(chunk);
    }
    if points.is_empty() {
        Ok(None)
    } else {
        Ok(Some(points))
    }
}

/// Drop a file that exists only as a memory-filesystem copy of something already on disk.
fn release_memory_file(fs: &impl FileSystem, path: &Path) -> anyhow::Result<()> {
    if fs.keeps_files_in_memory() && fs.exists(path) {
        fs.remove_file(path)?;
    }
    Ok(())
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
    .with_context(|| format!("processing {}", input_file.display()))
}

/// Convert or reuse the input cloud, retaining a bounded in-memory copy when possible.
/// Directly staged points remain owned by the caller.
fn prepare_tile_points(
    fs: &(impl FileSystem + Sync),
    config: &Config,
    tmpfolder: &Path,
    input_file: &Path,
    extras: &ProcessTileExtras<'_>,
    max_reused_points: usize,
) -> anyhow::Result<(Option<contours::PointBounds>, Option<Vec<XyzRecord>>)> {
    let bounds = extras.bounds;
    let filename = input_file
        .file_name()
        .ok_or_else(|| anyhow::anyhow!("No extension for input file {}", input_file.display()))?
        .to_string_lossy()
        .to_lowercase();

    let target_file = tmpfolder.join("xyztemp.xyz.bin");
    // Single-file conversion already sees every stored point. Recording the
    // bounds here lets the heightmap skip a second read of xyztemp.xyz.bin.
    // When the copy fits, later stages reuse those points and skip that read.
    let mut converted_bounds = None;
    let mut expected_bounds = None;
    let mut reused_points = ReusedPoints {
        max_points: max_reused_points,
        ..ReusedPoints::new()
    };
    // Points kept in memory never need the temporary cloud. The file is opened
    // on the first point that no longer fits.
    let mut cloud_writer: Option<XyzInternalWriter<_>> = None;

    if extras.points.is_some() {
        debug!("Using directly staged points");
    } else if filename.ends_with(".xyz") {
        // if we are here we don't know if the file has at least 6 columns, but we assume that it is in the format
        // x y z classification number_of_returns return_number

        info!("Converting points from .xyz to internal binary format");

        let mut line_number = 0usize;
        read_lines_no_alloc(fs, input_file, |line| {
            line_number += 1;
            if let Some(record) = parse_xyz_line(line, line_number)? {
                if bounds.is_none() {
                    converted_bounds
                        .get_or_insert_with(contours::PointBounds::default)
                        .add(record.x, record.y, record.z);
                }
                reused_points.store(record, &mut cloud_writer, || fs.create(&target_file))?;
            }
            Ok(())
        })
        .with_context(|| format!("reading XYZ input {}", input_file.display()))?;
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
        let header = reader.header();
        let header_bounds = header.bounds();
        let mut header_bounds = Rect::new(
            header_bounds.min.x,
            header_bounds.min.y,
            header_bounds.max.x,
            header_bounds.max.y,
        );
        header_bounds
            .validate(f64::MAX)
            .context("validating LAS header")?;
        header_bounds.minx *= xfactor;
        header_bounds.maxx *= xfactor;
        header_bounds.miny *= yfactor;
        header_bounds.maxy *= yfactor;
        if xfactor < 0.0 {
            std::mem::swap(&mut header_bounds.minx, &mut header_bounds.maxx);
        }
        if yfactor < 0.0 {
            std::mem::swap(&mut header_bounds.miny, &mut header_bounds.maxy);
        }
        header_bounds
            .validate(config.raster_max_extent)
            .context("validating scaled LAS header")?;
        let transforms = header.transforms();
        let quantization = [
            (transforms.x.scale * xfactor).abs(),
            (transforms.y.scale * yfactor).abs(),
        ];
        anyhow::ensure!(
            quantization.iter().all(|step| step.is_finite()),
            "invalid LAS XY coordinate resolution"
        );
        expected_bounds = Some(header_bounds.expected_points(0.0, quantization));
        let header_points = reader.header().number_of_points();
        let expected_points = if thinfactor < 1.0 {
            ((header_points as f64) * thinfactor).ceil() as u64
        } else {
            header_points
        };
        reused_points.reserve(expected_points);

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
                    records.push(record);
                }
            }

            for &record in &records {
                if bounds.is_none() {
                    converted_bounds
                        .get_or_insert_with(contours::PointBounds::default)
                        .add(record.x, record.y, record.z);
                }
                reused_points
                    .store(record, &mut cloud_writer, || fs.create(&target_file))
                    .map_err(|error| anyhow::anyhow!(error.to_string()))?;
            }
        }
    } else if filename.ends_with(".xyz.bin") {
        if extras.prepared_in_place {
            anyhow::ensure!(input_file == target_file, "prepared input path mismatch");
            debug!("Using prepared input file in place");
        } else if input_file != target_file {
            info!("Copying input file");
            fs.copy(input_file, &target_file)?;
        }
        if let Some(points) = load_reusable_cloud(fs, &target_file, max_reused_points)? {
            if bounds.is_none() {
                let mut scanned = contours::PointBounds::default();
                for record in &points {
                    scanned.add(record.x, record.y, record.z);
                }
                converted_bounds = Some(scanned);
            }
            reused_points = ReusedPoints::from_vec(points, max_reused_points);
        }
    } else {
        return Err(anyhow::anyhow!(
            "Unsupported input file: {}",
            input_file.display()
        ));
    }
    if let Some(mut writer) = cloud_writer {
        writer.finish()?;
    }

    // The original sheet is not read again. A prepared cloud is the target file itself.
    if input_file != target_file {
        release_memory_file(fs, input_file)?;
    }

    info!("Done");

    let point_bounds = bounds.or(converted_bounds);
    if let (Some(actual), Some(expected)) = (point_bounds, expected_bounds) {
        actual.validate_expected(&expected, config, input_file)?;
    }
    Ok((point_bounds, reused_points.into_vec()))
}

/// Generate the final contours, using the knoll-adjusted grid when enabled.
fn generate_contours(
    fs: &(impl FileSystem + Sync),
    config: &Config,
    tmpfolder: &Path,
    heightmap: crate::io::heightmap::HeightMap,
    timing: &mut Timing,
) -> anyhow::Result<()> {
    let halfinterval = config.contour_interval / 2.0 * config.scalefactor;
    info!("Contour generation part 1");
    timing.start_section("contour generation part 1");
    if !config.skipknolldetection {
        // Smooth and raise knolls in the grid we already have, then contour that result.
        let xyz_knolls = knolls::xyzknolls_with_heightmap(fs, config, tmpfolder, Some(heightmap))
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
            &heightmap,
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
    knolls::dotknolls(fs, config, tmpfolder).map_err(|error| anyhow::anyhow!(error.to_string()))?;
    Ok(())
}

/// Write the selected output format or remove reduced temporary files.
fn finish_tile_output(
    fs: &(impl FileSystem + Sync),
    config: &Config,
    thread: &String,
    tmpfolder: &Path,
    skip_rendering: bool,
    cloud: Option<&[XyzRecord]>,
    timing: &mut Timing,
) -> anyhow::Result<()> {
    let &Config {
        pnorthlinesangle,
        pnorthlineswidth,
        vegeonly,
        cliffsonly,
        contoursonly,
        ..
    } = config;
    if vegetation::vegetation_temp_is_reduced(config) {
        timing.start_section("temporary file cleanup");
        let cloud_file = tmpfolder.join("xyztemp.xyz.bin");
        if fs.exists(&cloud_file) {
            fs.remove_file(cloud_file)?;
        }
        let heightmap = tmpfolder.join("xyz2.hmap");
        if fs.exists(&heightmap) {
            fs.remove_file(heightmap)?;
        }
    } else if config.vector_output && !vegeonly && !contoursonly && !cliffsonly {
        info!("Vector output");
        // the formlines come from draw_curves, also without an image
        timing.start_section("formlines");
        let mut img = RgbaImage::from_pixel(1, 1, TRANSPARENT_BLACK_RGBA);
        render::draw_curves(fs, config, &mut img, tmpfolder, false, false)
            .map_err(|error| anyhow::anyhow!(error.to_string()))?;
        timing.start_section("water cells");
        vegetation::watercells_from(fs, config, tmpfolder, cloud)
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
    Ok(())
}

/// Produce outputs that share the unmodified ground grid. Heightmap writes run
/// alongside generation and are joined before the grid can be consumed.
fn generate_ground_outputs(
    fs: &(impl FileSystem + Sync),
    config: &Config,
    tmpfolder: &Path,
    heightmap: &crate::io::heightmap::HeightMap,
    staged_points: Option<PointRecords<'_>>,
    cloud: Option<&[XyzRecord]>,
    timing: &mut Timing,
) -> anyhow::Result<()> {
    let &Config {
        scalefactor,
        vegeonly,
        cliffsonly,
        contoursonly,
        ..
    } = config;
    // Later stages read the grid in memory. The file is for cliffs, or for a temp
    // directory that actually keeps it.
    let save_heightmap = if vegeonly && config.vector_output {
        !vegetation::vegetation_temp_is_reduced(config)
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
                heightmap
                    .to_file(fs, &primary_path)
                    .map_err(|error| anyhow::anyhow!(error.to_string()))
            })
        });
        let secondary_save = (save_heightmap && !vegeonly).then(|| {
            scope.spawn(|| {
                heightmap
                    .to_file(fs, &secondary_path)
                    .map_err(|error| anyhow::anyhow!(error.to_string()))
            })
        });

        if !(vegeonly || cliffsonly) {
            contours::heightmap2contours(
                fs,
                tmpfolder,
                scalefactor * 0.3,
                heightmap,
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
                    heightmap,
                    "basemap.dxf.bin", // generate dxf contours
                    config.output_dxf,
                )
                .map_err(|error| anyhow::anyhow!(error.to_string()))?;
            }
            if !config.skipknolldetection {
                info!("Knoll detection part 2");
                timing.start_section("knoll detection part 2");
                knolls::knolldetector_with_heightmap(fs, config, tmpfolder, Some(heightmap))?;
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
                    Some(heightmap),
                    staged_points.or_else(|| cloud.map(PointRecords::Slice)),
                )
            } else {
                vegetation::makevege_reusing_points(fs, config, tmpfolder, Some(heightmap), cloud)
            };
            make_vegetation.map_err(|error| anyhow::anyhow!("{error:#}"))?;
        }

        if let Some(save) = primary_save {
            save.join().expect("heightmap write panicked")?;
        }
        if let Some(save) = secondary_save {
            save.join().expect("heightmap write panicked")?;
        }
        Ok(())
    })?;
    Ok(())
}

fn process_tile_inner(
    fs: &(impl FileSystem + Sync),
    config: &Config,
    thread: &String,
    tmpfolder: &Path,
    input_file: &Path,
    skip_rendering: bool,
    extras: ProcessTileExtras<'_>,
) -> anyhow::Result<()> {
    let staged_points = extras.points;
    let mut timing = Timing::start_now("process_tile");
    fs.create_dir_all(tmpfolder)?;

    timing.start_section("preparing input file");
    info!("Preparing input file");

    let target_file = tmpfolder.join("xyztemp.xyz.bin");
    let (point_bounds, retained) = prepare_tile_points(
        fs,
        config,
        tmpfolder,
        input_file,
        &extras,
        ReusedPoints::MAX_POINTS,
    )?;

    let &Config {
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

    let cloud = staged_points.or_else(|| retained.as_deref().map(PointRecords::Slice));
    // Vegetation reads this copy when the points fit in memory. A reduced
    // vegetation run deletes the file afterwards, so it does not have to sit
    // beside the point vec through heightmap and vegetation generation.
    if vegetation::vegetation_temp_is_reduced(config) && cloud.is_some() && fs.exists(&target_file)
    {
        fs.remove_file(&target_file)?;
    }
    let xyz_03 = if let Some(points) = cloud {
        debug!(
            "Building ground heightmap from {} converted points",
            points.len()
        );
        contours::heightmap_from_points(config, points, point_bounds)?
    } else {
        contours::xyz2heightmap_with_bounds(
            fs,
            config,
            tmpfolder,
            "xyztemp.xyz.bin", //point cloud in
            point_bounds,
        )?
    };
    // Contours do not read the cloud again. Drop it before that work.
    let retained = if contoursonly { None } else { retained };
    let cloud = retained.as_deref();
    generate_ground_outputs(
        fs,
        config,
        tmpfolder,
        &xyz_03,
        staged_points,
        cloud,
        &mut timing,
    )?;
    if !vegeonly && !cliffsonly {
        generate_contours(fs, config, tmpfolder, xyz_03, &mut timing)?;
    }

    if !cliffsonly && !contoursonly && !vegeonly {
        info!("Vegetation generation");
        timing.start_section("vegetation generation");
        vegetation::makevege_reusing_points(fs, config, tmpfolder, None, cloud)
            .map_err(|error| anyhow::anyhow!("{error:#}"))?;
    }

    if !vegeonly && !contoursonly {
        info!("Cliff generation");
        timing.start_section("cliff generation");
        cliffs::makecliffs_with_points(fs, config, tmpfolder, cloud)
            .map_err(|error| anyhow::anyhow!(error.to_string()))?;
    }
    if !vegeonly && !contoursonly && !cliffsonly && config.detectbuildings {
        info!("Detecting buildings");
        timing.start_section("detecting buildings");
        blocks::blocks_with_points(fs, tmpfolder, cloud)
            .map_err(|error| anyhow::anyhow!(error.to_string()))?;
    }
    finish_tile_output(
        fs,
        config,
        thread,
        tmpfolder,
        skip_rendering,
        cloud,
        &mut timing,
    )?;
    info!("All done!");
    Ok(())
}

fn write_world_file(fs: &impl FileSystem, path: &Path, values: [f64; 6]) -> anyhow::Result<()> {
    let mut file = fs.create(path)?;
    write!(
        file,
        "{}\r\n{}\r\n{}\r\n{}\r\n{}\r\n{}\r\n",
        values[0], values[1], values[2], values[3], values[4], values[5]
    )?;
    Ok(())
}

/// Read a world file, write it with the tile origin, and return the pixel shift.
fn shift_world_file(
    fs: &impl FileSystem,
    source: &Path,
    dest: &Path,
    minx: f64,
    maxy: f64,
) -> anyhow::Result<(f64, f64)> {
    let [scale_x, shear_y, shear_x, scale_y, origin_x, origin_y] = read_world_file(fs, source)?;
    let dx = minx - origin_x;
    let dy = -maxy + origin_y;
    write_world_file(
        fs,
        dest,
        [
            scale_x,
            shear_y,
            shear_x,
            scale_y,
            minx + scale_x / 2.0,
            maxy - scale_x / 2.0,
        ],
    )?;
    Ok((dx, dy))
}

fn write_cropped_png<P>(
    fs: &impl FileSystem,
    config: &Config,
    source: &ImageBuffer<P, Vec<u8>>,
    dest: &Path,
    size: (u32, u32),
    at: (i64, i64),
    background: P,
) -> anyhow::Result<()>
where
    P: Pixel<Subpixel = u8> + image::PixelWithColorType,
{
    RasterSize {
        width: size.0 as usize,
        height: size.1 as usize,
    }
    .validate(config, "batch crop", P::CHANNEL_COUNT.into())
    .with_context(|| format!("allocating crop for {}", dest.display()))?;
    let mut canvas = ImageBuffer::from_pixel(size.0, size.1, background);
    image::imageops::overlay(&mut canvas, source, at.0, at.1);
    canvas.write_to(&mut fs.create(dest)?, image::ImageFormat::Png)?;
    Ok(())
}

fn crop_lines_if_present(
    fs: &impl FileSystem,
    source: &Path,
    dest: &Path,
    output_dxf: bool,
    bounds: [f64; 4],
) -> anyhow::Result<()> {
    if fs.exists(source) {
        let [minx, miny, maxx, maxy] = bounds;
        crop::polylinebindxfcrop(fs, source, dest, output_dxf, minx, miny, maxx, maxy)
            .map_err(|error| anyhow::anyhow!(error.to_string()))?;
    }
    Ok(())
}

fn crop_points_if_present(
    fs: &impl FileSystem,
    source: &Path,
    dest: &Path,
    output_dxf: bool,
    bounds: [f64; 4],
) -> anyhow::Result<()> {
    if fs.exists(source) {
        let [minx, miny, maxx, maxy] = bounds;
        crop::pointbindxfcrop(fs, source, dest, output_dxf, minx, miny, maxx, maxy)
            .map_err(|error| anyhow::anyhow!(error.to_string()))?;
    }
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
    let profile_extract = std::env::var_os("PULLAUTA_PROFILE_EXTRACT").is_some();
    // Keep draining the queue after a failed tile so the producer cannot block
    // forever when all workers have encountered an error.
    loop {
        let wait_started = profile_extract.then(Instant::now);
        let Some(prepared) = rx.pop() else {
            break;
        };
        let input_wait = wait_started.map(|started| started.elapsed());
        let prepared = prepared.into();
        let laz_path = prepared.tile;
        let file_to_process = plan.get_input_file(laz_path);
        let infile = file_to_process.path.as_path();
        let discard_staging = || {
            let path = &file_to_process.staging_path;
            if prepared.points.is_none()
                && fs.exists(path)
                && let Err(error) = fs.remove_file(path)
            {
                log::warn!("could not remove staging file {}: {error}", path.display());
            }
        };
        if worker_error.is_some() {
            discard_staging();
            continue;
        }
        let tile_name = format!("{laz_path:?}");
        let tile_result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            (|| -> anyhow::Result<()> {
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

                if let Some(bounds) = prepared.bounds {
                    let expected = file_to_process.header.bounds.expected_points(
                        TILE_EXTRACTION_PADDING_M,
                        file_to_process.header.xy_quantization,
                    );
                    bounds.validate_expected(&expected, conf, infile)?;
                }

                // Use header-derived dimensions to reject impossible crops before writing outputs.
                if !contoursonly && !cliffsonly {
                    let width = maxx - minx;
                    let height = maxy - miny;
                    if savetempfiles || (!vegeonly && (!conf.vector_output || has_zip)) {
                        let size = RasterSize {
                            width: crop_canvas_dimension(width, scalefactor)? as usize,
                            height: crop_canvas_dimension(height, scalefactor)? as usize,
                        };
                        size.validate(conf, "batch map or undergrowth crop", if savetempfiles { 4 } else { 3 })
                            .with_context(|| format!("header extent {width} x {height}, rendering scale factor {scalefactor}"))?;
                    }
                    if savetempfiles {
                        let size = RasterSize {
                            width: checked_image_dimension(width + GRID_PIXEL_SIZE_M)? as usize,
                            height: checked_image_dimension(height + GRID_PIXEL_SIZE_M)? as usize,
                        };
                        size.validate(conf, "batch vegetation crop", 3)
                            .with_context(|| format!("header extent {width} x {height}, grid spacing {GRID_PIXEL_SIZE_M}"))?;
                    }
                }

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
                if prepared.points.is_none() {
                    fs.rename(&file_to_process.staging_path, &tmp_filename)?;
                }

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
                let process = || {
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
                            points: prepared.points.as_ref().map(StagedPoints::records),
                        },
                    )
                };
                if let Some(input_wait) = input_wait {
                    let (result, reads) = crate::io::xyz::profile_xyz_reads(process);
                    result?;
                    info!(
                        "[point cloud profile] worker input={infile:?} worker={thread} input_wait_us={} read_bytes={} read_us={}",
                        input_wait.as_micros(),
                        reads.bytes,
                        reads.elapsed.as_micros(),
                    );
                } else {
                    process()?;
                }

                if has_zip && !vegeonly && !cliffsonly && !contoursonly {
                    process_zip(fs, conf, thread, &tmpfolder, &[], true)?;
                }

                // Full-map rendering is the only producer of pullautus*.png.
                if !vegeonly {
                    let world = PathBuf::from(format!("pullautus{thread}.pgw"));
                    if fs.exists(&world) {
                        let (dx, dy) = shift_world_file(fs, &world, &world, minx, maxy)?;
                        let deprived = PathBuf::from(format!("pullautus_depr{thread}.pgw"));
                        fs.copy(&world, &deprived)?;
                        let width = crop_canvas_dimension(maxx - minx, scalefactor)?;
                        let height = crop_canvas_dimension(maxy - miny, scalefactor)?;
                        let x = (-dx * PX_PER_M / scalefactor) as i64;
                        let y = (-dy * PX_PER_M / scalefactor) as i64;
                        for name in [
                            format!("pullautus{thread}.png"),
                            format!("pullautus_depr{thread}.png"),
                        ] {
                            let image = fs.read_image_png(&name)?.to_rgb8();
                            write_cropped_png(
                                fs,
                                conf,
                                &image,
                                Path::new(&name),
                                (width, height),
                                (x, y),
                                WHITE_RGB,
                            )?;
                        }
                        fs.copy(format!("pullautus{thread}.png"), outfile)?;
                        fs.copy(&world, format!("{batchoutfolder}/{laz}.pgw"))?;
                        fs.copy(
                            format!("pullautus_depr{thread}.png"),
                            format!("{batchoutfolder}/{laz}_depr.png"),
                        )?;
                        fs.copy(&deprived, format!("{batchoutfolder}/{laz}_depr.pgw"))?;
                    }
                }

                if savetempfiles {
                    if !contoursonly && !cliffsonly {
                        let (dx, dy) = shift_world_file(
                            fs,
                            Path::new(&format!("temp{thread}/undergrowth.pgw")),
                            Path::new(&format!("{batchoutfolder}/{laz}_undergrowth.pgw")),
                            minx,
                            maxy,
                        )?;
                        let undergrowth = fs
                            .read_image_png(format!("temp{thread}/undergrowth.png"))?
                            .to_rgba8();
                        write_cropped_png(
                            fs,
                            conf,
                            &undergrowth,
                            Path::new(&format!("{batchoutfolder}/{laz}_undergrowth.png")),
                            (
                                crop_canvas_dimension(maxx - minx, scalefactor)?,
                                crop_canvas_dimension(maxy - miny, scalefactor)?,
                            ),
                            (
                                (-dx * PX_PER_M / scalefactor) as i64,
                                (-dy * PX_PER_M / scalefactor) as i64,
                            ),
                            TRANSPARENT_WHITE_RGBA,
                        )?;

                        let vegetation = fs
                            .read_image_png(format!("temp{thread}/vegetation.png"))?
                            .to_rgb8();
                        let width = checked_image_dimension(maxx - minx + GRID_PIXEL_SIZE_M)?;
                        let height = checked_image_dimension(maxy - miny + GRID_PIXEL_SIZE_M)?;
                        write_cropped_png(
                            fs,
                            conf,
                            &vegetation,
                            Path::new(&format!("{batchoutfolder}/{laz}_vege.png")),
                            (width, height),
                            (-dx as i64, -dy as i64),
                            WHITE_RGB,
                        )?;
                        let vege_world = format!("{batchoutfolder}/{laz}_vege.pgw");
                        crate::io::world::write_metre_world_file(
                            fs,
                            &vege_world,
                            minx + GRID_PIXEL_SIZE_M / 2.0,
                            maxy - GRID_PIXEL_SIZE_M / 2.0,
                        )?;

                        if vege_bitmode {
                            for (source, dest) in [
                                (
                                    format!("temp{thread}/vegetation_bit.png"),
                                    format!("{batchoutfolder}/{laz}_vege_bit.png"),
                                ),
                                (
                                    format!("temp{thread}/undergrowth_bit.png"),
                                    format!("{batchoutfolder}/{laz}_undergrowth_bit.png"),
                                ),
                            ] {
                                let image = fs.read_image_png(&source)?.to_luma8();
                                write_cropped_png(
                                    fs,
                                    conf,
                                    &image,
                                    Path::new(&dest),
                                    (width, height),
                                    (-dx as i64, -dy as i64),
                                    BLACK_LUMA,
                                )?;
                            }
                            for name in ["vege_bit.pgw", "undergrowth_bit.pgw"] {
                                fs.copy(&vege_world, format!("{batchoutfolder}/{laz}_{name}"))?;
                            }
                        }
                    }

                    if !vegeonly {
                        let bounds = [minx, miny, maxx, maxy];
                        crop_lines_if_present(
                            fs,
                            Path::new(&format!("temp{thread}/out2.dxf.bin")),
                            Path::new(&format!("{batchoutfolder}/{laz}_contours.dxf.bin")),
                            conf.output_dxf,
                            bounds,
                        )?;
                        for name in ["c2g", "c3g", "contours03", "detected", "formlines"] {
                            crop_lines_if_present(
                                fs,
                                Path::new(&format!("temp{thread}/{name}.dxf.bin")),
                                Path::new(&format!("{batchoutfolder}/{laz}_{name}.dxf.bin")),
                                conf.output_dxf,
                                bounds,
                            )?;
                        }
                        crop_points_if_present(
                            fs,
                            Path::new(&format!("temp{thread}/dotknolls.dxf.bin")),
                            Path::new(&format!("{batchoutfolder}/{laz}_dotknolls.dxf.bin")),
                            conf.output_dxf,
                            bounds,
                        )?;
                    }
                }

                if !vegeonly {
                    crop_lines_if_present(
                        fs,
                        Path::new(&format!("temp{thread}/basemap.dxf.bin")),
                        Path::new(&format!("{batchoutfolder}/{laz}_basemap.dxf.bin")),
                        conf.output_dxf,
                        [minx, miny, maxx, maxy],
                    )?;
                }
                if savetempfolders {
                    let saved = PathBuf::from(format!("temp_{laz}_dir"));
                    fs.create_dir_all(&saved)?;
                    let temp = PathBuf::from(format!("temp{thread}"));
                    if vegeonly && conf.vector_output {
                        for name in vegetation::VEGETATION_RUN_FILES {
                            let path = temp.join(name);
                            if fs.exists(&path) {
                                fs.copy(&path, saved.join(name))?;
                            }
                        }
                    } else {
                        for path in fs.list(&temp)? {
                            if !fs.exists(&path) {
                                continue;
                            }
                            let Some(filename) = path.file_name() else {
                                continue;
                            };
                            fs.copy(&path, saved.join(filename))?;
                        }
                    }
                }
                Ok(())
            })()
        }));
        match tile_result {
            Ok(Ok(())) => {}
            Ok(Err(error)) => {
                discard_staging();
                let error = error.context(format!("processing {}", infile.display()));
                log::error!("{error:#}");
                worker_error = Some(error);
            }
            Err(_) => {
                discard_staging();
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
    use super::{
        checked_image_dimension, parse_xyz_line, process_tile, raw_returns, raw_xyz,
        read_world_file,
    };
    use crate::io::fs::{FileSystem, memory::MemoryFileSystem};
    use crate::io::xyz::XyzRecord;
    use std::io::Write;
    use std::path::Path;

    #[test]
    fn raw_records_match_the_point_data_columns() {
        let scale = [0.01, 0.01, 0.01];
        let offset = [1000.0, 2000.0, -50.0];
        let xyz = |x: i32, y: i32, z: i32| {
            [x.to_le_bytes(), y.to_le_bytes(), z.to_le_bytes()].concat()
        };
        let mut legacy = xyz(-250, 4000, 1234);
        legacy.extend_from_slice(&[0, 0, (2 << 3) | 1, 0b1010_0011]);
        let (x, y, z) = raw_xyz(&legacy, scale, offset);
        assert_eq!((x, y, z), (997.5, 2040.0, -37.66), "got {x}, {y}, {z}");
        assert_eq!(raw_returns(&legacy, false), (3, 2, 1));

        let mut extended = xyz(0, 0, 0);
        extended.extend_from_slice(&[0, 0, (9 << 4) | 7, 0, 19]);
        assert_eq!(raw_returns(&extended, true), (19, 9, 7));
    }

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
    fn spilling_a_cloud_never_returns_the_retained_prefix() {
        use super::ReusedPoints;
        use crate::io::xyz::XyzInternalReader;
        use std::io::Cursor;

        let records: Vec<_> = (0..4)
            .map(|x| XyzRecord {
                x: f64::from(x),
                ..Default::default()
            })
            .collect();
        let mut retained = ReusedPoints {
            max_points: 2,
            ..ReusedPoints::new()
        };
        let mut writer = None;
        retained
            .store(records[0], &mut writer, || unreachable!())
            .unwrap();
        retained
            .store(records[1], &mut writer, || unreachable!())
            .unwrap();
        assert!(writer.is_none());
        retained
            .store(records[2], &mut writer, || Ok(Cursor::new(Vec::new())))
            .unwrap();
        retained
            .store(records[3], &mut writer, || unreachable!())
            .unwrap();
        assert!(retained.into_vec().is_none());

        let bytes = writer.as_mut().unwrap().finish().unwrap().into_inner();
        let mut reader = XyzInternalReader::new(Cursor::new(bytes)).unwrap();
        assert_eq!(reader.next_chunk().unwrap().unwrap(), records);
        assert!(reader.next_chunk().unwrap().is_none());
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
    fn vegetation_memory_run_drops_the_source_and_keeps_a_saved_cloud() {
        use crate::config::Config;

        let mut config = Config::load_or_create_default().unwrap();
        config.vegeonly = true;
        config.vector_output = true;
        config.savetempfiles = true;
        config.vegethin = 1;
        let fs = MemoryFileSystem::new();
        let input = Path::new("input.xyz");
        let mut source = fs.create(input).unwrap();
        source
            .write_all(b"0 0 0.5 2 1 1\n0.1 0.1 1.5 9 1 1\n3 3 0.5 1 1 1\n")
            .unwrap();
        drop(source);

        process_tile(&fs, &config, &String::new(), Path::new("temp"), input, true).unwrap();

        assert!(!fs.exists(input));
        // The three points fit in memory, so nothing is written even when temp files are kept.
        assert!(!fs.exists(Path::new("temp/xyztemp.xyz.bin")));
        assert!(fs.exists(Path::new("temp/vegetation.png")));

        config.savetempfiles = false;
        let mut source = fs.create(input).unwrap();
        source
            .write_all(b"0 0 0.5 2 1 1\n0.1 0.1 1.5 9 1 1\n3 3 0.5 1 1 1\n")
            .unwrap();
        drop(source);
        process_tile(&fs, &config, &String::new(), Path::new("temp"), input, true).unwrap();
        assert!(!fs.exists(input));
        assert!(!fs.exists(Path::new("temp/xyztemp.xyz.bin")));
        assert!(fs.exists(Path::new("temp/vegetation.png")));
        assert!(fs.exists(Path::new("temp/water.txt")));
    }

    #[test]
    fn cloud_preparation_spills_only_after_the_reuse_limit() {
        use crate::io::xyz::XyzInternalReader;
        use std::path::Path;

        let config = crate::config::Config::load_or_create_default().unwrap();
        for count in [2, 3] {
            let fs = MemoryFileSystem::new();
            let input = Path::new("sheet.xyz");
            let mut source = fs.create(input).unwrap();
            for i in 0..count {
                writeln!(source, "{i} 0 1.5 2 1 1").unwrap();
            }
            drop(source);
            let temp = Path::new("temp");
            fs.create_dir_all(temp).unwrap();
            let (bounds, retained) = super::prepare_tile_points(
                &fs,
                &config,
                temp,
                input,
                &super::ProcessTileExtras::default(),
                2,
            )
            .unwrap();
            assert!(bounds.is_some());
            let cloud = temp.join("xyztemp.xyz.bin");
            if count == 2 {
                assert_eq!(retained.unwrap().len(), 2);
                assert!(!fs.exists(&cloud));
            } else {
                assert!(retained.is_none());
                let mut reader = XyzInternalReader::new(fs.open(&cloud).unwrap()).unwrap();
                let mut records = Vec::new();
                while let Some(chunk) = reader.next_chunk().unwrap() {
                    records.extend_from_slice(chunk);
                }
                assert_eq!(records.len(), 3);
                assert_eq!(
                    records.iter().map(|r| r.x).collect::<Vec<_>>(),
                    vec![0.0, 1.0, 2.0]
                );
            }
        }
    }

    #[test]
    fn binary_cloud_reuse_respects_the_limit() {
        use crate::io::xyz::XyzInternalWriter;
        use std::path::Path;

        let config = crate::config::Config::load_or_create_default().unwrap();
        for (count, in_place) in [(2, false), (3, false), (2, true)] {
            let fs = MemoryFileSystem::new();
            fs.create_dir_all(Path::new("temp")).unwrap();
            let input = if in_place {
                Path::new("temp/xyztemp.xyz.bin")
            } else {
                Path::new("sheet.xyz.bin")
            };
            let mut writer = XyzInternalWriter::new(fs.create(input).unwrap());
            writer
                .write_records(&vec![XyzRecord::default(); count])
                .unwrap();
            writer.finish().unwrap();
            let (_, retained) = super::prepare_tile_points(
                &fs,
                &config,
                Path::new("temp"),
                input,
                &super::ProcessTileExtras::default(),
                2,
            )
            .unwrap();
            assert_eq!(retained.as_ref().map(Vec::len), (count == 2).then_some(2));
            assert!(fs.exists(Path::new("temp/xyztemp.xyz.bin")));
        }
    }

    #[test]
    #[ignore = "512 MiB point cloud stress test; run with --ignored"]
    fn a_cloud_within_the_reuse_limit_is_never_written_out() {
        use crate::config::Config;
        use crate::contours::REUSABLE_POINT_MAX_BYTES;
        use crate::io::xyz::{XyzInternalReader, XyzRecord};

        let within = (REUSABLE_POINT_MAX_BYTES / size_of::<XyzRecord>() as u64) as usize;
        let points: Vec<u8> = (0..within)
            .flat_map(|i| {
                format!(
                    "{} {} 1.5 2 1 1\n",
                    (i % 1000) as f64 * 0.1,
                    (i / 1000) as f64 * 0.1
                )
                .into_bytes()
            })
            .collect();
        let mut config = Config::load_or_create_default().unwrap();
        config.vegeonly = true;
        config.vector_output = true;
        config.savetempfiles = true;
        let fs = MemoryFileSystem::new();
        let input = Path::new("sheet.xyz");
        fs.create(input).unwrap().write_all(&points).unwrap();

        process_tile(&fs, &config, &String::new(), Path::new("temp"), input, true).unwrap();

        assert!(
            !fs.exists(Path::new("temp/xyztemp.xyz.bin")),
            "a cloud that fits in memory needs no temporary file"
        );

        let over: Vec<u8> = (0..=within)
            .flat_map(|i| {
                format!(
                    "{} {} 1.5 2 1 1\n",
                    (i % 1000) as f64 * 0.1,
                    (i / 1000) as f64 * 0.1
                )
                .into_bytes()
            })
            .collect();
        fs.create(input).unwrap().write_all(&over).unwrap();
        process_tile(&fs, &config, &String::new(), Path::new("temp"), input, true).unwrap();

        let mut reader =
            XyzInternalReader::new(fs.open(Path::new("temp/xyztemp.xyz.bin")).unwrap()).unwrap();
        let mut count = 0usize;
        let mut previous = f64::MIN;
        while let Some(chunk) = reader.next_chunk().unwrap() {
            for XyzRecord { y, .. } in chunk {
                assert!(
                    *y + 1e-9 >= previous,
                    "spilled points must keep their input order"
                );
                previous = *y;
                count += 1;
            }
        }
        assert_eq!(count, within + 1);
    }

    #[test]
    fn image_dimension_check_rejects_invalid_values() {
        assert_eq!(checked_image_dimension(10.9).unwrap(), 10);
        for invalid in [0.0, -1.0, f64::NAN, f64::INFINITY, u32::MAX as f64 + 1.0] {
            assert!(checked_image_dimension(invalid).is_err());
        }
    }
}
