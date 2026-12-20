use anyhow::Context;
use image::{DynamicImage, GrayAlphaImage, GrayImage, Luma, LumaA};
use imageproc::drawing::{draw_filled_circle_mut, draw_filled_rect_mut, draw_line_segment_mut};
use imageproc::filter::median_filter;
use imageproc::rect::Rect;
use log::info;
use rayon::prelude::*;
use rustc_hash::FxHashMap;
use std::error::Error;
use std::f32::consts::SQRT_2;
use std::io::Write;
use std::path::Path;

use crate::config::{Config, Zone};
use crate::constants::{PX_PER_M, RATIO_EPSILON};
use crate::io::fs::FileSystem;
use crate::io::heightmap::HeightMap;
use crate::io::xyz::{PointRecords, XyzInternalReader, XyzRecord};
use crate::palette::{Palette, PaletteColorEnum, PalettedImage};
use crate::plan::Rect as WorldRect;
use crate::raster_limits::RasterSize;
use crate::vec2d::Vec2D;

/// Writes `water.txt`: for the 3 m cells that contain points of the water class, one line `x y water total` (cell indices counted
/// from the top-left corner of `vegetation.pgw`, the number of water points and of all points in the cell). The vector tiles use it to
/// leave water out of the vegetation (pullautin shows water as open land).
pub fn watercells(
    fs: &impl FileSystem,
    config: &Config,
    tmpfolder: &Path,
) -> Result<(), Box<dyn Error>> {
    watercells_from(fs, config, tmpfolder, None)
}

pub(crate) fn watercells_from(
    fs: &impl FileSystem,
    config: &Config,
    tmpfolder: &Path,
    points: Option<&[XyzRecord]>,
) -> Result<(), Box<dyn Error>> {
    let (x0, y0) = vegetation_corner(fs, tmpfolder)?;
    let (columns, rows) = water_grid_from_png(fs, tmpfolder);
    let mut counts = WaterCounts::new(WaterCounts::dense_grid(columns, rows));
    visit_points(fs, &tmpfolder.join("xyztemp.xyz.bin"), points.map(PointRecords::Slice), |record| {
        let (x, y) = water_cell(record.x, record.y, x0, y0);
        counts.add(x, y, record.classification == config.water_class);
    })?;
    write_water_cells(fs, tmpfolder, counts.into_wet_cells())?;
    Ok(())
}

fn vegetation_corner(fs: &impl FileSystem, tmpfolder: &Path) -> Result<(f64, f64), Box<dyn Error>> {
    let text = fs.read_to_string(tmpfolder.join("vegetation.pgw"))?;
    let origin = crate::io::world::one_metre_origin(crate::io::world::parse_world_file(&text)?)?;
    Ok(origin)
}

/// 3 m cells across the vegetation image. A missing image still counts, into the overflow map.
fn water_grid_from_png(fs: &impl FileSystem, tmpfolder: &Path) -> (usize, usize) {
    let Ok(file) = fs.open(tmpfolder.join("vegetation.png")) else {
        return (0, 0);
    };
    let mut reader = image::ImageReader::new(file);
    reader.set_format(image::ImageFormat::Png);
    reader.no_limits();
    match reader.into_dimensions() {
        Ok((width, height)) => (width.div_ceil(3) as usize, height.div_ceil(3) as usize),
        Err(_) => (0, 0),
    }
}

fn water_cell(x: f64, y: f64, origin_x: f64, origin_y: f64) -> (i64, i64) {
    const CELL_M: f64 = 3.0;
    (
        ((x - origin_x) / CELL_M) as i64,
        ((origin_y - y) / CELL_M) as i64,
    )
}

fn write_water_cells(
    fs: &impl FileSystem,
    tmpfolder: &Path,
    mut cells: Vec<((i64, i64), (u32, u32))>,
) -> std::io::Result<()> {
    cells.sort_unstable_by_key(|(cell, _)| *cell);
    let mut out = std::io::BufWriter::new(fs.create(tmpfolder.join("water.txt"))?);
    for ((cx, cy), (water, total)) in cells {
        writeln!(out, "{cx} {cy} {water} {total}")?;
    }
    out.flush()?;
    Ok(())
}

fn write_vegetation_pgw(
    fs: &impl FileSystem,
    tmpfolder: &Path,
    xmin: f64,
    ymax: f64,
) -> std::io::Result<()> {
    crate::io::world::write_metre_world_file(fs, tmpfolder.join("vegetation.pgw"), xmin, ymax)
}

/// Files a vegetation-only vector run keeps in each saved temp folder.
pub(crate) const VEGETATION_RUN_FILES: &[&str] = &[
    "vegetation.png",
    "vegetation.pgw",
    "water.txt",
    "scan_year.txt",
];

/// The temp directory only needs the vegetation run files.
///
/// `savetempfiles` without a batch folder copy still leaves the other layers in
/// `temp`, so a single file can be inspected or processed again.
pub(crate) fn vegetation_temp_is_reduced(config: &Config) -> bool {
    config.vegeonly
        && config.vector_output
        && (!config.savetempfiles || (config.batch && config.savetempfolders))
}

/// Run `side` while `main` runs on this thread. The browser build has no threads, so it runs `side` first.
fn beside<T: Send, U>(side: impl FnOnce() -> T + Send, main: impl FnOnce() -> U) -> (T, U) {
    #[cfg(not(target_family = "wasm"))]
    {
        std::thread::scope(|scope| {
            let side = scope.spawn(side);
            let main = main();
            (side.join().expect("vegetation worker panicked"), main)
        })
    }
    #[cfg(target_family = "wasm")]
    {
        let side = side();
        (side, main())
    }
}

fn undergrowth_pair(image: &mut PalettedImage, x: f32, top: f32, bottom: f32) {
    let color = PaletteColorEnum::Undergrowth.to_color();
    draw_line_segment_mut(image, (x, top), (x, bottom), color);
    draw_line_segment_mut(image, (x + 1.0, top), (x + 1.0, bottom), color);
}

pub fn makevege(
    fs: &(impl FileSystem + Sync),
    config: &Config,
    tmpfolder: &Path,
) -> Result<(), Box<dyn Error>> {
    makevege_impl(fs, config, tmpfolder, false, None, None)
}

pub(crate) fn makevege_with_water(
    fs: &(impl FileSystem + Sync),
    config: &Config,
    tmpfolder: &Path,
    heightmap: Option<&HeightMap>,
    points: Option<PointRecords<'_>>,
) -> Result<(), Box<dyn Error>> {
    makevege_impl(fs, config, tmpfolder, true, heightmap, points)
}

pub(crate) fn makevege_reusing_points(
    fs: &(impl FileSystem + Sync),
    config: &Config,
    tmpfolder: &Path,
    heightmap: Option<&HeightMap>,
    points: Option<&[XyzRecord]>,
) -> Result<(), Box<dyn Error>> {
    makevege_impl(fs, config, tmpfolder, false, heightmap, points.map(PointRecords::Slice))
}

fn visit_points(
    fs: &impl FileSystem,
    path: &Path,
    stored: Option<PointRecords<'_>>,
    visit: impl FnMut(&XyzRecord),
) -> Result<(), Box<dyn Error>> {
    match stored {
        Some(points) => {
            points.iter().for_each(visit);
            Ok(())
        }
        None => crate::io::xyz::visit_slice_or(None, || XyzInternalReader::new(fs.open(path)?), visit)
            .map_err(|error| error.into()),
    }
}

/// Points mapped on the thread pool at a time.
const UPDATE_BLOCK_POINTS: usize = if cfg!(test) { 1 << 12 } else { 1 << 18 };

/// Map every point and its index to an update on the thread pool, then apply the
/// updates in cloud order, so floating-point sums match a single pass.
fn apply_point_updates<U: Send>(
    fs: &impl FileSystem,
    path: &Path,
    stored: Option<PointRecords<'_>>,
    stage: &str,
    map: impl Fn(usize, &XyzRecord) -> U + Sync,
    mut apply: impl FnMut(U),
) -> Result<(), Box<dyn Error>> {
    let mut updates = Vec::new();
    let mut first = 0;
    let profile = log::log_enabled!(log::Level::Debug);
    let mut map_time = std::time::Duration::ZERO;
    let mut apply_time = std::time::Duration::ZERO;
    let mut run = |block: &[XyzRecord]| {
        let started = profile.then(std::time::Instant::now);
        let base = first;
        block
            .par_iter()
            .enumerate()
            .map(|(offset, record)| map(base + offset, record))
            .collect_into_vec(&mut updates);
        if let Some(started) = started {
            map_time += started.elapsed();
        }
        let started = profile.then(std::time::Instant::now);
        updates.drain(..).for_each(&mut apply);
        if let Some(started) = started {
            apply_time += started.elapsed();
        }
        first += block.len();
    };
    if let Some(points) = stored {
        points
            .slices()
            .flat_map(|slice| slice.chunks(UPDATE_BLOCK_POINTS))
            .for_each(&mut run);
    } else {
        let mut reader = XyzInternalReader::new(fs.open(path)?)?;
        let mut block = Vec::with_capacity(UPDATE_BLOCK_POINTS);
        while let Some(chunk) = reader.next_chunk()? {
            block.extend_from_slice(chunk);
            if block.len() >= UPDATE_BLOCK_POINTS {
                run(&block);
                block.clear();
            }
        }
        run(&block);
    }
    drop(run);
    if profile {
        log::debug!("vegetation point updates {stage}: points={first} map_ms={:.3} apply_ms={:.3}",
            map_time.as_secs_f64() * 1000.0, apply_time.as_secs_f64() * 1000.0);
    }
    Ok(())
}

/// Water counts for the 3 m cells. A dense grid avoids a hash lookup per point
/// on a normal sheet; cells outside that grid stay in the map.
struct WaterCounts {
    dense: Option<Vec<(u32, u32)>>,
    width: usize,
    overflow: FxHashMap<(i64, i64), (u32, u32)>,
}

impl WaterCounts {
    fn dense_grid(columns: usize, rows: usize) -> Option<RasterSize> {
        let width = columns.checked_add(1)?;
        let height = rows.checked_add(1)?;
        (width.checked_mul(height)? <= 4_000_000).then_some(RasterSize { width, height })
    }

    fn new(grid: Option<RasterSize>) -> Self {
        Self {
            dense: grid.map(|size| vec![(0, 0); size.width * size.height]),
            width: grid.map_or(0, |size| size.width),
            overflow: FxHashMap::default(),
        }
    }

    fn add(&mut self, x: i64, y: i64, water: bool) {
        if let Some(dense) = &mut self.dense
            && x >= 0
            && y >= 0
            && self.width > 0
        {
            let (column, row) = (x as usize, y as usize);
            let height = dense.len() / self.width;
            if column < self.width && row < height {
                let cell = &mut dense[row * self.width + column];
                cell.1 += 1;
                if water {
                    cell.0 += 1;
                }
                return;
            }
        }
        let counts = self.overflow.entry((x, y)).or_insert((0, 0));
        counts.1 += 1;
        if water {
            counts.0 += 1;
        }
    }

    fn into_wet_cells(self) -> Vec<((i64, i64), (u32, u32))> {
        let mut cells = Vec::new();
        if let Some(dense) = self.dense
            && self.width > 0
        {
            for (index, (water, total)) in dense.into_iter().enumerate() {
                if water > 0 {
                    cells.push((
                        ((index % self.width) as i64, (index / self.width) as i64),
                        (water, total),
                    ));
                }
            }
        }
        cells.extend(
            self.overflow
                .into_iter()
                .filter(|(_, (water, _))| *water > 0),
        );
        cells
    }
}

fn makevege_impl(
    fs: &(impl FileSystem + Sync),
    config: &Config,
    tmpfolder: &Path,
    collect_water: bool,
    heightmap: Option<&HeightMap>,
    points: Option<PointRecords<'_>>,
) -> Result<(), Box<dyn Error>> {
    info!("Generating vegetation...");

    let hmap = HeightMap::supplied_or_file(heightmap, fs, tmpfolder.join("xyz2.hmap"))?;

    // in world coordinates
    let size = hmap.scale;
    let xyz = &hmap.grid;

    let palette = Palette::new(config);

    let thresholds = &config.thresholds;
    let block = config.greendetectsize;

    let &Config {
        vege_bitmode,
        yellowheight,
        yellowthreshold,
        greenground,
        pointvolumefactor,
        pointvolumeexponent,
        greenhigh,
        topweight,
        vegezoffset: zoffset,
        uglimit,
        uglimit2,
        addition,
        firstandlastreturnasground,
        firstandlastfactor,
        lastfactor,
        yellowfirstlast,
        vegethin,
        ..
    } = config;
    let greenshades = &config.greenshades;

    let xyz_file_in = tmpfolder.join("xyztemp.xyz.bin");

    let xmin = hmap.minx();
    let ymin = hmap.miny();
    let xmax = hmap.maxx();
    let ymax = hmap.maxy();
    // xmax/ymax are always slightly superior to the max x/y values within the hmap
    // this mean (xmax - xmin).ceil() > (x - xmin).floor() is always true
    // for more detail why, check the xyz2heightmap function and the heightmap.rs file

    let bounds = WorldRect::new(xmin, ymin, xmax, ymax);
    bounds
        .validate(config.raster_max_extent + 3.0 * hmap.scale)
        .context("validating vegetation heightmap bounds")?;
    if !block.is_finite() || block <= 0.0 {
        return Err(anyhow::anyhow!("greendetectsize must be finite and positive").into());
    }
    let step: f32 = 6.0;
    let vegetation_tiles_only =
        config.vegeonly && config.vector_output && !config.savetempfiles && !vege_bitmode;
    let grid = |spacing: f64| {
        RasterSize::from_dimensions(
            ((xmax - xmin) / spacing).ceil(),
            ((ymax - ymin) / spacing).ceil(),
        )
    };
    let check = |size: RasterSize, stage: &str, bytes_per_cell, spacing| {
        size.validate(config, stage, bytes_per_cell)
            .map_err(|error| {
                anyhow::anyhow!("vegetation bounds {bounds:?}, grid spacing {spacing}: {error:#}")
            })
    };
    let block_grid = grid(block)?;
    let yellow_grid = grid(3.0)?;
    let step_spacing = block * f64::from(step);
    let undergrowth_grid = grid(step_spacing)?;
    let block_bytes = check(block_grid, "vegetation block", 24, block)?;
    let yellow_bytes = check(yellow_grid, "vegetation yellow", 8, 3.0)?;
    let water_grid = collect_water
        .then(|| WaterCounts::dense_grid(yellow_grid.width, yellow_grid.height))
        .flatten();
    let water_bytes = water_grid
        .map(|grid| check(grid, "vegetation water", 8, 3.0))
        .transpose()?
        .unwrap_or(0);
    let undergrowth_bytes = check(undergrowth_grid, "vegetation undergrowth", 8, step_spacing)?;
    let world_width = block_grid.width as f64 * block;
    let world_height = block_grid.height as f64 * block;
    let image_size = RasterSize::from_dimensions(world_width, world_height)?;
    let (img_width, img_height) = (
        u32::try_from(image_size.width)?,
        u32::try_from(image_size.height)?,
    );
    let image_bytes = check(image_size, "vegetation image", 1, 1.0)?;
    let undergrowth_image_size = if vegetation_tiles_only {
        RasterSize {
            width: 0,
            height: 0,
        }
    } else {
        RasterSize::from_dimensions(
            world_width * PX_PER_M / config.scalefactor,
            world_height * PX_PER_M / config.scalefactor,
        )?
    };
    let (ug_width, ug_height) = (
        u32::try_from(undergrowth_image_size.width)?,
        u32::try_from(undergrowth_image_size.height)?,
    );
    let ug_image_bytes = check(
        undergrowth_image_size,
        "undergrowth image",
        1,
        config.scalefactor / PX_PER_M,
    )?;
    let (_, heightmap_bytes) = (RasterSize {
        width: xyz.width(),
        height: xyz.height(),
    })
    .estimate(8)?;
    // Two indexed layers coexist with the classification grids during drawing.
    // Each active median filter can hold one additional image while it runs.
    let green_filters = [config.med, config.med2];
    let yellow_filters = if config.proceed_yellows {
        green_filters
    } else {
        [config.medyellow, 0]
    };
    let green_filter_active = green_filters.iter().any(|&size| size > 1);
    let yellow_filter_active = yellow_filters.iter().any(|&size| size > 1);
    let filter_buffers = if cfg!(target_family = "wasm") {
        u128::from(green_filter_active || yellow_filter_active)
    } else {
        u128::from(green_filter_active) + u128::from(yellow_filter_active)
    };
    let drawing_bytes = block_bytes as u128 + yellow_bytes as u128 + 2 * image_bytes as u128;
    // The first pass holds the canopy (8 of the 24 bytes per block cell) and water counts.
    let first_pass_bytes = u128::from(block_bytes / 3) + u128::from(yellow_bytes) + u128::from(water_bytes);
    let filtering_bytes = (2 + filter_buffers) * u128::from(image_bytes);
    // The two indexed layers coexist with a grayscale and a grayscale-alpha image.
    let bit_image_bytes = if vege_bitmode {
        5 * u128::from(image_bytes)
    } else {
        0
    };
    let undergrowth_image_bytes = ug_image_bytes as u128 + image_bytes as u128;
    let peak_bytes = drawing_bytes
        .max(filtering_bytes)
        .max(bit_image_bytes)
        .max(undergrowth_image_bytes)
        .max(first_pass_bytes)
        + undergrowth_bytes as u128
        + heightmap_bytes as u128;
    if peak_bytes > u128::from(config.raster_max_bytes) || peak_bytes > usize::MAX as u128 {
        return Err(anyhow::anyhow!(
            "vegetation rasters exceed the {} byte limit ({peak_bytes} estimated concurrent bytes, bounds {bounds:?}, block grid {block_grid:?}, 3 m grid {yellow_grid:?}, image {image_size:?}, undergrowth image {undergrowth_image_size:?})",
            config.raster_max_bytes
        ).into());
    }

    let (w_block, h_block) = (block_grid.width, block_grid.height);
    let (w_3, h_3) = (yellow_grid.width, yellow_grid.height);

    let mut top = Vec2D::try_new(w_block, h_block, 0.0)?;
    let mut yhit = Vec2D::try_new(w_3, h_3, 0_u32)?;
    let mut noyhit = Vec2D::try_new(w_3, h_3, 0_u32)?;

    let thinned = |i: usize| vegethin == 0 || ((i + 1) as u32).is_multiple_of(vegethin);

    struct FirstHit {
        top: (usize, usize),
        h: f64,
        cell: (usize, usize),
        yellow: u32,
        other: u32,
    }
    let mut water_cells = collect_water.then(|| WaterCounts::new(water_grid));
    apply_point_updates(
        fs,
        &xyz_file_in,
        points,
        "first pass",
        |i, r| {
            let water = collect_water.then(|| {
                let cell = water_cell(r.x, r.y, xmin, ymax);
                (cell, r.classification == config.water_class)
            });
            let hit = thinned(i).then(|| {
                let x: f64 = r.x;
                let y: f64 = r.y;
                let h: f64 = r.z as f64;
                let r3 = r.classification;
                let r4 = r.number_of_returns;
                let r5 = r.return_number;

                let (yellow, other) = if r3 == 2 || h < yellowheight + hmap.cell_elevation(x, y) {
                    (1, 0)
                } else if r4 == 1 && r5 == 1 {
                    (0, yellowfirstlast)
                } else {
                    (0, 1)
                };
                FirstHit {
                    top: (((x - xmin) / block) as usize, ((y - ymin) / block) as usize),
                    h,
                    cell: (((x - xmin) / 3.0) as usize, ((y - ymin) / 3.0) as usize),
                    yellow,
                    other,
                }
            });
            (water, hit)
        },
        |(water, hit)| {
            if let (Some(cells), Some(((x, y), wet))) = (&mut water_cells, water) {
                cells.add(x, y, wet);
            }
            if let Some(hit) = hit {
                let t = &mut top[hit.top];
                if hit.h > *t {
                    *t = hit.h;
                }
                if hit.yellow != 0 {
                    yhit[hit.cell] += hit.yellow;
                }
                if hit.other != 0 {
                    noyhit[hit.cell] += hit.other;
                }
            }
        },
    )?;
    // The second pass needs `top`, not the water file. Count cells here and write them while that pass runs.
    let water_cells = water_cells.map(WaterCounts::into_wet_cells);
    // rebind the variables to be non-mut for the rest of the function
    let (top, yhit, noyhit) = (top, yhit, noyhit);

    let mut firsthit = Vec2D::try_new(w_block, h_block, 0_u32)?;
    let mut ghit = Vec2D::try_new(w_block, h_block, 0_u32)?;
    let mut greenhit = Vec2D::try_new(w_block, h_block, 0_f32)?;
    let mut highit = Vec2D::try_new(w_block, h_block, 0_u32)?;

    #[derive(Default, Clone)]
    struct UggItem {
        ugg: f32,
        ug: u32,
    }
    let mut ug = Vec2D::try_new(
        undergrowth_grid.width,
        undergrowth_grid.height,
        UggItem::default(),
    )?;

    struct SecondHit {
        cell: (usize, usize),
        first: u32,
        undergrowth: Option<((usize, usize), f32, u32)>,
        ground: u32,
        green: Option<f32>,
        high: u32,
    }
    let mut scan_rest = || -> Result<(), Box<dyn Error>> {
        apply_point_updates(
            fs,
            &xyz_file_in,
            points,
            "second pass",
            |i, r| {
                if !thinned(i) {
                    return None;
                }
                let x: f64 = r.x;
                let y: f64 = r.y;
                let h: f64 = r.z as f64 - zoffset;
                let r3 = r.classification;
                let r4 = r.number_of_returns;
                let r5 = r.return_number;

                // In tile-only mode ground-class points need no relative height:
                // they take the ground branch and have no undergrowth update.
                let thelele = if vegetation_tiles_only && r3 == 2 {
                    0.0
                } else {
                    hmap.interpolate(x, y)
                };
                let hh = h - thelele;
                let undergrowth = (!vegetation_tiles_only).then(|| {
                    let (ugg, ug) = if hh <= 1.2 {
                        if r3 == 2 {
                            (1.0, 0)
                        } else if hh > 0.25 {
                            (0.0, 1)
                        } else {
                            (1.0, 0)
                        }
                    } else {
                        (0.05, 0)
                    };
                    let cell = (
                        ((x - xmin) / block / (step as f64)) as usize,
                        ((y - ymin) / block / (step as f64)) as usize,
                    );
                    (cell, ugg, ug)
                });

                let xx = ((x - xmin) / block) as usize;
                let yy = ((y - ymin) / block) as usize;
                let mut hit = SecondHit {
                    cell: (xx, yy),
                    first: u32::from(r5 == 1),
                    undergrowth,
                    ground: 0,
                    green: None,
                    high: 0,
                };
                if r3 == 2 || greenground >= hh {
                    if r4 == 1 && r5 == 1 {
                        hit.ground = firstandlastreturnasground;
                    } else {
                        hit.ground = 1;
                    }
                } else {
                    let mut last = 1.0;
                    if r4 == r5 {
                        last = lastfactor;
                        if hh < 5.0 {
                            last = firstandlastfactor;
                        }
                    }

                    // NOTE: the use of top here means that we cannot combine the two processing loops into one
                    let top_val = top[(xx, yy)];
                    for &Zone {
                        low,
                        high,
                        roof,
                        factor,
                    } in config.zones.iter()
                    {
                        if hh >= low && hh < high && top_val - thelele < roof {
                            hit.green = Some((factor * last) as f32);
                            break;
                        }
                    }

                    if greenhigh < hh {
                        hit.high = 1;
                    }
                }
                Some(hit)
            },
            |hit| {
                let Some(hit) = hit else {
                    return;
                };
                if hit.first != 0 {
                    firsthit[hit.cell] += hit.first;
                }
                if let Some((cell, ugg, count)) = hit.undergrowth {
                    let ug_entry = &mut ug[cell];
                    if count > 0 {
                        ug_entry.ug += count;
                    } else {
                        ug_entry.ugg += ugg;
                    }
                }
                if hit.ground != 0 {
                    ghit[hit.cell] += hit.ground;
                }
                if let Some(green) = hit.green {
                    greenhit[hit.cell] += green;
                }
                if hit.high != 0 {
                    highit[hit.cell] += hit.high;
                }
            },
        )
    };
    if let Some(cells) = water_cells {
        let (written, scanned) = beside(move || write_water_cells(fs, tmpfolder, cells), scan_rest);
        written?;
        scanned?;
    } else {
        scan_rest()?;
    }
    // rebind the variables to be non-mut for the rest of the function
    let (firsthit, ug, ghit, greenhit, highit) = (firsthit, ug, ghit, greenhit, highit);

    // The images are georeferenced by their top-left corner (xmin, ymax), see the pgw files written below and
    // render.rs, which draws everything else relative to that corner. The grids above start at (xmin, ymin) and the
    // image height is rounded up to whole blocks, so rows must be counted down from ymax, not up from the bottom of
    // the image: the two differ by up to a block whenever the height is not a multiple of the block size.
    let extent_y = ymax - ymin;

    // Yellow squares and green shades touch different images. Rectangles of one
    // image overlap, so each image stays on one thread.
    let draw_yellow = || {
        let mut imgye2 = PalettedImage::new(
            img_width,
            img_height,
            PaletteColorEnum::BackgroundWhite.to_color(),
        );
        for x in 0..(w_3 - 2) {
            for y in 0..(h_3 - 2) {
                let mut ghit2 = 0;
                let mut highhit2 = 0;

                // sum in a 2x2 area
                for i in x..x + 2 {
                    for j in y..y + 2 {
                        ghit2 += yhit[(i, j)];
                        highhit2 += noyhit[(i, j)];
                    }
                }
                if ghit2 as f64 / (highhit2 as f64 + ghit2 as f64 + RATIO_EPSILON) > yellowthreshold
                {
                    // the 2x2 cells cover the 6 m window [3x, 3x + 6) x [3y, 3y + 6): draw the square around its centre
                    imgye2.draw_filled_rect(
                        Rect::at(
                            x as i32 * 3 + 2,
                            (extent_y - y as f64 * 3.0).round() as i32 - 4,
                        )
                        .of_size(3, 3),
                        PaletteColorEnum::Yellow2.to_color(),
                    );
                }
            }
        }
        imgye2
    };

    let draw_greens = || {
        // compute global average firsthit
        let aveg = {
            let mut aveg = 0;
            let mut avecount = 0;

            for x in 0..w_block {
                for y in 0..h_block {
                    if ghit[(x, y)] > 1 {
                        aveg += firsthit[(x, y)];
                        avecount += 1;
                    }
                }
            }
            aveg as f64 / avecount as f64
        };

        let mut imggr1 = PalettedImage::new(
            img_width,
            img_height,
            PaletteColorEnum::BackgroundWhite.to_color(),
        );
        for x in 0..w_block {
            for y in 0..h_block {
                // A cell with no green contribution cannot produce a positive
                // vegetation value. Avoid the height and 5x5 neighbourhood
                // lookups and the power calculation for these cells.
                if greenhit[(x, y)] == 0.0 {
                    continue;
                }
                let roof = top[(x, y)]
                    - xyz[(
                        (x as f64 * block / size) as usize,
                        (y as f64 * block / size) as usize,
                    )];

                // find lowest firsthit in a 5x5 area
                let mut firsthit2 = firsthit[(x, y)];
                for i in x.saturating_sub(2)..(x + 3).min(w_block) {
                    for j in y.saturating_sub(2)..(y + 3).min(h_block) {
                        let value = firsthit[(i, j)];
                        if value < firsthit2 {
                            firsthit2 = value;
                        }
                    }
                }

                let greenhit2 = greenhit[(x, y)] as f64;
                let highit2 = highit[(x, y)];
                let ghit2 = ghit[(x, y)];

                let mut greenlimit = 9999.0;
                for &(v0, v1, v2) in thresholds.iter() {
                    if roof >= v0 && roof < v1 {
                        greenlimit = v2;
                        break;
                    }
                }

                let thevalue = greenhit2 / (ghit2 as f64 + greenhit2 + 1.0)
                    * (1.0 - topweight
                        + topweight * highit2 as f64
                            / (ghit2 as f64 + greenhit2 + highit2 as f64 + 1.0))
                    * (1.0 - pointvolumefactor * firsthit2 as f64 / (aveg + 0.00001))
                        .powf(pointvolumeexponent);
                if thevalue > 0.0 {
                    let mut greenshade = 0;
                    for (i, &shade) in greenshades.iter().enumerate() {
                        if thevalue > greenlimit * shade {
                            greenshade = i + 1;
                        }
                    }
                    if greenshade > 0 {
                        // cell (x, y) holds the points of [x, x + 1) x [y, y + 1) blocks: draw it there
                        imggr1.draw_filled_rect(
                            Rect::at(
                                (x as f64 * block).floor() as i32 - addition,
                                (extent_y - (y + 1) as f64 * block).round() as i32 - addition,
                            )
                            .of_size(
                                (block as i32 + addition) as u32,
                                (block as i32 + addition) as u32,
                            ),
                            PaletteColorEnum::GreenShade(greenshade as u8 - 1).to_color(),
                        );
                    }
                }
            }
        }
        imggr1
    };
    let (imgye2, imggr1) = beside(draw_yellow, draw_greens);

    // drop all used resources to free memory early
    drop((top, firsthit, ghit, greenhit, highit, yhit, noyhit));

    // The histogram inside one median filter is sequential. The two images are not.
    let filter = |mut image: PalettedImage, sizes: [u32; 2]| {
        for size in sizes {
            if size > 1 {
                image = image.median_filter(size / 2, size / 2);
            }
        }
        image
    };
    let (mut imggr1, imgye2) = beside(
        move || filter(imggr1, green_filters),
        move || filter(imgye2, yellow_filters),
    );

    let keep_layer_files = !vegetation_temp_is_reduced(config);
    if keep_layer_files {
        let save_png = |image: &PalettedImage, name: &str| {
            image
                .write_to(
                    &mut fs.create(tmpfolder.join(name)).expect("error saving png"),
                    &palette,
                )
                .expect("could not save output png");
        };
        beside(
            || save_png(&imgye2, "yellow.png"),
            || save_png(&imggr1, "greens.png"),
        );
    }

    if vege_bitmode {
        // create a new Luma image initialized with Zeros
        let mut g_img = GrayImage::new(imggr1.width(), imggr1.height());

        for (pixel, out) in imggr1.pixels().zip(g_img.pixels_mut()) {
            *out = Luma([pixel.green_bit_value()]);
        }

        if keep_layer_files {
            g_img
                .write_to(
                    &mut fs
                        .create(tmpfolder.join("greens_bit.png"))
                        .expect("error saving png"),
                    image::ImageFormat::Png,
                )
                .expect("could not save output png");
        }

        let mut y_img = GrayAlphaImage::new(imgye2.width(), imgye2.height());

        for (pixel, out) in imgye2.pixels().zip(y_img.pixels_mut()) {
            if *pixel == PaletteColorEnum::Yellow2.to_color() {
                *out = LumaA([1, 255]);
            }
        }

        if keep_layer_files {
            y_img
                .write_to(
                    &mut fs
                        .create(tmpfolder.join("yellow_bit.png"))
                        .expect("error saving png"),
                    image::ImageFormat::Png,
                )
                .expect("could not save output png");
        }

        // overlay the two bit images (yellow on top of green) and save as vegetation bit image
        let mut img_bit = DynamicImage::ImageLuma8(g_img);
        let img_bit2 = DynamicImage::ImageLumaA8(y_img);
        image::imageops::overlay(&mut img_bit, &img_bit2, 0, 0);

        img_bit
            .write_to(
                &mut fs
                    .create(tmpfolder.join("vegetation_bit.png"))
                    .expect("error saving png"),
                image::ImageFormat::Png,
            )
            .expect("could not save output png");
    }

    // overlay yellow on top of green and save as total vegetation image
    imggr1.overlay(&imgye2, 0, 0);

    imggr1
        .write_to(
            &mut fs
                .create(tmpfolder.join("vegetation.png"))
                .expect("error saving png"),
            &palette,
        )
        .expect("could not save output png");

    if vegetation_tiles_only {
        write_vegetation_pgw(fs, tmpfolder, xmin, ymax)?;
        return Ok(());
    }

    // drop images to free memory
    drop(imggr1);
    drop(imgye2);

    if keep_layer_files {
        let mut imgwater = PalettedImage::new(
            img_width,
            img_height,
            PaletteColorEnum::BackgroundWhite.to_color(),
        );
        let buildings = config.buildings;
        let water = config.water;
        if buildings > 0 || water > 0 {
            visit_points(fs, &xyz_file_in, points, |r| {
                let (x, y) = (r.x, r.y);
                let c: u8 = r.classification;

                if c == buildings {
                    draw_filled_rect_mut(
                        &mut imgwater,
                        Rect::at((x - xmin) as i32 - 1, (ymax - y) as i32 - 1).of_size(3, 3),
                        PaletteColorEnum::Black.to_color(),
                    );
                }
                if c == water {
                    draw_filled_rect_mut(
                        &mut imgwater,
                        Rect::at((x - xmin) as i32 - 1, (ymax - y) as i32 - 1).of_size(3, 3),
                        PaletteColorEnum::Blue.to_color(),
                    );
                }
            })?;
        }

        for (x, y, hh) in hmap.iter() {
            if hh < config.waterele {
                draw_filled_rect_mut(
                    &mut imgwater,
                    Rect::at((x - xmin) as i32 - 1, (ymax - y) as i32 - 1).of_size(3, 3),
                    PaletteColorEnum::Blue.to_color(),
                );
            }
        }

        imgwater
            .write_to(
                &mut fs
                    .create(tmpfolder.join("blueblack.png"))
                    .expect("error saving png"),
                &palette,
            )
            .expect("could not save output png");

        drop(imgwater); // explicitly drop imgwater to free memory
    }

    let scalefactor = config.scalefactor;

    // factor to convert from coordinates to pixels
    let tmpfactor = (PX_PER_M / scalefactor) as f32;

    let bf32 = block as f32;
    let hf32 = h_block as f32;
    // rows of the undergrowth images are counted down from ymax as well
    let top_f32 = extent_y as f32;
    let ww = w_block as f32 * bf32;
    let hh = hf32 * bf32;
    let mut imgug = PalettedImage::new(
        ug_width,
        ug_height,
        PaletteColorEnum::Transparent.to_color(),
    );
    let mut img_ug_bit = GrayImage::new(img_width, img_height);
    let mut x = 0.0_f32;
    while x < ww {
        let mut y = 0.0_f32;
        while y < hh {
            let xx = (x / bf32 / step) as usize;
            let yy = (y / bf32 / step) as usize;

            let ug_entry = &ug[(xx, yy)];
            let value =
                ug_entry.ug as f64 / (ug_entry.ug as f64 + ug_entry.ugg as f64 + RATIO_EPSILON);
            let stripe_top = tmpfactor * (top_f32 - y - bf32 * 3.0);
            let stripe_bottom = tmpfactor * (top_f32 - y + bf32 * 3.0);
            if value > uglimit {
                undergrowth_pair(
                    &mut imgug,
                    tmpfactor * (x + bf32 * 3.0),
                    stripe_top,
                    stripe_bottom,
                );
                undergrowth_pair(
                    &mut imgug,
                    tmpfactor * (x - bf32 * 3.0),
                    stripe_top,
                    stripe_bottom,
                );

                if vege_bitmode {
                    draw_undergrowth_bit(&mut img_ug_bit, x, top_f32 - y, bf32, tmpfactor, 0x01)
                }
            }
            if value > uglimit2 {
                undergrowth_pair(&mut imgug, tmpfactor * x, stripe_top, stripe_bottom);

                if vege_bitmode {
                    draw_undergrowth_bit(&mut img_ug_bit, x, top_f32 - y, bf32, tmpfactor, 0x02)
                }
            }

            y += bf32 * step;
        }
        x += bf32 * step;
    }
    drop(ug);
    imgug
        .write_to(
            &mut fs
                .create(tmpfolder.join("undergrowth.png"))
                .expect("error saving png"),
            &palette,
        )
        .expect("could not save output png");
    drop(imgug);

    let img_ug_bit_b = median_filter(&img_ug_bit, (bf32 * step) as u32, (bf32 * step) as u32);
    drop(img_ug_bit);

    img_ug_bit_b
        .write_to(
            &mut fs
                .create(tmpfolder.join("undergrowth_bit.png"))
                .expect("error saving png"),
            image::ImageFormat::Png,
        )
        .expect("could not save output png");

    let mut writer = fs
        .create(tmpfolder.join("undergrowth.pgw"))
        .expect("cannot create pgw file");
    write!(
        &mut writer,
        "{}\r\n0.0\r\n0.0\r\n{}\r\n{}\r\n{}\r\n",
        1.0 / tmpfactor,
        -1.0 / tmpfactor,
        xmin,
        ymax,
    )
    .expect("Cannot write pgw file");

    write_vegetation_pgw(fs, tmpfolder, xmin, ymax).expect("Cannot write pgw file");

    info!("Done");
    Ok(())
}

fn draw_undergrowth_bit(
    image: &mut GrayImage,
    x: f32,
    y: f32,
    block: f32,
    tmpfactor: f32,
    category: u8,
) {
    // Convert the original integer render-pixel radius to metres to keep its ground footprint.
    let radius = (block * 9.0 * SQRT_2) as i32;
    draw_filled_circle_mut(
        image,
        (x as i32, y as i32),
        (radius as f32 / tmpfactor) as i32,
        Luma([category]),
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::io::fs::memory::MemoryFileSystem;
    use crate::io::xyz::{XyzInternalWriter, XyzRecord};
    use std::io::{BufRead, Read};
    use std::sync::OnceLock;

    #[test]
    fn reduced_temp_is_only_the_batch_vegetation_folder() {
        let mut config = Config::load_or_create_default().unwrap();
        assert!(!vegetation_temp_is_reduced(&config));
        config.vegeonly = true;
        config.vector_output = true;
        assert!(vegetation_temp_is_reduced(&config));
        config.savetempfiles = true;
        assert!(!vegetation_temp_is_reduced(&config));
        config.batch = true;
        config.savetempfolders = true;
        assert!(vegetation_temp_is_reduced(&config));
        assert_eq!(
            VEGETATION_RUN_FILES,
            [
                "vegetation.png",
                "vegetation.pgw",
                "water.txt",
                "scan_year.txt"
            ]
        );
    }

    #[test]
    fn water_collected_during_vegetation_matches_separate_scan() {
        for (save, bitmode) in [(false, false), (true, false), (false, true)] {
            let fs = MemoryFileSystem::new();
            let folder = Path::new("water-test");
            fs.create_dir_all(folder).unwrap();
            let heightmap = HeightMap {
                xoffset: -12.0,
                yoffset: -9.0,
                scale: 3.0,
                grid: Vec2D::new(60, 72, 0.0),
            };
            heightmap.to_file(&fs, folder.join("xyz2.hmap")).unwrap();
            let mut config = Config::load_or_create_default().unwrap();
            config.vegeonly = true;
            config.vector_output = true;
            config.savetempfiles = save;
            config.vege_bitmode = bitmode;
            config.vegethin = 3;
            config.water_class = 9;
            let records = [(0.0, 0.0, 9), (0.1, 0.1, 2), (3.0, 3.0, 1), (3.1, 3.1, 9)].map(
                |(x, y, class)| XyzRecord {
                    x,
                    y,
                    z: 0.5,
                    classification: class,
                    number_of_returns: 1,
                    return_number: 1,
                    ..Default::default()
                },
            );
            let mut writer =
                XyzInternalWriter::new(fs.create(folder.join("xyztemp.xyz.bin")).unwrap());
            writer.write_records(&records).unwrap();
            drop(writer.finish().unwrap());
            makevege_with_water(&fs, &config, folder, None, None).unwrap();
            let combined = fs.read_to_string(folder.join("water.txt")).unwrap();
            assert!(!combined.is_empty());
            watercells(&fs, &config, folder).unwrap();
            assert_eq!(
                combined,
                fs.read_to_string(folder.join("water.txt")).unwrap()
            );
            let expected_image = fs.read_image_png(folder.join("vegetation.png")).unwrap();
            let expected_pgw = fs.read_to_string(folder.join("vegetation.pgw")).unwrap();
            fs.remove_file(folder.join("xyz2.hmap")).unwrap();
            makevege_with_water(&fs, &config, folder, Some(&heightmap), None).unwrap();
            assert_eq!(
                expected_image,
                fs.read_image_png(folder.join("vegetation.png")).unwrap()
            );
            assert_eq!(
                expected_pgw,
                fs.read_to_string(folder.join("vegetation.pgw")).unwrap()
            );
            assert_eq!(
                combined,
                fs.read_to_string(folder.join("water.txt")).unwrap()
            );
            makevege_with_water(&fs, &config, folder, Some(&heightmap), Some(PointRecords::Slice(&records))).unwrap();
            assert_eq!(
                expected_image,
                fs.read_image_png(folder.join("vegetation.png")).unwrap()
            );
            assert_eq!(
                combined,
                fs.read_to_string(folder.join("water.txt")).unwrap()
            );
        }
    }

    #[test]
    fn outputs_do_not_depend_on_the_thread_count() {
        let mut seed = 0x2545_f491_4f6c_dd1d_u64;
        let mut next = move |range: f64| {
            seed = seed
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (seed >> 11) as f64 / (1u64 << 53) as f64 * range
        };
        let mut grid = Vec2D::new(60, 45, 0.0);
        for x in 0..60 {
            for y in 0..45 {
                grid[(x, y)] = (x as f64 * 0.3).sin() * 4.0 + y as f64 * 0.1;
            }
        }
        let heightmap = HeightMap {
            xoffset: 0.0,
            yoffset: 0.0,
            scale: 2.0,
            grid,
        };
        let records: Vec<_> = (0..30_000)
            .map(|_| {
                let (x, y) = (next(119.9), next(89.9));
                let returns = 1 + next(3.0) as u8;
                XyzRecord {
                    x,
                    y,
                    z: (heightmap.interpolate(x, y) + next(12.0) - 0.5) as f32,
                    classification: [1, 2, 3, 9][next(4.0) as usize],
                    number_of_returns: returns,
                    return_number: 1 + next(returns as f64) as u8,
                    ..Default::default()
                }
            })
            .collect();

        let run = |threads: usize, vegethin: u32, from_file: bool| {
            let mut config = Config::load_or_create_default().unwrap();
            config.vegeonly = false;
            config.vector_output = false;
            config.vege_bitmode = true;
            config.water_class = 9;
            config.vegethin = vegethin;
            let fs = MemoryFileSystem::new();
            let folder = Path::new("threads-test");
            fs.create_dir_all(folder).unwrap();
            heightmap.to_file(&fs, folder.join("xyz2.hmap")).unwrap();
            let mut writer =
                XyzInternalWriter::new(fs.create(folder.join("xyztemp.xyz.bin")).unwrap());
            writer.write_records(&records).unwrap();
            drop(writer.finish().unwrap());
            let points = (!from_file).then_some(PointRecords::Slice(&records));
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(|| makevege_with_water(&fs, &config, folder, None, points).unwrap());
            let mut files: Vec<_> = fs
                .list(folder)
                .unwrap()
                .into_iter()
                .map(|path| {
                    let mut bytes = Vec::new();
                    fs.open(&path).unwrap().read_to_end(&mut bytes).unwrap();
                    (path, bytes)
                })
                .collect();
            files.sort();
            files
        };
        for vegethin in [0, 3] {
            let expected = run(1, vegethin, true);
            assert!(expected.iter().any(|(path, _)| path.ends_with("water.txt")));
            assert!(
                expected
                    .iter()
                    .any(|(path, _)| path.ends_with("undergrowth_bit.png"))
            );
            for (threads, from_file) in [(4, true), (4, false), (3, false)] {
                assert!(
                    run(threads, vegethin, from_file) == expected,
                    "{threads} threads, vegethin {vegethin}, from file {from_file}"
                );
            }
        }
    }

    struct UndergrowthOutput {
        category: u8,
        scalefactor: f64,
        image: GrayImage,
        dimensions: (u32, u32),
    }

    fn undergrowth_outputs() -> &'static Vec<UndergrowthOutput> {
        static OUTPUTS: OnceLock<Vec<UndergrowthOutput>> = OnceLock::new();
        OUTPUTS.get_or_init(|| {
            let mut config = Config::load_or_create_default().unwrap();
            config.vege_bitmode = true;
            config.greendetectsize = 3.0;
            config.vegezoffset = 0.0;
            config.vegethin = 0;
            config.uglimit = 0.35;
            config.uglimit2 = 0.56;
            let mut outputs = Vec::new();
            for (scalefactor, category) in [(1.0, 0x01), (1.0, 0x02), (4.0, 0x01), (4.0, 0x02)] {
                config.scalefactor = scalefactor;
                let fs = MemoryFileSystem::new();
                let folder = Path::new("vegetation-test");
                fs.create_dir_all(folder).unwrap();
                HeightMap {
                    xoffset: 0.0,
                    yoffset: 0.0,
                    scale: 3.0,
                    grid: Vec2D::new(60, 72, 0.0),
                }
                .to_file(&fs, folder.join("xyz2.hmap"))
                .unwrap();
                let mut writer =
                    XyzInternalWriter::new(fs.create(folder.join("xyztemp.xyz.bin")).unwrap());
                for (x, y) in [(19.0, 19.0), (163.0, 181.0)] {
                    let point = XyzRecord {
                        x,
                        y,
                        z: 0.6,
                        classification: 1,
                        number_of_returns: 1,
                        return_number: 1,
                        ..Default::default()
                    };
                    writer.write_records(&[point]).unwrap();
                    if category == 0x01 {
                        writer
                            .write_records(&[XyzRecord {
                                z: 0.0,
                                classification: 2,
                                ..point
                            }])
                            .unwrap();
                    }
                }
                drop(writer.finish().unwrap());
                makevege(&fs, &config, folder).unwrap();
                let sibling = fs
                    .read_image_png(folder.join("vegetation_bit.png"))
                    .unwrap();
                outputs.push(UndergrowthOutput {
                    category,
                    scalefactor,
                    image: fs
                        .read_image_png(folder.join("undergrowth_bit.png"))
                        .unwrap()
                        .to_luma8(),
                    dimensions: (sibling.width(), sibling.height()),
                });
            }
            outputs
        })
    }

    #[test]
    fn undergrowth_bit_marks_survive_metre_export() {
        assert_metre_export(0x01);
    }

    #[test]
    fn undergrowth_bit_dense_marks_survive_metre_export() {
        assert_metre_export(0x02);
    }

    fn assert_metre_export(category: u8) {
        for output in undergrowth_outputs()
            .iter()
            .filter(|output| output.category == category)
        {
            let (width, height) = output.dimensions;
            let mut exported = GrayImage::new(width, height);
            image::imageops::overlay(&mut exported, &output.image, 0, 0);
            for (x, y) in [(18, 198), (162, 36)] {
                assert_eq!(
                    exported.get_pixel(x, y).0[0],
                    category,
                    "A: category {category:#04x} lost at ({x}, {y})"
                );
            }
            assert!(exported.pixels().all(|p| [0, category].contains(&p.0[0])));
        }
    }

    #[test]
    fn undergrowth_bit_light_footprint_tracks_production_factor() {
        assert_production_footprint(0x01, 1.0, 24, 0);
    }

    #[test]
    fn undergrowth_bit_dense_footprint_tracks_production_factor() {
        assert_production_footprint(0x02, 1.0, 24, 0);
    }

    #[test]
    fn undergrowth_bit_light_footprint_tracks_coarse_production_factor() {
        assert_production_footprint(0x01, 4.0, 50, 0x01);
    }

    #[test]
    fn undergrowth_bit_dense_footprint_tracks_coarse_production_factor() {
        assert_production_footprint(0x02, 4.0, 50, 0x02);
    }

    fn assert_production_footprint(category: u8, scalefactor: f64, offset: i32, expected: u8) {
        let output = undergrowth_outputs()
            .iter()
            .find(|output| output.category == category && output.scalefactor == scalefactor)
            .unwrap();
        // Probe outside the default footprint and inside the coarse footprint after filtering.
        for (x, y, direction) in [(18, 198, 1), (162, 36, -1)] {
            assert_eq!(
                output.image.get_pixel((x + direction * offset) as u32, y).0[0],
                expected,
                "C: production footprint category {category:#04x}, scale {scalefactor}, ({x}, {y})"
            );
        }
    }

    #[test]
    fn undergrowth_bit_dimensions_match_siblings() {
        for output in undergrowth_outputs() {
            assert_eq!(
                output.image.dimensions(),
                output.dimensions,
                "B: bitmask grid mismatch"
            );
        }
    }

    #[test]
    fn undergrowth_bit_circles_keep_ground_footprint_at_opposite_edges() {
        assert_circle_footprint(1.0, 16);
    }

    #[test]
    fn undergrowth_bit_circles_keep_ground_footprint_with_coarse_render_pixels() {
        assert_circle_footprint(4.0, 64);
    }

    fn assert_circle_footprint(scalefactor: f64, radius: i32) {
        let factor = (PX_PER_M / scalefactor) as f32;
        for category in [0x01, 0x02] {
            for (x, y, direction) in [(18, 198, 1), (162, 36, -1)] {
                let mut image = GrayImage::new(180, 216);
                draw_undergrowth_bit(&mut image, x as f32, y as f32, 3.0, factor, category);
                assert_eq!(
                    image.get_pixel(x as u32, y as u32).0[0],
                    category,
                    "A: category {category:#04x}, scale {scalefactor}, ({x}, {y})"
                );
                assert_eq!(
                    image.get_pixel((x + direction * radius) as u32, y as u32).0[0],
                    category,
                    "radius too small: category {category:#04x}, scale {scalefactor}"
                );
                assert_eq!(
                    image
                        .get_pixel((x + direction * (radius + 1)) as u32, y as u32)
                        .0[0],
                    0,
                    "radius too large: category {category:#04x}, scale {scalefactor}"
                );
                assert!(image.pixels().all(|p| [0, category].contains(&p.0[0])));
            }
        }
    }

    // --- alignment of the rasters with the points they are computed from ---
    //
    // The scenes are blocks of points with known edges on a heightmap whose origin is not zero and whose height is
    // 0, 1 and 2 m short of a multiple of the 3 m block, so that an image anchored to the wrong edge shows up.

    const X0: f64 = 1000.0;
    const Y0: f64 = 5000.0;
    const WIDTH_M: usize = 102;

    struct Scene {
        yellow: GrayImage,
        green: GrayImage,
        undergrowth_bit: GrayImage,
        /// first and last row of undergrowth.png that carry stripes, in metres from the top of the image
        undergrowth_rows_m: (f64, f64),
        /// top-left corner of the images, as written to vegetation.pgw
        corner: (f64, f64),
    }

    fn point(x: f64, y: f64, z: f32, classification: u8, returns: (u8, u8)) -> XyzRecord {
        XyzRecord {
            x: X0 + x,
            y: Y0 + y,
            z,
            classification,
            number_of_returns: returns.0,
            return_number: returns.1,
            ..Default::default()
        }
    }

    /// Runs `makevege` on a flat heightmap of 2 m cells, `WIDTH_M` wide and `height_m` high, with one lattice of
    /// points per metre given by `at(x, y)` (the centre of each square metre).
    fn scene(height_m: usize, at: impl Fn(f64, f64) -> Vec<XyzRecord>) -> Scene {
        // every setting the scenes depend on is fixed here, whatever the pullauta.ini of the working directory says
        let mut config = Config::load_or_create_default().unwrap();
        config.vege_bitmode = true;
        config.greendetectsize = 3.0;
        config.vegezoffset = 0.0;
        config.vegethin = 0;
        config.scalefactor = 1.0;
        config.addition = 0;
        config.med = 0;
        config.med2 = 0;
        config.medyellow = 0;
        config.proceed_yellows = false;
        config.uglimit = 0.35;
        config.uglimit2 = 0.56;
        config.yellowheight = 0.9;
        config.yellowthreshold = 0.9;
        config.yellowfirstlast = 1;
        config.greenground = 0.9;
        config.greenhigh = 2.0;
        config.topweight = 0.8;
        config.pointvolumefactor = 0.1;
        config.pointvolumeexponent = 1.0;
        config.firstandlastreturnasground = 3;
        config.firstandlastfactor = 1.0;
        config.lastfactor = 1.0;
        config.zones = vec![Zone {
            low: 1.0,
            high: 2.65,
            roof: 99.0,
            factor: 1.0,
        }];
        config.thresholds = vec![(0.2, 99.0, 0.1)];
        config.greenshades = vec![0.2, 0.35, 0.5, 0.7, 1.3, 2.6, 4.0];
        config.buildings = 0;
        config.water = 0;
        config.waterele = -999.0;
        let fs = MemoryFileSystem::new();
        let folder = Path::new("vegetation-alignment-test");
        fs.create_dir_all(folder).unwrap();
        HeightMap {
            xoffset: X0,
            yoffset: Y0,
            scale: 2.0,
            grid: Vec2D::new(WIDTH_M / 2, height_m / 2, 0.0),
        }
        .to_file(&fs, folder.join("xyz2.hmap"))
        .unwrap();
        let mut writer = XyzInternalWriter::new(fs.create(folder.join("xyztemp.xyz.bin")).unwrap());
        for i in 0..WIDTH_M {
            for j in 0..height_m {
                writer
                    .write_records(&at(i as f64 + 0.5, j as f64 + 0.5))
                    .unwrap();
            }
        }
        drop(writer.finish().unwrap());
        makevege(&fs, &config, folder).unwrap();

        let pgw: Vec<f64> = fs
            .open(folder.join("vegetation.pgw"))
            .unwrap()
            .lines()
            .map(|line| line.unwrap().trim().parse().unwrap())
            .collect();
        assert_eq!(pgw[..4], [1.0, 0.0, 0.0, -1.0]);
        let mask = |name: &str| {
            let mut image = fs.read_image_png(folder.join(name)).unwrap().to_luma8();
            // everything that is not the white background is drawn
            image
                .pixels_mut()
                .for_each(|p| p.0[0] = u8::from(p.0[0] != 255));
            image
        };
        let stripes = fs
            .read_image_png(folder.join("undergrowth.png"))
            .unwrap()
            .to_rgba8();
        let striped: Vec<u32> = (0..stripes.height())
            .filter(|&row| (0..stripes.width()).any(|col| stripes.get_pixel(col, row).0[3] != 0))
            .collect();
        // undergrowth.png has its own resolution and world file
        let ug_pgw: Vec<f64> = fs
            .open(folder.join("undergrowth.pgw"))
            .unwrap()
            .lines()
            .map(|line| line.unwrap().trim().parse().unwrap())
            .collect();
        assert_eq!((ug_pgw[4], ug_pgw[5]), (pgw[4], pgw[5]));
        let to_m = |row: Option<&u32>| row.map_or(f64::NAN, |&row| row as f64 * -ug_pgw[3]);
        Scene {
            undergrowth_rows_m: (to_m(striped.first()), to_m(striped.last())),
            yellow: mask("yellow.png"),
            green: mask("greens.png"),
            undergrowth_bit: fs
                .read_image_png(folder.join("undergrowth_bit.png"))
                .unwrap()
                .to_luma8(),
            corner: (pgw[4], pgw[5]),
        }
    }

    /// World bounding box (min x, min y, max x, max y) of the drawn pixels, relative to the scene origin. The
    /// corner in the pgw file is the top-left corner of the top-left pixel, as render.rs and `watercells` use it.
    fn drawn_extent(image: &GrayImage, corner: (f64, f64)) -> (f64, f64, f64, f64) {
        let mut extent = (f64::MAX, f64::MAX, f64::MIN, f64::MIN);
        for (col, row, p) in image.enumerate_pixels() {
            if p.0[0] != 0 {
                let (x, y) = (corner.0 - X0 + col as f64, corner.1 - Y0 - row as f64);
                extent = (
                    extent.0.min(x),
                    extent.1.min(y - 1.0),
                    extent.2.max(x + 1.0),
                    extent.3.max(y),
                );
            }
        }
        assert!(extent.0 < extent.2, "nothing was drawn");
        extent
    }

    fn centre(extent: (f64, f64, f64, f64)) -> (f64, f64) {
        ((extent.0 + extent.2) / 2.0, (extent.1 + extent.3) / 2.0)
    }

    fn inside(x: f64, y: f64, block: (f64, f64, f64, f64)) -> bool {
        x >= block.0 && x < block.2 && y >= block.1 && y < block.3
    }

    #[test]
    fn yellow_is_drawn_where_the_open_ground_is() {
        // open ground in a block of whole 3 m cells, forest everywhere else
        let open = (30.0, 30.0, 60.0, 60.0);
        for height_m in [102, 104, 106] {
            let s = scene(height_m, |x, y| {
                if inside(x, y, open) {
                    vec![point(x, y, 0.0, 2, (1, 1))]
                } else {
                    vec![point(x, y, 10.0, 1, (2, 1))]
                }
            });
            assert_eq!(s.corner, (X0, Y0 + height_m as f64));
            let drawn = drawn_extent(&s.yellow, s.corner);
            // a 6 m window is yellow when it is open: the windows fully inside the block, i.e. the block less 1.5 m
            // on every side, drawn as 3 m squares on a 1 m raster (so half a metre of rounding is left)
            let (cx, cy) = centre(drawn);
            assert!(
                (cx - 45.0).abs() <= 0.5 && (cy - 45.0).abs() <= 0.5,
                "height {height_m}: yellow {drawn:?} is not centred on the open block {open:?}"
            );
            assert_eq!(
                (drawn.2 - drawn.0, drawn.3 - drawn.1),
                (27.0, 27.0),
                "height {height_m}: size of the yellow area"
            );
        }
    }

    #[test]
    fn green_is_drawn_where_the_undergrowth_is() {
        // returns at 2 m above the ground in a block of whole 3 m cells, bare ground everywhere else
        let thicket = (30.0, 36.0, 60.0, 66.0);
        for height_m in [102, 104, 106] {
            let s = scene(height_m, |x, y| {
                let mut points = vec![point(x, y, 0.0, 2, (2, 2))];
                if inside(x, y, thicket) {
                    points.push(point(x, y, 2.0, 1, (2, 1)));
                    points.push(point(x, y, 2.0, 1, (2, 1)));
                }
                points
            });
            assert_eq!(
                drawn_extent(&s.green, s.corner),
                thicket,
                "height {height_m}: green against the thicket"
            );
        }
    }

    #[test]
    fn undergrowth_is_drawn_from_the_top_of_the_heightmap() {
        for height_m in [102, 104, 106] {
            // low vegetation in the 18 m undergrowth cell [18, 36) x [18, 36), marked around its corner (18, 18)
            let s = scene(height_m, |x, y| {
                if inside(x, y, (18.0, 18.0, 36.0, 36.0)) {
                    vec![point(x, y, 0.6, 1, (1, 1))]
                } else {
                    vec![point(x, y, 0.0, 2, (1, 1))]
                }
            });
            let rows: Vec<u32> = (0..s.undergrowth_bit.height())
                .filter(|&row| s.undergrowth_bit.get_pixel(18, row).0[0] != 0)
                .collect();
            assert!(!rows.is_empty(), "height {height_m}: no undergrowth mark");
            let middle = (rows[0] + rows[rows.len() - 1]) as f64 / 2.0;
            assert_eq!(
                s.corner.1 - Y0 - middle,
                18.0,
                "height {height_m}: undergrowth mark at rows {}..={}",
                rows[0],
                rows[rows.len() - 1]
            );
            // the stripes of undergrowth.png are drawn 9 m up and down from the same point
            let (first, last) = s.undergrowth_rows_m;
            let stripes = s.corner.1 - Y0 - (first + last) / 2.0;
            assert!(
                (stripes - 18.0).abs() <= 0.5,
                "height {height_m}: undergrowth stripes around {stripes} m, rows {first}..{last} m"
            );
        }
    }
}
