use anyhow::Context;
use log::info;
use rayon::prelude::*;
use rustc_hash::FxHashMap as HashMap;
use std::error::Error;
use std::path::Path;

use crate::config::Config;
use crate::constants::{CONTOUR_CORNER_SNAP_M, ELEVATION_SNAP_M};
use crate::geometry::{BinaryDxf, Bounds, Classification, Point2, Polylines};
use crate::io::fs::FileSystem;
use crate::io::heightmap::{HeightMap, snap_off_contour};
use crate::io::xyz::{PointRecords, XyzInternalReader, XyzRecord};
use crate::plan::Rect;
use crate::raster_limits::RasterSize;
use crate::vec2d::Vec2D;

#[derive(Clone, Copy, Debug)]
pub(crate) struct PointBounds {
    pub xmin: f64,
    pub xmax: f64,
    pub ymin: f64,
    pub ymax: f64,
    pub count: usize,
    pub invalid: bool,
}

impl Default for PointBounds {
    fn default() -> Self {
        Self {
            xmin: f64::MAX,
            xmax: f64::MIN,
            ymin: f64::MAX,
            ymax: f64::MIN,
            count: 0,
            invalid: false,
        }
    }
}

impl PointBounds {
    pub fn add(&mut self, x: f64, y: f64, z: f32) {
        self.invalid |= !(x.is_finite() && y.is_finite() && z.is_finite());
        self.count = self.count.saturating_add(1);
        if self.xmin > x {
            self.xmin = x;
        }
        if self.xmax < x {
            self.xmax = x;
        }
        if self.ymin > y {
            self.ymin = y;
        }
        if self.ymax < y {
            self.ymax = y;
        }
    }
    pub fn merge(&mut self, other: Self) {
        self.invalid |= other.invalid;
        self.count = self.count.saturating_add(other.count);
        if self.xmin > other.xmin {
            self.xmin = other.xmin;
        }
        if self.xmax < other.xmax {
            self.xmax = other.xmax;
        }
        if self.ymin > other.ymin {
            self.ymin = other.ymin;
        }
        if self.ymax < other.ymax {
            self.ymax = other.ymax;
        }
    }

    pub(crate) fn validate_expected(
        self,
        expected: &Rect,
        scale: f64,
        input: &Path,
    ) -> anyhow::Result<()> {
        anyhow::ensure!(
            !self.invalid,
            "point cloud contains non-finite coordinates or elevation"
        );
        if self.count == 0
            || (self.xmin >= expected.minx
                && self.xmax <= expected.maxx
                && self.ymin >= expected.miny
                && self.ymax <= expected.maxy)
        {
            return Ok(());
        }
        let actual = Rect::new(self.xmin, self.ymin, self.xmax, self.ymax);
        let overrun = (expected.minx - self.xmin)
            .max(self.xmax - expected.maxx)
            .max(expected.miny - self.ymin)
            .max(self.ymax - expected.maxy);
        // Allow minor metadata discrepancies in processing coordinate units. The
        // actual dimensions still go through the raster limits before allocation.
        const HEADER_WARNING_MARGIN: f64 = 1.0;
        if overrun <= HEADER_WARNING_MARGIN {
            log::warn!(
                "{}: point cloud XY bounds {actual:?} outside expected LAS bounds {expected:?} by {overrun:.6} coordinate units",
                input.display()
            );
            return Ok(());
        }
        let request = ground_grid(scale, &actual).and_then(|(_, _, size)| {
            let (cells, bytes) = size.estimate(GROUND_BYTES_PER_CELL)?;
            Ok(format!(
                "{} x {} cells, {cells} total, {bytes} estimated bytes",
                size.width, size.height
            ))
        });
        let request =
            request.unwrap_or_else(|error| format!("unrepresentable dimensions ({error:#})"));
        anyhow::bail!(
            "point cloud XY bounds {actual:?} outside expected LAS bounds {expected:?}; heightmap at grid spacing {scale} would require {request}"
        );
    }
}

pub(crate) const REUSABLE_POINT_MAX_BYTES: u64 = 512 * 1024 * 1024;

/// Keep a point cloud for a later pass only when the copy stays within 512 MiB.
pub(crate) fn reusable_point_capacity(count: u64) -> Option<usize> {
    let bytes = count.saturating_mul(size_of::<XyzRecord>() as u64);
    if bytes == 0 || bytes > REUSABLE_POINT_MAX_BYTES || count > usize::MAX as u64 {
        None
    } else {
        Some(count as usize)
    }
}

/// Ground and water averages for one heightmap cell size.
struct GroundAccumulator {
    avg_alt: Vec2D<f64>,
    counts: Vec<u32>,
    xmin: f64,
    ymin: f64,
    scale: f64,
    grid_height: usize,
}

const GROUND_BYTES_PER_CELL: u64 = (size_of::<f64>() + size_of::<u32>()) as u64;

fn ground_grid(scale: f64, bounds: &Rect) -> anyhow::Result<(f64, f64, RasterSize)> {
    anyhow::ensure!(
        scale.is_finite() && scale > 0.0,
        "heightmap scale must be finite and positive"
    );
    let xmin = (bounds.minx / scale).floor() * scale;
    let ymin = (bounds.miny / scale).floor() * scale;
    let xmax = (bounds.maxx / scale).ceil() * scale;
    let ymax = (bounds.maxy / scale).ceil() * scale;
    let size = RasterSize::from_dimensions(
        ((xmax - xmin) / scale).floor() + 1.0,
        ((ymax - ymin) / scale).floor() + 1.0,
    )?;
    Ok((xmin, ymin, size))
}

impl GroundAccumulator {
    fn new(config: &Config, scale: f64, bounds: Rect) -> anyhow::Result<Self> {
        let (xmin, ymin, size) = ground_grid(scale, &bounds)
            .with_context(|| format!("heightmap bounds {bounds:?}, grid spacing {scale}"))?;
        let bytes = size
            .validate(config, "heightmap", GROUND_BYTES_PER_CELL)
            .with_context(|| format!("heightmap bounds {bounds:?}, grid spacing {scale}"))?;
        bounds.validate(config.raster_max_extent).with_context(|| {
            format!(
                "heightmap raster {} x {}, {bytes} estimated bytes, grid spacing {scale}",
                size.width, size.height
            )
        })?;
        let w = size.width;
        let grid_height = size.height;
        let cells = w * grid_height;

        let avg_alt = Vec2D::try_new(w, grid_height, 0.0)?;
        let mut counts = Vec::<u32>::new();
        counts
            .try_reserve_exact(cells)
            .map_err(|error| anyhow::anyhow!(error.to_string()))?;
        counts.resize(cells, 0);
        Ok(Self {
            avg_alt,
            counts,
            xmin,
            ymin,
            scale,
            grid_height,
        })
    }

    fn add(&mut self, water_class: u8, record: &XyzRecord) -> anyhow::Result<()> {
        if record.classification == 2 || record.classification == water_class {
            let idx_x = heightmap_grid_index(record.x, self.xmin, self.scale, self.avg_alt.width());
            let idx_y =
                heightmap_grid_index(record.y, self.ymin, self.scale, self.avg_alt.height());
            let cell = idx_x * self.grid_height + idx_y;
            self.avg_alt[(idx_x, idx_y)] += record.z as f64;
            self.counts[cell] = self.counts[cell]
                .checked_add(1)
                .ok_or_else(|| anyhow::anyhow!("heightmap cell count overflow"))?;
        }
        Ok(())
    }

    fn finish(mut self) -> HeightMap {
        for x in 0..self.avg_alt.width() {
            for y in 0..self.grid_height {
                let count = self.counts[x * self.grid_height + y];
                if count > 0 {
                    self.avg_alt[(x, y)] /= count as f64;
                } else {
                    self.avg_alt[(x, y)] = f64::NAN;
                }
            }
        }
        drop(self.counts);
        interpolate_altitude_gaps(&mut self.avg_alt);
        fill_nan_values(&mut self.avg_alt);
        HeightMap {
            xoffset: self.xmin,
            yoffset: self.ymin,
            scale: self.scale,
            grid: self.avg_alt,
        }
    }
}

/// Create a heightmap from a point cloud file.
///
/// Loads all the points and uses those that are classified as ground or water to create a heightmap using averages.
pub fn xyz2heightmap(
    fs: &impl FileSystem,
    config: &Config,
    tmpfolder: &Path,
    xyzfilein: &str, // this should be point cloud in
) -> Result<HeightMap, Box<dyn Error>> {
    Ok(xyz2heightmap_with_bounds(
        fs, config, tmpfolder, xyzfilein, None,
    )?)
}

/// Heightmap from points already in memory. `bounds` is the same extent the file reader would use.
pub(crate) fn heightmap_from_points(
    config: &Config,
    points: PointRecords<'_>,
    bounds: Option<PointBounds>,
) -> anyhow::Result<HeightMap> {
    let scale = 2.0 * config.scalefactor;
    if !(scale.is_finite() && scale > 0.0) {
        anyhow::bail!("heightmap scale must be finite and positive");
    }
    let (xmin, xmax, ymin, ymax, count) = match bounds {
        Some(bounds) => {
            if bounds.invalid {
                anyhow::bail!("point cloud contains non-finite coordinates or elevation");
            }
            (
                bounds.xmin,
                bounds.xmax,
                bounds.ymin,
                bounds.ymax,
                bounds.count,
            )
        }
        None => {
            let mut scanned = PointBounds::default();
            for record in points.iter() {
                scanned.add(record.x, record.y, record.z);
            }
            if scanned.invalid {
                anyhow::bail!("point cloud contains non-finite coordinates or elevation");
            }
            (
                scanned.xmin,
                scanned.xmax,
                scanned.ymin,
                scanned.ymax,
                scanned.count,
            )
        }
    };
    if count == 0 {
        anyhow::bail!("point cloud contains no points");
    }
    let mut ground = GroundAccumulator::new(config, scale, Rect::new(xmin, ymin, xmax, ymax))?;
    for record in points.iter() {
        ground.add(config.water_class, record)?;
    }
    Ok(ground.finish())
}

pub(crate) fn xyz2heightmap_with_bounds(
    fs: &impl FileSystem,
    config: &Config,
    tmpfolder: &Path,
    xyzfilein: &str,
    bounds: Option<PointBounds>,
) -> anyhow::Result<HeightMap> {
    info!("Generating heightmap...");
    let scale = 2.0 * config.scalefactor;
    if !(scale.is_finite() && scale > 0.0) {
        anyhow::bail!("heightmap scale must be finite and positive");
    }

    // read all points to find the bounding box
    let mut xmin: f64 = f64::MAX;
    let mut xmax: f64 = f64::MIN;

    let mut ymin: f64 = f64::MAX;
    let mut ymax: f64 = f64::MIN;

    let mut point_count = 0usize;

    let profile = std::env::var_os("PULLAUTA_PROFILE_HEIGHTMAP").is_some();
    let bounds_started = profile.then(web_time::Instant::now);

    let xyz_file_in = tmpfolder.join(xyzfilein);
    if let Some(bounds) = bounds {
        if bounds.invalid {
            anyhow::bail!("point cloud contains non-finite coordinates or elevation");
        }
        xmin = bounds.xmin;
        xmax = bounds.xmax;
        ymin = bounds.ymin;
        ymax = bounds.ymax;
        point_count = bounds.count;
    } else {
        let mut reader = XyzInternalReader::new(fs.open(&xyz_file_in)?)?;
        while let Some(chunk) = reader.next_chunk()? {
            for r in chunk {
                let x: f64 = r.x;
                let y: f64 = r.y;
                let h: f64 = r.z as f64;
                if !(x.is_finite() && y.is_finite() && h.is_finite()) {
                    anyhow::bail!("point cloud contains non-finite coordinates or elevation");
                }
                point_count = point_count
                    .checked_add(1)
                    .ok_or_else(|| anyhow::anyhow!("point cloud record count overflow"))?;

                if xmin > x {
                    xmin = x;
                }

                if xmax < x {
                    xmax = x;
                }

                if ymin > y {
                    ymin = y;
                }

                if ymax < y {
                    ymax = y;
                }
            }
        }
        drop(reader);
    }
    if let Some(started) = bounds_started {
        log::debug!(
            "[heightmap profile] bounds points={} elapsed={:.3?}",
            point_count,
            started.elapsed()
        );
    }
    if point_count == 0 {
        anyhow::bail!("point cloud contains no points");
    }

    let mut ground = GroundAccumulator::new(config, scale, Rect::new(xmin, ymin, xmax, ymax))?;

    let accumulation_started = profile.then(web_time::Instant::now);
    let mut reader = XyzInternalReader::new(fs.open(&xyz_file_in)?)?;

    while let Some(chunk) = reader.next_chunk()? {
        for record in chunk {
            ground.add(config.water_class, record)?;
        }
    }

    drop(reader);
    if let Some(started) = accumulation_started {
        log::debug!(
            "[heightmap profile] accumulation elapsed={:.3?}",
            started.elapsed()
        );
    }

    Ok(ground.finish())
}

/// Interpolate missing values in scan order using the nearest already-available value on the
/// left/up and the nearest original value on the right/down. The directional state preserves the
/// existing cascading behavior while avoiding a search across the grid for every missing cell.
fn interpolate_altitude_gaps(grid: &mut Vec2D<f64>) {
    let (width, height) = (grid.width(), grid.height());
    if width == 0 || height == 0 {
        return;
    }

    let mut next_x = vec![width; height];
    for y in 0..height {
        for x in (0..width).rev() {
            if !grid[(x, y)].is_nan() {
                next_x[y] = x;
            }
        }
    }

    let mut left = vec![None; height];
    // Reused for every column. Reset first: a gap inherits the next known row,
    // and a stale index from the previous column would point at the wrong one.
    let mut next_y = vec![height; height];
    for x in 0..width {
        next_y.fill(height);
        for y in (0..height).rev() {
            if !grid[(x, y)].is_nan() {
                next_y[y] = y;
            } else if y + 1 < height {
                next_y[y] = next_y[y + 1];
            }
        }

        let mut above = None;
        for y in 0..height {
            if grid[(x, y)].is_nan() {
                let mut val1 = f64::NAN;
                let mut val2 = f64::NAN;

                if let (Some((i1, left_value)), i2) = (left[y], next_x[y])
                    && i2 < width
                {
                    let right_value = grid[(i2, y)];
                    val1 = ((i2 - x) as f64 * left_value + (x - i1) as f64 * right_value)
                        / (i2 - i1) as f64;
                }

                if let (Some((j1, above_value)), j2) = (above, next_y[y])
                    && j2 < height
                {
                    let below_value = grid[(x, j2)];
                    val2 = ((j2 - y) as f64 * above_value + (y - j1) as f64 * below_value)
                        / (j2 - j1) as f64;
                }

                if !val1.is_nan() && !val2.is_nan() {
                    grid[(x, y)] = (val1 + val2) / 2.0;
                } else if !val1.is_nan() {
                    grid[(x, y)] = val1;
                } else if !val2.is_nan() {
                    grid[(x, y)] = val2;
                }
            }

            let value = grid[(x, y)];
            if !value.is_nan() {
                left[y] = Some((x, value));
                above = Some((y, value));
            }

            if next_x[y] == x {
                next_x[y] = (x + 1..width)
                    .find(|&candidate| !grid[(candidate, y)].is_nan())
                    .unwrap_or(width);
            }
        }
    }
}

/// Fill remaining gaps using a synchronous, distance-weighted neighborhood.
///
/// Every pass reads the grid as it existed at the start of the pass. This is
/// important: updating cells while scanning would make the result depend on
/// scan direction and create plateaus along rows or columns.
fn fill_nan_values(grid: &mut Vec2D<f64>) {
    const NEIGHBOR_OFFSETS: [(isize, isize, f64); 8] = [
        (-1, -1, 0.7071067811865475),
        (-1, 0, 1.0),
        (-1, 1, 0.7071067811865475),
        (0, -1, 1.0),
        (0, 1, 1.0),
        (1, -1, 0.7071067811865475),
        (1, 0, 1.0),
        (1, 1, 0.7071067811865475),
    ];

    // Cells still missing after the linear pass. Writes are applied after each
    // full pass, so a cell never observes a neighbor filled in the same pass.
    let mut pending = Vec::new();
    for x in 0..grid.width() {
        for y in 0..grid.height() {
            if grid[(x, y)].is_nan() {
                pending.push((x, y));
            }
        }
    }

    let mut filled = Vec::new();
    while !pending.is_empty() {
        filled.clear();
        for &(x, y) in &pending {
            let mut weighted_sum = 0.0;
            let mut total_weight = 0.0;
            for &(dx, dy, weight) in &NEIGHBOR_OFFSETS {
                let neighbor_x = x as isize + dx;
                let neighbor_y = y as isize + dy;
                if neighbor_x < 0
                    || neighbor_y < 0
                    || neighbor_x >= grid.width() as isize
                    || neighbor_y >= grid.height() as isize
                {
                    continue;
                }

                let value = grid[(neighbor_x as usize, neighbor_y as usize)];
                if !value.is_nan() {
                    weighted_sum += value * weight;
                    total_weight += weight;
                }
            }

            if total_weight > 0.0 {
                filled.push((x, y, weighted_sum / total_weight));
            }
        }

        if filled.is_empty() {
            break;
        }

        let mut filled_index = 0;
        let mut kept = 0;
        for read in 0..pending.len() {
            if filled_index < filled.len()
                && pending[read].0 == filled[filled_index].0
                && pending[read].1 == filled[filled_index].1
            {
                let (x, y, value) = filled[filled_index];
                grid[(x, y)] = value;
                filled_index += 1;
            } else {
                pending[kept] = pending[read];
                kept += 1;
            }
        }
        pending.truncate(kept);
    }
}

/// Map a world coordinate to a heightmap cell index.
///
/// Karttapullautin uses nearest-cell rounding (+ 0.5). For points exactly on
/// (or within floating-point noise of) the aligned xmax/ymax edge this can
/// produce idx == width/height, which panics in [Vec2D] indexing. Clamp to
/// the last valid cell instead.
fn heightmap_grid_index(v: f64, vmin: f64, scale: f64, n: usize) -> usize {
    let idx = ((v - vmin) / scale + 0.5) as usize;
    idx.min(n.saturating_sub(1))
}

/// Creates contour lines from a heightmap.
pub fn heightmap2contours(
    fs: &impl FileSystem,
    tmpfolder: &Path,
    cinterval: f64,
    heightmap: &HeightMap,
    dxffile: &str,
    output_dxf: bool,
) -> Result<(), Box<dyn Error>> {
    info!("Generating curves...");
    let polylines = grid2contours(&heightmap.grid, cinterval)?;

    let xmin = heightmap.xoffset;
    let ymin = heightmap.yoffset;
    let xmax = heightmap.maxx();
    let ymax = heightmap.maxy();
    let size = heightmap.scale;

    // convert the polylines to our internal binary dxf format,
    // including some thinning of the lines
    let mut lines = Polylines::new();
    for polyline in polylines.into_iter() {
        lines.push(
            polyline
                .iter()
                .enumerate()
                .filter_map(|(i, (x, y))| {
                    // original logic for some kind of "thinning" of the lines
                    let ii = i + 1;
                    let ldata = polyline.len() - 1;
                    if ii > 5 && ii < ldata - 5 && ldata > 12 && ii % 2 == 0 {
                        return None; // skip this point
                    }

                    // scale the points to world coordinates
                    let x: f64 = x * size + xmin;
                    let y: f64 = y * size + ymin;

                    Some(Point2 { x, y })
                })
                .collect::<Vec<_>>(),
            Classification::ContourSimple,
        );
    }
    let dxf = BinaryDxf::new(Bounds::new(xmin, xmax, ymin, ymax), vec![lines.into()]);

    // write to disk
    let mut f = fs.create(tmpfolder.join(dxffile))?;
    dxf.to_writer(&mut f)?;

    if output_dxf {
        let dxf_name = dxffile
            .strip_suffix(".bin")
            .ok_or("DXF binary output name must end with .bin")?;
        dxf.to_dxf(&mut fs.create(tmpfolder.join(dxf_name))?)?;
    }

    info!("Done");

    Ok(())
}

/// Inner function to generate contours from a heightmap.
/// Returns a vector of polylines, each represented as a vector of (x, y) tuples in
/// grid-coordinates.
/// For now the returned polylines are not annotated with their height.
///
/// Elevations that land on a contour are nudged while reading. Contour levels are
/// independent, so they are traced together and concatenated in level order.
pub fn grid2contours(
    heightmap: &Vec2D<f64>,
    cinterval: f64,
) -> anyhow::Result<Vec<Vec<(f64, f64)>>> {
    anyhow::ensure!(
        cinterval.is_finite() && cinterval > 0.0,
        "contour interval must be a finite positive number"
    );

    // compute hmin and hmax
    let mut hmin: f64 = f64::MAX;
    let mut hmax: f64 = f64::MIN;
    for (_, _, h) in heightmap.iter() {
        let h = elevation_snap(h, cinterval);
        if h < hmin {
            hmin = h;
        }
        if h > hmax {
            hmax = h;
        }
    }

    let v = cinterval;

    // we start at the first level that is above hmin (anything below that will just have empty contours)
    let mut levels = Vec::<f64>::new();
    let mut level: f64 = (hmin / v).ceil() * v;
    while level < hmax {
        levels.push(level);
        level += v;
    }

    // Bucket the cells by the levels they can cross, so that each level only visits its own cells
    // (in the same i, j order as a full scan would) instead of the whole grid.
    let height = heightmap.height();
    let buckets = contour_buckets(heightmap, &levels, v);

    let per_level: Vec<Vec<Vec<(f64, f64)>>> = levels
        .par_iter()
        .zip(buckets.par_iter())
        .map(|(&level, cells)| trace_contour_level(heightmap, level, v, cells, height))
        .collect();
    let mut polylines = Vec::<Vec<(f64, f64)>>::new();
    for lines in per_level {
        polylines.extend(lines);
    }

    Ok(polylines)
}

fn elevation_snap(ele: f64, interval: f64) -> f64 {
    snap_off_contour(ele, interval, ELEVATION_SNAP_M)
}

fn corner_snap(ele: f64, interval: f64) -> f64 {
    snap_off_contour(ele, interval, CONTOUR_CORNER_SNAP_M)
}

fn contour_buckets(grid: &Vec2D<f64>, levels: &[f64], interval: f64) -> Vec<Vec<u32>> {
    let (width, height) = (grid.width(), grid.height());
    let rows = width.saturating_sub(1);
    if rows == 0 || height < 2 || levels.is_empty() {
        return vec![Vec::new(); levels.len()];
    }
    let workers = rayon::current_num_threads().max(1).min(rows);
    let rows_per_worker = rows.div_ceil(workers);
    let partials: Vec<Vec<Vec<u32>>> = (0..workers)
        .into_par_iter()
        .map(|worker| {
            let start = worker * rows_per_worker;
            let end = (start + rows_per_worker).min(rows);
            let mut local = vec![Vec::new(); levels.len()];
            for i in start..end {
                for j in 0..height - 1 {
                    let corners = [
                        elevation_snap(grid[(i, j)], interval),
                        elevation_snap(grid[(i, j + 1)], interval),
                        elevation_snap(grid[(i + 1, j)], interval),
                        elevation_snap(grid[(i + 1, j + 1)], interval),
                    ];
                    let lo = corners.iter().copied().fold(f64::MAX, f64::min);
                    let hi = corners.iter().copied().fold(f64::MIN, f64::max);
                    // a cell is skipped at a level when all corners are below or all above it
                    let first = levels.partition_point(|&level| level < lo);
                    let last = levels.partition_point(|&level| level <= hi);
                    let cell = (i * height + j) as u32;
                    for bucket in &mut local[first..last] {
                        bucket.push(cell);
                    }
                }
            }
            local
        })
        .collect();
    let mut buckets = vec![Vec::new(); levels.len()];
    for local in partials {
        for (bucket, cells) in buckets.iter_mut().zip(local) {
            bucket.extend(cells);
        }
    }
    buckets
}

fn trace_contour_level(
    heightmap: &Vec2D<f64>,
    level: f64,
    v: f64,
    cells: &[u32],
    height: usize,
) -> Vec<Vec<(f64, f64)>> {
    let mut polylines = Vec::<Vec<(f64, f64)>>::new();
    let mut obj = Vec::<(i64, i64, u8)>::new();
    let mut curves: HashMap<(i64, i64, u8), (i64, i64)> = HashMap::default();

    // iterate over the "corners" of the grid that this level can cross
    for &cell in cells {
        let (i, j) = (cell as usize / height, cell as usize % height);
        {
            let mut a = elevation_snap(heightmap[(i, j)], v);
            let mut b = elevation_snap(heightmap[(i, j + 1)], v);
            let mut c = elevation_snap(heightmap[(i + 1, j)], v);
            let mut d = elevation_snap(heightmap[(i + 1, j + 1)], v);

            // if all corners are below or above the level, skip
            if a < level && b < level && c < level && d < level
                || a > level && b > level && c > level && d > level
            {
                continue;
            }

            a = corner_snap(a, v);
            b = corner_snap(b, v);
            c = corner_snap(c, v);
            d = corner_snap(d, v);

            if a < b {
                if level < b && level > a {
                    let x1: f64 = i as f64;
                    let y1: f64 = j as f64 + (level - a) / (b - a);
                    if level > c {
                        let x2: f64 = i as f64 + (b - level) / (b - c);
                        let y2: f64 = j as f64 + (level - c) / (b - c);
                        check_obj_in(&mut obj, &mut curves, x1, x2, y1, y2);
                    } else if level < c {
                        let x2: f64 = i as f64 + (level - a) / (c - a);
                        let y2: f64 = j as f64;
                        check_obj_in(&mut obj, &mut curves, x1, x2, y1, y2);
                    }
                }
            } else if b < a && level < a && level > b {
                let x1: f64 = i as f64;
                let y1: f64 = j as f64 + (a - level) / (a - b);
                if level < c {
                    let x2: f64 = i as f64 + (level - b) / (c - b);
                    let y2: f64 = j as f64 + (c - level) / (c - b);
                    check_obj_in(&mut obj, &mut curves, x1, x2, y1, y2);
                } else if level > c {
                    let x2: f64 = i as f64 + (a - level) / (a - c);
                    let y2: f64 = j as f64;
                    check_obj_in(&mut obj, &mut curves, x1, x2, y1, y2);
                }
            }

            if a < c {
                if level < c && level > a {
                    let x1: f64 = i as f64 + (level - a) / (c - a);
                    let y1: f64 = j as f64;
                    if level > b {
                        let x2: f64 = i as f64 + (level - b) / (c - b);
                        let y2: f64 = j as f64 + (c - level) / (c - b);
                        check_obj_in(&mut obj, &mut curves, x1, x2, y1, y2);
                    }
                }
            } else if a > c && level < a && level > c {
                let x1: f64 = i as f64 + (a - level) / (a - c);
                let y1: f64 = j as f64;
                if level < b {
                    let x2: f64 = i as f64 + (b - level) / (b - c);
                    let y2: f64 = j as f64 + (level - c) / (b - c);
                    check_obj_in(&mut obj, &mut curves, x1, x2, y1, y2);
                }
            }

            if c < d {
                if level < d && level > c {
                    let x1: f64 = i as f64 + 1.0;
                    let y1: f64 = j as f64 + (level - c) / (d - c);
                    if level < b {
                        let x2: f64 = i as f64 + (b - level) / (b - c);
                        let y2: f64 = j as f64 + (level - c) / (b - c);
                        check_obj_in(&mut obj, &mut curves, x1, x2, y1, y2);
                    } else if level > b {
                        let x2: f64 = i as f64 + (level - b) / (d - b);
                        let y2: f64 = j as f64 + 1.0;
                        check_obj_in(&mut obj, &mut curves, x1, x2, y1, y2);
                    }
                }
            } else if c > d && level < c && level > d {
                let x1: f64 = i as f64 + 1.0;
                let y1: f64 = j as f64 + (c - level) / (c - d);
                if level > b {
                    let x2: f64 = i as f64 + (level - b) / (c - b);
                    let y2: f64 = j as f64 + (c - level) / (c - b);
                    check_obj_in(&mut obj, &mut curves, x1, x2, y1, y2);
                } else if level < b {
                    let x2: f64 = i as f64 + (b - level) / (b - d);
                    let y2: f64 = j as f64 + 1.0;
                    check_obj_in(&mut obj, &mut curves, x1, x2, y1, y2);
                }
            }

            if d < b {
                if level < b && level > d {
                    let x1: f64 = i as f64 + (b - level) / (b - d);
                    let y1: f64 = j as f64 + 1.0;
                    if level > c {
                        let x2: f64 = i as f64 + (b - level) / (b - c);
                        let y2: f64 = j as f64 + (level - c) / (b - c);
                        check_obj_in(&mut obj, &mut curves, x1, x2, y1, y2);
                    }
                }
            } else if b < d && level < d && level > b {
                let x1: f64 = i as f64 + (level - b) / (d - b);
                let y1: f64 = j as f64 + 1.0;
                if level < c {
                    let x2: f64 = i as f64 + (level - b) / (c - b);
                    let y2: f64 = j as f64 + (c - level) / (c - b);
                    check_obj_in(&mut obj, &mut curves, x1, x2, y1, y2);
                }
            }
        }
    }

    for k in obj.iter() {
        if let Some((x, y)) = curves.remove(k) {
            let mut polyline = Vec::<(f64, f64)>::new();
            let (start_x, start_y, _) = *k;
            polyline.push((start_x as f64 / 100.0, start_y as f64 / 100.0));

            let mut res = (start_x, start_y);
            polyline.push((x as f64 / 100.0, y as f64 / 100.0));

            let mut head = (x, y);

            if curves.get(&(head.0, head.1, 1)).is_some_and(|v| *v == res) {
                curves.remove(&(head.0, head.1, 1));
            }
            if curves.get(&(head.0, head.1, 2)).is_some_and(|v| *v == res) {
                curves.remove(&(head.0, head.1, 2));
            }
            loop {
                if curves.get(&(head.0, head.1, 1)).is_some_and(|v| *v != res) {
                    res = head;

                    let (x, y) = *curves.get(&(head.0, head.1, 1)).unwrap();
                    polyline.push((x as f64 / 100.0, y as f64 / 100.0));
                    curves.remove(&(head.0, head.1, 1));

                    head = (x, y);
                    if curves.get(&(head.0, head.1, 1)).is_some_and(|v| *v == res) {
                        curves.remove(&(head.0, head.1, 1));
                    }
                    if curves.get(&(head.0, head.1, 2)).is_some_and(|v| *v == res) {
                        curves.remove(&(head.0, head.1, 2));
                    }
                } else if curves.get(&(head.0, head.1, 2)).is_some_and(|v| *v != res) {
                    res = head;

                    let (x, y) = *curves.get(&(head.0, head.1, 2)).unwrap();
                    polyline.push((x as f64 / 100.0, y as f64 / 100.0));
                    curves.remove(&(head.0, head.1, 2));

                    head = (x, y);
                    if curves.get(&(head.0, head.1, 1)).is_some_and(|v| *v == res) {
                        curves.remove(&(head.0, head.1, 1));
                    }
                    if curves.get(&(head.0, head.1, 2)).is_some_and(|v| *v == res) {
                        curves.remove(&(head.0, head.1, 2));
                    }
                } else {
                    polylines.push(polyline);
                    break;
                }
            }
        }
    }

    polylines
}

fn check_obj_in(
    obj: &mut Vec<(i64, i64, u8)>,
    curves: &mut HashMap<(i64, i64, u8), (i64, i64)>,
    x1: f64,
    x2: f64,
    y1: f64,
    y2: f64,
) {
    // convert the coordinates to integers with 2 decimal places for use as keys
    let x1 = (x1 * 100.0).floor() as i64;
    let x2 = (x2 * 100.0).floor() as i64;
    let y1 = (y1 * 100.0).floor() as i64;
    let y2 = (y2 * 100.0).floor() as i64;

    if x1 != x2 || y1 != y2 {
        let key = (x1, y1, 1);
        if let std::collections::hash_map::Entry::Vacant(entry) = curves.entry(key) {
            entry.insert((x2, y2));
            obj.push(key);
        } else {
            let key = (x1, y1, 2);
            curves.insert(key, (x2, y2));
            obj.push(key);
        }
        let key = (x2, y2, 1);
        if let std::collections::hash_map::Entry::Vacant(entry) = curves.entry(key) {
            entry.insert((x1, y1));
            obj.push(key);
        } else {
            let key = (x2, y2, 2);
            curves.insert(key, (x1, y1));
            obj.push(key);
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::contours;
    use crate::io::fs::{FileSystem, memory::MemoryFileSystem};
    use crate::io::xyz::{XyzInternalWriter, XyzRecord};

    #[test]
    fn prepared_bounds_match_scanned_heightmap_and_reject_invalid_points() {
        let fs = MemoryFileSystem::new();
        let folder = std::path::Path::new("bounds-test");
        fs.create_dir_all(folder).unwrap();
        let config = crate::config::Config::load_or_create_default().unwrap();
        let points = [
            XyzRecord {
                x: -20.0,
                y: -11.0,
                z: 3.0,
                classification: 2,
                ..Default::default()
            },
            XyzRecord {
                x: 12.0,
                y: 10.0,
                z: 5.0,
                classification: 9,
                ..Default::default()
            },
            XyzRecord {
                x: 15.0,
                y: 13.0,
                z: 7.0,
                classification: 1,
                ..Default::default()
            },
        ];
        let mut writer = XyzInternalWriter::new(fs.create(folder.join("points.xyz.bin")).unwrap());
        writer.write_records(&points).unwrap();
        drop(writer.finish().unwrap());
        let mut bounds = contours::PointBounds::default();
        let mut partial = contours::PointBounds::default();
        bounds.add(points[0].x, points[0].y, points[0].z);
        for p in &points[1..] {
            partial.add(p.x, p.y, p.z);
        }
        bounds.merge(partial);
        let scan = contours::xyz2heightmap(&fs, &config, folder, "points.xyz.bin").unwrap();
        let prepared = contours::xyz2heightmap_with_bounds(
            &fs,
            &config,
            folder,
            "points.xyz.bin",
            Some(bounds),
        )
        .unwrap();
        assert_eq!(scan, prepared);
        assert_eq!(
            contours::heightmap_from_points(
                &config,
                contours::PointRecords::Slice(&points),
                Some(bounds),
            )
            .unwrap(),
            scan
        );
        assert_eq!(
            contours::heightmap_from_points(&config, contours::PointRecords::Slice(&points), None)
                .unwrap(),
            scan
        );
        bounds.add(f64::NAN, 0.0, 1.0);
        assert!(
            contours::xyz2heightmap_with_bounds(
                &fs,
                &config,
                folder,
                "points.xyz.bin",
                Some(bounds),
            )
            .is_err()
        );
        assert!(
            contours::xyz2heightmap_with_bounds(
                &fs,
                &config,
                folder,
                "points.xyz.bin",
                Some(Default::default()),
            )
            .is_err()
        );
    }
    use crate::vec2d::Vec2D;

    fn reference_interpolate_altitude_gaps(grid: &mut Vec2D<f64>) {
        let (width, height) = (grid.width(), grid.height());
        for x in 0..width {
            for y in 0..height {
                if !grid[(x, y)].is_nan() {
                    continue;
                }

                let (mut i1, mut i2, mut j1, mut j2) = (x, x, y, y);
                while i1 > 0 && grid[(i1, y)].is_nan() {
                    i1 -= 1;
                }
                while i2 < width - 1 && grid[(i2, y)].is_nan() {
                    i2 += 1;
                }
                while j1 > 0 && grid[(x, j1)].is_nan() {
                    j1 -= 1;
                }
                while j2 < height - 1 && grid[(x, j2)].is_nan() {
                    j2 += 1;
                }

                let mut val1 = f64::NAN;
                let mut val2 = f64::NAN;
                if !grid[(i1, y)].is_nan() && !grid[(i2, y)].is_nan() {
                    val1 = ((i2 - x) as f64 * grid[(i1, y)] + (x - i1) as f64 * grid[(i2, y)])
                        / (i2 - i1) as f64;
                }
                if !grid[(x, j1)].is_nan() && !grid[(x, j2)].is_nan() {
                    val2 = ((j2 - y) as f64 * grid[(x, j1)] + (y - j1) as f64 * grid[(x, j2)])
                        / (j2 - j1) as f64;
                }

                if !val1.is_nan() && !val2.is_nan() {
                    grid[(x, y)] = (val1 + val2) / 2.0;
                } else if !val1.is_nan() {
                    grid[(x, y)] = val1;
                } else if !val2.is_nan() {
                    grid[(x, y)] = val2;
                }
            }
        }
    }

    fn assert_interpolation_matches_reference(mut grid: Vec2D<f64>) {
        let mut expected = grid.clone();
        reference_interpolate_altitude_gaps(&mut expected);
        super::interpolate_altitude_gaps(&mut grid);

        for x in 0..grid.width() {
            for y in 0..grid.height() {
                let actual = grid[(x, y)];
                let expected = expected[(x, y)];
                if expected.is_nan() {
                    assert!(actual.is_nan(), "cell ({x}, {y}): {actual} != NaN");
                } else {
                    assert_eq!(actual.to_bits(), expected.to_bits(), "cell ({x}, {y})");
                }
            }
        }
    }

    #[test]
    fn test_heightmap_grid_index_clamps_edge() {
        let scale = 0.8_f64;
        let vmin = 0.0_f64;
        let n = 10_usize;
        // v = vmin + n*scale => raw idx == n (OOB without clamp).
        let v_edge = vmin + (n as f64) * scale;
        let raw = ((v_edge - vmin) / scale + 0.5) as usize;
        assert_eq!(raw, n);
        assert_eq!(super::heightmap_grid_index(v_edge, vmin, scale, n), n - 1);
        assert_eq!(super::heightmap_grid_index(vmin, vmin, scale, n), 0);
    }

    fn reference_fill_nan_values(grid: &mut Vec2D<f64>) {
        const NEIGHBOR_OFFSETS: [(isize, isize, f64); 8] = [
            (-1, -1, 0.7071067811865475),
            (-1, 0, 1.0),
            (-1, 1, 0.7071067811865475),
            (0, -1, 1.0),
            (0, 1, 1.0),
            (1, -1, 0.7071067811865475),
            (1, 0, 1.0),
            (1, 1, 0.7071067811865475),
        ];
        let mut remaining = grid.iter().filter(|(_, _, value)| value.is_nan()).count();
        let mut previous = grid.clone();
        while remaining > 0 {
            previous.clone_from(grid);
            let mut filled = 0;
            for x in 0..grid.width() {
                for y in 0..grid.height() {
                    if !previous[(x, y)].is_nan() {
                        continue;
                    }
                    let mut weighted_sum = 0.0;
                    let mut total_weight = 0.0;
                    for &(dx, dy, weight) in &NEIGHBOR_OFFSETS {
                        let neighbor_x = x as isize + dx;
                        let neighbor_y = y as isize + dy;
                        if neighbor_x < 0
                            || neighbor_y < 0
                            || neighbor_x >= previous.width() as isize
                            || neighbor_y >= previous.height() as isize
                        {
                            continue;
                        }
                        let value = previous[(neighbor_x as usize, neighbor_y as usize)];
                        if !value.is_nan() {
                            weighted_sum += value * weight;
                            total_weight += weight;
                        }
                    }
                    if total_weight > 0.0 {
                        grid[(x, y)] = weighted_sum / total_weight;
                        filled += 1;
                    }
                }
            }
            if filled == 0 {
                break;
            }
            remaining -= filled;
        }
    }

    #[test]
    fn gap_fill_matches_the_synchronous_copy() {
        let mut seed = Vec2D::new(9, 6, f64::NAN);
        seed[(1, 1)] = 10.0;
        seed[(7, 4)] = 22.5;
        seed[(4, 0)] = 3.0;
        let mut actual = seed.clone();
        let mut expected = seed;
        super::fill_nan_values(&mut actual);
        reference_fill_nan_values(&mut expected);
        for x in 0..actual.width() {
            for y in 0..actual.height() {
                assert_eq!(
                    actual[(x, y)].to_bits(),
                    expected[(x, y)].to_bits(),
                    "cell ({x}, {y})"
                );
            }
        }

        let mut untouched = Vec2D::new(4, 4, 1.5);
        super::fill_nan_values(&mut untouched);
        assert!(untouched.iter().all(|(_, _, value)| value == 1.5));
    }

    #[test]
    fn linear_gap_interpolation_matches_the_scan_reference() {
        for mask in 0u16..(1 << 9) {
            let mut grid = Vec2D::new(3, 3, f64::NAN);
            for x in 0..3 {
                for y in 0..3 {
                    let bit = x * 3 + y;
                    if mask & (1 << bit) != 0 {
                        grid[(x, y)] = (bit as f64 * 3.25) - 7.0;
                    }
                }
            }
            assert_interpolation_matches_reference(grid);
        }

        for &(width, height) in &[(1, 1), (1, 7), (7, 1), (5, 4)] {
            for seed in 0..64usize {
                let mut grid = Vec2D::new(width, height, f64::NAN);
                for x in 0..width {
                    for y in 0..height {
                        let cell = x * height + y;
                        if (cell * 37 + seed * 11) % 7 < 3 {
                            grid[(x, y)] = (cell as f64 * 1.75) - seed as f64;
                        }
                    }
                }
                assert_interpolation_matches_reference(grid);
            }
        }
    }

    #[test]
    fn parallel_contour_levels_match_serial_order() {
        let mut grid = Vec2D::new(6, 5, 0.0);
        for x in 0..grid.width() {
            for y in 0..grid.height() {
                grid[(x, y)] = x as f64 * 0.7 + y as f64 * 0.4;
            }
        }
        let interval = 0.5;
        let parallel = contours::grid2contours(&grid, interval).unwrap();

        let mut hmin = f64::MAX;
        let mut hmax = f64::MIN;
        for (_, _, elevation) in grid.iter() {
            let elevation = super::elevation_snap(elevation, interval);
            hmin = hmin.min(elevation);
            hmax = hmax.max(elevation);
        }
        let mut levels = Vec::new();
        let mut level = (hmin / interval).ceil() * interval;
        while level < hmax {
            levels.push(level);
            level += interval;
        }
        let buckets = super::contour_buckets(&grid, &levels, interval);
        let mut serial = Vec::new();
        for (&level, cells) in levels.iter().zip(&buckets) {
            serial.extend(super::trace_contour_level(
                &grid,
                level,
                interval,
                cells,
                grid.height(),
            ));
        }
        assert!(serial.len() > 1);
        assert_eq!(parallel, serial);
        assert_eq!(parallel, contours::grid2contours(&grid, interval).unwrap());
    }

    #[test]
    fn test_grid2contours_empty() {
        let grid = crate::vec2d::Vec2D::new(5, 5, 0.0);
        let contours = contours::grid2contours(&grid, 1.0).unwrap();
        assert!(
            contours.is_empty(),
            "Expected no contours for a uniform grid"
        );
    }

    #[test]
    fn grid2contours_rejects_invalid_intervals() {
        let grid = crate::vec2d::Vec2D::new(2, 2, 0.0);
        for interval in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            assert!(contours::grid2contours(&grid, interval).is_err());
        }
    }

    #[test]
    fn test_grid2contours_single_contour() {
        let mut grid = crate::vec2d::Vec2D::new(5, 5, 0.0);
        grid[(2, 2)] = 1.1;
        let contours = contours::grid2contours(&grid, 1.0).unwrap();
        println!("Contours: {contours:?}");
        assert_eq!(
            contours.len(),
            1,
            "Expected one contour for a single contour line"
        );
        assert_eq!(contours[0].len(), 7, "Expected contour to have 4 points");
    }

    #[test]
    fn test_grid2contours_single_contour2() {
        let mut grid = crate::vec2d::Vec2D::new(5, 5, 2.0);
        grid[(2, 2)] = 1.1;
        let contours = contours::grid2contours(&grid, 1.0).unwrap();
        println!("Contours: {contours:?}");
        assert_eq!(
            contours.len(),
            1,
            "Expected one contour for a single contour line"
        );
        assert_eq!(contours[0].len(), 7, "Expected contour to have 4 points");
    }
}
