//! Vegetation as polygons: yellow open land and nested greens, from the class grid of the vegetation image.
//!
//! The steps:
//!
//! - the most common class of every 3 m block
//! - water cells (and the gaps between them) are left out
//! - open land is closed over gaps up to 15 m
//! - 4-connected areas smaller than 6 x 6 m are dropped
//! - a green area is drawn in its lightest level, and a denser area on top of it only where it is at least two levels denser (the
//!   polygons are nested)
//! - holes under 36 m2 are filled, the rings are smoothed and simplified, and a denser area is clipped to its parent

use super::features::{PolygonFeature, Props};
use super::mvt::Value;
use super::project::Projection;
use super::raster::{self, BACKGROUND, FIRST_GREEN, Mosaic, OPEN};
use geo::{Area, BooleanOps, Coord, LineString, MultiPolygon, Polygon};
use rayon::prelude::*;

#[derive(Clone, Copy)]
pub struct Params {
    /// size of the grid cells in metres (pixels of the vegetation image)
    pub block: usize,
    /// areas and holes under this many square metres go
    pub min_area: f64,
    /// a denser green is drawn over a lighter one only when it is this many levels denser
    pub min_step: u8,
    pub simplify_m: f64,
    pub smooth_sigma_m: f64,
    pub smooth_step_m: f64,
    /// open land is closed over gaps narrower than this many cells (0 = off)
    pub close_open_cells: usize,
    /// the gaps between water cells that close, in cells
    pub water_close_cells: usize,
}

impl Default for Params {
    fn default() -> Self {
        Self {
            block: 3,
            min_area: 36.0,
            min_step: 2,
            simplify_m: 2.0,
            smooth_sigma_m: 6.0,
            smooth_step_m: 1.5,
            close_open_cells: 5,
            water_close_cells: 9,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Label {
    Open,
    /// the level of the lightest cell of the area (1 = the lightest green)
    Green(u8),
}

struct Emitted {
    label: Label,
    /// cell offset of the component mask in the grid
    ox: usize,
    oy: usize,
    mask: raster::Component,
    parent: Option<usize>,
}

/// The most vertices a parent polygon may have for its children to be clipped to it
const CLIP_MAX_PARENT_VERTICES: usize = 4000;
/// Flush traced areas before their masks and smoothed rings are both retained for the whole mosaic.
const MASK_BATCH_BYTES: usize = 64 * 1024 * 1024;
const MAX_BATCH_POLYGONS: usize = 4096;

/// True when every cell within `margin` cells of the child's mask is in the parent's mask: the smoothed child is then too far from the
/// parent's edge to cross it (smoothing moves an outline by a few metres), so it does not have to be clipped to the parent. The child's
/// mask is part of the parent's by construction, so only the cells near the parent's edge can fail.
fn child_is_deep_inside(child: &Emitted, parent: &Emitted, margin: usize) -> bool {
    // A square dilation is the union of expanded horizontal runs. Test these
    // intervals against the parent without allocating the dilated raster.
    let Some(left) = child.ox.checked_sub(parent.ox + margin) else {
        return false;
    };
    let Some(top) = child.oy.checked_sub(parent.oy + margin) else {
        return false;
    };
    let width = child.mask.w;
    if left + width + 2 * margin > parent.mask.w || top + child.mask.h + 2 * margin > parent.mask.h
    {
        return false;
    }
    for y in 0..child.mask.h {
        let mut x = 0;
        while x < width {
            if !child.mask.mask.contains(y * width + x) {
                x += 1;
                continue;
            }
            let first = x;
            while x < width && child.mask.mask.contains(y * width + x) {
                x += 1;
            }
            for py in top + y..=top + y + 2 * margin {
                let offset = py * parent.mask.w + left;
                if !parent
                    .mask
                    .mask
                    .covers_run(offset + first, offset + x + 2 * margin)
                {
                    return false;
                }
            }
        }
    }
    true
}

/// A mask of the grid (or of a part of it) at an offset
#[cfg(test)]
struct Region {
    ox: usize,
    oy: usize,
    w: usize,
    h: usize,
    mask: Vec<bool>,
}

type PixelRing = Vec<(f64, f64)>;

fn closed_ring(points: impl Iterator<Item = (f64, f64)>) -> PixelRing {
    let mut ring: PixelRing = points.collect();
    if let Some(&first) = ring.first() {
        ring.push(first);
    }
    ring
}

fn ring_area(ring: &[(f64, f64)]) -> f64 {
    let mut s = 0.0;
    for w in ring.windows(2) {
        s += w[0].0 * w[1].1 - w[1].0 * w[0].1;
    }
    s.abs() / 2.0
}

/// Resamples a closed ring every `step` metres and low-pass filters it along its length (a Gaussian of `sigma_m`), which takes the
/// stair steps of the grid out. Rings too short to resample are returned as they are.
fn smooth_ring(ring: &[(f64, f64)], sigma_m: f64, step: f64) -> PixelRing {
    let pts = &ring[..ring.len() - 1];
    let n = pts.len();
    let mut cum = Vec::with_capacity(n + 1);
    cum.push(0.0);
    for i in 0..n {
        let (a, b) = (pts[i], pts[(i + 1) % n]);
        cum.push(cum[i] + (b.0 - a.0).hypot(b.1 - a.1));
    }
    let total = cum[n];
    let samples = (total / step) as usize;
    if samples < 12 {
        return ring.to_vec();
    }
    let mut xs = Vec::with_capacity(samples);
    let mut ys = Vec::with_capacity(samples);
    let mut segment = 0usize;
    for i in 0..samples {
        let t = total * i as f64 / samples as f64;
        while segment + 1 < n && cum[segment + 1] <= t {
            segment += 1;
        }
        let span = cum[segment + 1] - cum[segment];
        let f = if span > 0.0 {
            (t - cum[segment]) / span
        } else {
            0.0
        };
        let (a, b) = (pts[segment], pts[(segment + 1) % n]);
        xs.push(a.0 + (b.0 - a.0) * f);
        ys.push(a.1 + (b.1 - a.1) * f);
    }

    // scipy.ndimage.gaussian_filter1d(mode="wrap"): truncate 4 sigma, weights normalised
    let sigma = sigma_m / step;
    let radius = (4.0 * sigma + 0.5) as isize;
    let mut weights: Vec<f64> = (-radius..=radius)
        .map(|x| (-0.5 * (x as f64 / sigma).powi(2)).exp())
        .collect();
    let sum: f64 = weights.iter().sum();
    weights.iter_mut().for_each(|w| *w /= sum);
    let len = samples as isize;
    let filtered = |v: &[f64], i: usize| -> f64 {
        weights
            .iter()
            .enumerate()
            .map(|(k, w)| w * v[(i as isize + k as isize - radius).rem_euclid(len) as usize])
            .sum()
    };
    closed_ring((0..samples).map(|i| (filtered(&xs, i), filtered(&ys, i))))
}

fn polygon_of(exterior: PixelRing, holes: Vec<PixelRing>) -> Polygon<f64> {
    let line = |r: PixelRing| {
        LineString::from(
            r.into_iter()
                .map(|(x, y)| Coord { x, y })
                .collect::<Vec<_>>(),
        )
    };
    Polygon::new(line(exterior), holes.into_iter().map(line).collect())
}

fn ring_of(line: &LineString<f64>) -> PixelRing {
    line.coords().map(|c| (c.x, c.y)).collect()
}

/// Simplified ring (closed), None when it does not have the four vertices of a ring
fn simplify_ring(ring: &[(f64, f64)], epsilon: f64) -> Option<PixelRing> {
    let simplified = super::simplify::simplify_ring(ring, epsilon);
    (simplified.len() >= 4).then_some(simplified)
}

fn simplify_polygon(polygon: &Polygon<f64>, epsilon: f64) -> Option<Polygon<f64>> {
    let exterior = simplify_ring(&ring_of(polygon.exterior()), epsilon)?;
    let holes = polygon
        .interiors()
        .iter()
        .filter_map(|h| simplify_ring(&ring_of(h), epsilon))
        .collect();
    Some(polygon_of(exterior, holes))
}

/// The grid of classes after the block filter, the removal of water and the closing of open land
struct Grid {
    classes: Vec<u8>,
    w: usize,
    h: usize,
}

impl Grid {
    fn from_mosaic(mosaic: &Mosaic, params: &Params) -> Self {
        let (classes, w, h) =
            raster::block_mode(&mosaic.classes, mosaic.width, mosaic.height, params.block);

        Self::prepare(classes, w, h, &mosaic.water, params)
    }

    fn prepare(
        mut classes: Vec<u8>,
        w: usize,
        h: usize,
        cells: &[(i64, i64)],
        params: &Params,
    ) -> Self {
        if w == 0 || h == 0 {
            return Grid { classes, w, h };
        }
        let water = if cells
            .iter()
            .any(|&(cx, cy)| cx >= 0 && cy >= 0 && (cx as usize) < w && (cy as usize) < h)
        {
            let mut water = vec![false; w * h];
            for &(cx, cy) in cells {
                if cx >= 0 && cy >= 0 && (cx as usize) < w && (cy as usize) < h {
                    water[cy as usize * w + cx as usize] = true;
                }
            }
            // Sea surfaces return water points sparsely: close the gaps between them. The padding is 6 cells.
            if params.water_close_cells > 1 {
                raster::closing_padded(&water, w, h, params.water_close_cells, 6)
            } else {
                water
            }
        } else {
            Vec::new()
        };
        if !water.is_empty() {
            for (c, &wet) in classes.iter_mut().zip(&water) {
                if wet {
                    *c = BACKGROUND;
                }
            }
        }

        if params.close_open_cells > 1 && classes.contains(&OPEN) {
            let open: Vec<bool> = classes.iter().map(|&c| c == OPEN).collect();
            let closed = raster::closing_padded(
                &open,
                w,
                h,
                params.close_open_cells,
                params.close_open_cells,
            );
            for i in 0..w * h {
                if closed[i] && classes[i] == BACKGROUND && (water.is_empty() || !water[i]) {
                    classes[i] = OPEN;
                }
            }
        }
        Grid { classes, w, h }
    }

    fn prepare_in_strips(mut blocks: raster::BlockGrid, rows: usize, params: &Params) -> Self {
        let (w, h) = (blocks.width, blocks.height);
        if w == 0 || h == 0 || rows >= h {
            return Self::prepare(blocks.classes, w, h, &blocks.water, params);
        }
        // A closing performs dilation and erosion, each with a half-window
        // radius. The open-land mask also depends on the water closing.
        let halo = morphology_halo(params);
        blocks.water.sort_unstable_by_key(|&(x, y)| (y, x));
        blocks.water.dedup();
        let mut previous = Vec::new();
        for top in (0..h).step_by(rows) {
            let bottom = top + rows.min(h - top);
            let first = top.saturating_sub(halo);
            let last = bottom.saturating_add(halo).min(h);
            let mut band = Vec::with_capacity((last - first) * w);
            band.extend_from_slice(&previous);
            band.extend_from_slice(&blocks.classes[top * w..last * w]);
            // Save the unmodified rows needed after overwriting this core,
            // including earlier cores when the strip is shorter than its halo.
            previous.clear();
            previous.extend_from_slice(
                &band[(bottom.saturating_sub(halo) - first) * w..(bottom - first) * w],
            );
            let prepared = Self::prepare_band(band, w, first, last, &blocks.water, params);
            blocks.classes[top * w..bottom * w]
                .copy_from_slice(&prepared.classes[(top - first) * w..(bottom - first) * w]);
        }
        Grid {
            classes: blocks.classes,
            w,
            h,
        }
    }

    fn prepare_band(
        band: Vec<u8>,
        w: usize,
        first: usize,
        last: usize,
        water: &[(i64, i64)],
        params: &Params,
    ) -> Self {
        let start = water.partition_point(|&(_, y)| y < first as i64);
        let end = water.partition_point(|&(_, y)| y < last as i64);
        let local: Vec<_> = water[start..end]
            .iter()
            .map(|&(x, y)| (x, y - first as i64))
            .collect();
        Self::prepare(band, w, last - first, &local, params)
    }
}

trait ClassRows {
    fn row(&mut self, y: usize) -> anyhow::Result<&[u8]>;
}

impl ClassRows for Grid {
    fn row(&mut self, y: usize) -> anyhow::Result<&[u8]> {
        Ok(&self.classes[y * self.w..(y + 1) * self.w])
    }
}

struct PreparedRows {
    cache: super::strip_cache::StripCache,
    width: usize,
    height: usize,
    strip_rows: usize,
    top: Option<usize>,
    data: Vec<u8>,
}

impl ClassRows for PreparedRows {
    fn row(&mut self, y: usize) -> anyhow::Result<&[u8]> {
        let top = y / self.strip_rows * self.strip_rows;
        if self.top != Some(top) {
            self.data.resize(
                self.width * self.strip_rows.min(self.height - top),
                BACKGROUND,
            );
            anyhow::ensure!(
                self.cache.read(top, &mut self.data)?,
                "prepared raster strip at row {top} changed while building"
            );
            self.top = Some(top);
        }
        let start = (y - top) * self.width;
        Ok(&self.data[start..start + self.width])
    }
}

fn morphology_halo(params: &Params) -> usize {
    2 * (params.water_close_cells / 2 + params.close_open_cells / 2)
}

/// Prepare and checkpoint bands before allocating the final polygon input.
pub(super) fn polygons_from_cached_strips(
    mut reader: raster::BlockStripReader<'_>,
    params: &Params,
    projection: &Projection,
    pool: &rayon::ThreadPool,
) -> anyhow::Result<Vec<PolygonFeature>> {
    let (w, h, rows) = (reader.width, reader.height, reader.strip_rows);
    let origin = reader.origin();
    reader.water.sort_unstable_by_key(|&(x, y)| (y, x));
    reader.water.dedup();
    let mut cache = reader
        .cache
        .as_ref()
        .expect("cached strip reader")
        .prepared(
            &reader.water,
            params.water_close_cells,
            params.close_open_cells,
        )?;
    let halo = morphology_halo(params);
    let mut raw_bands = std::collections::BTreeMap::new();
    let mut core = Vec::new();
    // Morphology only needs the raw halo, so prepare this strip while the next one is read.
    std::thread::scope(|scope| -> anyhow::Result<()> {
        let mut inflight: Option<(usize, std::thread::ScopedJoinHandle<'_, Vec<u8>>)> = None;
        for top in (0..h).step_by(rows) {
            let bottom = top + rows.min(h - top);
            let first = top.saturating_sub(halo);
            let last = bottom.saturating_add(halo).min(h);
            let first_band = first / rows * rows;
            raw_bands.retain(|&row, _| row >= first_band);
            core.resize((bottom - top) * w, BACKGROUND);
            if cache.read(top, &mut core)? {
                continue;
            }
            let mut band = Vec::with_capacity((last - first) * w);
            for start in (first_band..last).step_by(rows) {
                let end = start + rows.min(h - start);
                if let std::collections::btree_map::Entry::Vacant(entry) = raw_bands.entry(start) {
                    let mut raw = vec![BACKGROUND; (end - start) * w];
                    reader.read(start, &mut raw)?;
                    entry.insert(raw);
                }
                let from = (first.max(start) - start) * w;
                let to = (last.min(end) - start) * w;
                band.extend_from_slice(&raw_bands[&start][from..to]);
            }
            if let Some((ready_top, job)) = inflight.take() {
                cache.write(
                    ready_top,
                    &job.join().expect("vegetation strip prepare panicked"),
                )?;
            }
            let water_start = reader.water.partition_point(|&(_, y)| y < first as i64);
            let water_end = reader.water.partition_point(|&(_, y)| y < last as i64);
            let water = reader.water[water_start..water_end].to_vec();
            let params = *params;
            inflight = Some((
                top,
                scope.spawn(move || {
                    StripPrepare {
                        band,
                        w,
                        first,
                        last,
                        top,
                        bottom,
                        water,
                        params,
                    }
                    .core()
                }),
            ));
        }
        if let Some((ready_top, job)) = inflight {
            cache.write(
                ready_top,
                &job.join().expect("vegetation strip prepare panicked"),
            )?;
        }
        Ok(())
    })?;
    reader.log_cache();
    cache.log_summary("prepared raster");
    drop(raw_bands);
    drop(reader);

    let mut source = PreparedRows {
        cache,
        width: w,
        height: h,
        strip_rows: rows,
        top: None,
        data: Vec::new(),
    };
    std::thread::scope(|scope| -> anyhow::Result<_> {
        let mut batch = PolygonBatch::new(origin, params, projection, pool);
        // One pass feeds both indexes, so each prepared strip is read once.
        let mut open_index = super::components::ComponentIndex::new(w);
        let mut green_index = super::components::ComponentIndex::new(w);
        for y in 0..h {
            let row = source.row(y)?;
            open_index.push_row_with(|x| is_open(row[x]));
            green_index.push_row_with(|x| is_green(row[x]));
        }
        for component in open_index.into_components(|cells| !too_small(params, cells)) {
            batch.absorb(scope, |collector| {
                collector.open_component(component);
                Ok(())
            })?;
        }
        for component in green_index.into_components(|cells| !too_small(params, cells)) {
            // Flush between roots so nested areas and their parents stay
            // together, in the same draw order as one unbatched pass.
            batch.absorb(scope, |collector| {
                collector.green_component(&mut source, component, (0, 0), None)
            })?;
        }
        drop(source);
        Ok(batch.finish(scope))
    })
}

struct StripPrepare {
    band: Vec<u8>,
    w: usize,
    first: usize,
    last: usize,
    top: usize,
    bottom: usize,
    water: Vec<(i64, i64)>,
    params: Params,
}

impl StripPrepare {
    fn core(self) -> Vec<u8> {
        let prepared = Grid::prepare_band(
            self.band,
            self.w,
            self.first,
            self.last,
            &self.water,
            &self.params,
        );
        prepared.classes[(self.top - self.first) * self.w..(self.bottom - self.first) * self.w]
            .to_vec()
    }
}

fn is_open(class: u8) -> bool {
    class == OPEN
}
fn is_green(class: u8) -> bool {
    class >= FIRST_GREEN
}

struct Collector<'a> {
    params: &'a Params,
    emitted: Vec<Emitted>,
}

fn visit_mask(
    source: &mut impl ClassRows,
    comp: &raster::Component,
    ox: usize,
    oy: usize,
    mut visit: impl FnMut(usize, u8),
) -> anyhow::Result<()> {
    let (w, h) = (comp.w, comp.h);
    for y in 0..h {
        let row = source.row(oy + y)?;
        for (x, &class) in row[ox..ox + w].iter().enumerate() {
            let i = y * w + x;
            if comp.mask.contains(i) {
                visit(i, class);
            }
        }
    }
    Ok(())
}

fn too_small(params: &Params, cells: usize) -> bool {
    (cells as f64) * (params.block as f64).powi(2) < params.min_area
}

impl Collector<'_> {
    fn too_small(&self, cells: usize) -> bool {
        too_small(self.params, cells)
    }

    fn open_component(&mut self, comp: raster::Component) {
        self.emitted.push(Emitted {
            label: Label::Open,
            ox: comp.x0,
            oy: comp.y0,
            mask: comp,
            parent: None,
        });
    }

    #[cfg(test)]
    fn green(
        &mut self,
        source: &mut impl ClassRows,
        region: Region,
        parent: Option<usize>,
    ) -> anyhow::Result<()> {
        for comp in raster::label(&region.mask, region.w, region.h) {
            self.green_component(source, comp, (region.ox, region.oy), parent)?;
        }
        Ok(())
    }

    fn green_component(
        &mut self,
        source: &mut impl ClassRows,
        comp: raster::Component,
        offset: (usize, usize),
        parent: Option<usize>,
    ) -> anyhow::Result<()> {
        if self.too_small(comp.cells) {
            return Ok(());
        }
        let (ox, oy) = (offset.0 + comp.x0, offset.1 + comp.y0);
        let (w, h) = (comp.w, comp.h);
        let mut lightest = u8::MAX;
        let mut darkest = 0;
        visit_mask(source, &comp, ox, oy, |_i, class| {
            lightest = lightest.min(class);
            darkest = darkest.max(class);
        })?;
        let threshold = u16::from(lightest) + u16::from(self.params.min_step);
        let mut sub_mask = None;
        if u16::from(darkest) >= threshold {
            let mut mask = raster::CellMask::new(w * h);
            visit_mask(source, &comp, ox, oy, |i, class| {
                if u16::from(class) >= threshold {
                    mask.set(i);
                }
            })?;
            sub_mask = Some(mask);
        }
        let index = self.emitted.len();
        self.emitted.push(Emitted {
            label: Label::Green(lightest - FIRST_GREEN + 1),
            ox,
            oy,
            mask: comp,
            parent,
        });
        if let Some(mask) = sub_mask {
            let children = raster::label_cells(w, h, |i| mask.contains(i));
            drop(mask);
            for child in children {
                self.green_component(source, child, (ox, oy), Some(index))?;
            }
        }
        Ok(())
    }
}

/// The vegetation polygons of a mosaic, computed on `threads` threads (0 = all cores), in map coordinates of the mosaic's CRS and then Web Mercator metres.
/// The mosaic is consumed so its full-resolution raster can be released before component tracing.
pub fn polygons(
    mosaic: Mosaic,
    params: &Params,
    projection: &Projection,
    threads: usize,
) -> anyhow::Result<Vec<PolygonFeature>> {
    polygons_on(mosaic, params, projection, &super::thread_pool(threads)?)
}

pub(super) fn polygons_on(
    mosaic: Mosaic,
    params: &Params,
    projection: &Projection,
    pool: &rayon::ThreadPool,
) -> anyhow::Result<Vec<PolygonFeature>> {
    let origin = (mosaic.x0, mosaic.y0);
    let grid = Grid::from_mosaic(&mosaic, params);
    drop(mosaic);
    polygons_from_grid(grid, origin, params, projection, pool)
}

/// Compose and reduce raster strips before running global class and component
/// operations. The full-resolution mosaic is never allocated.
pub fn polygons_from_sheets(
    folders: &[std::path::PathBuf],
    alignment: usize,
    strip_rows: usize,
    params: &Params,
    projection: &Projection,
    threads: usize,
) -> anyhow::Result<Vec<PolygonFeature>> {
    polygons_from_sheets_on(
        folders,
        alignment,
        strip_rows,
        params,
        projection,
        &super::thread_pool(threads)?,
    )
}

pub(super) fn polygons_from_sheets_on(
    folders: &[std::path::PathBuf],
    alignment: usize,
    strip_rows: usize,
    params: &Params,
    projection: &Projection,
    pool: &rayon::ThreadPool,
) -> anyhow::Result<Vec<PolygonFeature>> {
    let blocks = raster::read_block_grid(folders, alignment, params.block, strip_rows)?;
    polygons_from_blocks(blocks, strip_rows, params, projection, pool)
}

pub(super) fn polygons_from_blocks(
    blocks: raster::BlockGrid,
    strip_rows: usize,
    params: &Params,
    projection: &Projection,
    pool: &rayon::ThreadPool,
) -> anyhow::Result<Vec<PolygonFeature>> {
    let origin = (blocks.x0, blocks.y0);
    let grid = Grid::prepare_in_strips(blocks, strip_rows, params);
    polygons_from_grid(grid, origin, params, projection, pool)
}

fn polygons_from_grid(
    mut grid: Grid,
    origin: (i64, i64),
    params: &Params,
    projection: &Projection,
    pool: &rayon::ThreadPool,
) -> anyhow::Result<Vec<PolygonFeature>> {
    std::thread::scope(|scope| {
        let mut batch = PolygonBatch::new(origin, params, projection, pool);
        let keep = |cells| !too_small(params, cells);

        // open land first, no nesting. Masks are built one component at a time.
        let open = raster::component_set(grid.w, grid.h, |i| grid.classes[i] == OPEN);
        open.for_each(keep, |comp| {
            batch.absorb(scope, |collector| {
                collector.open_component(comp);
                Ok(())
            })
        })?;
        // then the greens, nested
        let (w, h) = (grid.w, grid.h);
        let green = raster::component_set(w, h, |i| is_green(grid.classes[i]));
        green.for_each(keep, |comp| {
            batch.absorb(scope, |collector| {
                collector.green_component(&mut grid, comp, (0, 0), None)
            })
        })?;
        drop(grid);
        Ok(batch.finish(scope))
    })
}

struct PolygonBatch<'scope, 'a> {
    collector: Collector<'a>,
    features: Vec<PolygonFeature>,
    mask_bytes: usize,
    origin: (i64, i64),
    params: &'a Params,
    projection: &'a Projection,
    pool: &'a rayon::ThreadPool,
    /// The previous batch, rendered while the next components are collected.
    pending: Option<std::thread::ScopedJoinHandle<'scope, Vec<PolygonFeature>>>,
}

impl<'scope, 'a: 'scope> PolygonBatch<'scope, 'a> {
    fn new(
        origin: (i64, i64),
        params: &'a Params,
        projection: &'a Projection,
        pool: &'a rayon::ThreadPool,
    ) -> Self {
        Self {
            collector: Collector {
                params,
                emitted: Vec::new(),
            },
            features: Vec::new(),
            mask_bytes: 0,
            origin,
            params,
            projection,
            pool,
            pending: None,
        }
    }

    fn absorb(
        &mut self,
        scope: &'scope std::thread::Scope<'scope, '_>,
        add: impl FnOnce(&mut Collector<'a>) -> anyhow::Result<()>,
    ) -> anyhow::Result<()> {
        let start = self.collector.emitted.len();
        add(&mut self.collector)?;
        self.account_from(start);
        self.flush(scope, false);
        Ok(())
    }

    fn account_from(&mut self, start: usize) {
        for area in &self.collector.emitted[start..] {
            self.mask_bytes = self.mask_bytes.saturating_add(area.mask.mask.bytes());
        }
    }

    fn collect_pending(&mut self) {
        if let Some(job) = self.pending.take() {
            self.features
                .extend(job.join().expect("vegetation polygon render panicked"));
        }
    }

    fn flush(&mut self, scope: &'scope std::thread::Scope<'scope, '_>, force: bool) {
        if self.collector.emitted.is_empty() {
            return;
        }
        if !force
            && self.mask_bytes < MASK_BATCH_BYTES
            && self.collector.emitted.len() < MAX_BATCH_POLYGONS
        {
            return;
        }
        // The render only needs the masks already collected. Tracing continues on this thread.
        self.collect_pending();
        let mut emitted = std::mem::take(&mut self.collector.emitted);
        self.mask_bytes = 0;
        let origin = self.origin;
        let params = self.params;
        let projection = self.projection;
        let pool = self.pool;
        self.pending = Some(
            scope.spawn(move || render_polygons(&mut emitted, origin, params, projection, pool)),
        );
    }

    fn finish(mut self, scope: &'scope std::thread::Scope<'scope, '_>) -> Vec<PolygonFeature> {
        self.flush(scope, true);
        self.collect_pending();
        self.features
    }
}

fn render_polygons(
    emitted: &mut [Emitted],
    origin: (i64, i64),
    params: &Params,
    projection: &Projection,
    pool: &rayon::ThreadPool,
) -> Vec<PolygonFeature> {
    let b = params.block as f64;
    let empty = MultiPolygon::<f64>::new(Vec::new());

    // The three stages are run on a pool of `threads` threads (0 = all cores); the results are collected in the
    // order of `emitted`, so the output does not depend on the number of threads.
    let features = pool.install(|| {
        // 1. the outline of every area, independent of the others
        let mut smoothed: Vec<MultiPolygon<f64>> = emitted
            .par_iter()
            .map(|e| {
                // the outline in metres, y down, from the top-left corner of the mosaic
                let to_px = |&(x, y): &(i32, i32)| {
                    (
                        ((e.ox as i32 + x) as f64) * b,
                        ((e.oy as i32 + y) as f64) * b,
                    )
                };
                let mut parts: Vec<Polygon<f64>> = Vec::new();
                for traced in raster::trace_cells(e.mask.w, e.mask.h, |i| e.mask.mask.contains(i)) {
                    let exterior = closed_ring(traced.exterior.iter().map(to_px));
                    let holes: Vec<PixelRing> = traced
                        .holes
                        .iter()
                        .map(|h| closed_ring(h.iter().map(to_px)))
                        .filter(|h| ring_area(h) >= params.min_area)
                        .collect();
                    let exterior =
                        smooth_ring(&exterior, params.smooth_sigma_m, params.smooth_step_m);
                    let holes = holes
                        .iter()
                        .map(|h| smooth_ring(h, params.smooth_sigma_m, params.smooth_step_m))
                        .collect();
                    // the union with nothing makes the polygon valid where the smoothing made a ring cross itself
                    parts.extend(polygon_of(exterior, holes).union(&empty).0);
                }
                MultiPolygon::new(parts)
            })
            .collect();

        // 2. clip every area to its parent: a parent always comes before its children, so the areas of one depth
        // only need the (final) areas of the depth above
        let mut depth = vec![0usize; emitted.len()];
        let mut by_depth: Vec<Vec<usize>> = Vec::new();
        for (i, e) in emitted.iter().enumerate() {
            depth[i] = e.parent.map_or(0, |p| depth[p] + 1);
            if by_depth.len() <= depth[i] {
                by_depth.resize(depth[i] + 1, Vec::new());
            }
            by_depth[depth[i]].push(i);
        }
        // The boolean operation is by far the slowest step (a child against a parent of tens of thousands of vertices), and most children
        // lie deep inside their parent, where the clip changes nothing.
        let vertex_count: Vec<usize> = smoothed
            .iter()
            .map(|g| {
                g.0.iter()
                    .map(|p| {
                        p.exterior().0.len()
                            + p.interiors().iter().map(|h| h.0.len()).sum::<usize>()
                    })
                    .sum()
            })
            .collect();
        let margin = (3.0 * params.smooth_sigma_m / params.block as f64).ceil() as usize + 1;
        for indices in by_depth.iter().skip(1) {
            let clipped: Vec<Option<MultiPolygon<f64>>> = indices
                .par_iter()
                .map(|&i| {
                    let parent = emitted[i].parent.unwrap();
                    // A parent of tens of thousands of vertices (a forest with thousands of clearings) makes every clip against it
                    // cost seconds, and that is where the time went (122 of 127 s in a Skellefteå block). Its children are subsets of it
                    // in the raster, so without the clip they can stick out of the smoothed parent by the metre or so that smoothing
                    // moves an outline: skipped when the parent has more than CLIP_MAX_PARENT_VERTICES.
                    if vertex_count[parent] > CLIP_MAX_PARENT_VERTICES
                        || child_is_deep_inside(&emitted[i], &emitted[parent], margin)
                    {
                        None
                    } else {
                        Some(smoothed[i].intersection(&smoothed[parent]))
                    }
                })
                .collect();
            for (&i, geometry) in indices.iter().zip(clipped) {
                if let Some(geometry) = geometry {
                    smoothed[i] = geometry;
                }
            }
        }

        // Tracing and parent tests are done. Drop the rasters before simplification allocates rings.
        for area in emitted.iter_mut() {
            area.mask.mask = raster::CellMask::default();
        }

        // 3. simplify and project. Consuming the smoothed polygons avoids keeping them beside the output.
        emitted
            .par_iter()
            .zip(smoothed.into_par_iter())
            .flat_map(|(e, geometry)| {
                let props: Props = match e.label {
                    Label::Open => vec![
                        ("kind", Value::Str("open".into())),
                        ("level", Value::Int(0)),
                    ],
                    Label::Green(level) => vec![
                        ("kind", Value::Str("green".into())),
                        ("level", Value::Int(level as i64)),
                    ],
                };
                let mut features = Vec::new();
                for polygon in &geometry.0 {
                    let Some(simplified) = simplify_polygon(polygon, params.simplify_m) else {
                        continue;
                    };
                    if simplified.unsigned_area() < params.min_area * 0.5 {
                        continue;
                    }
                    // pixel metres -> map coordinates of the mosaic (north up) -> Web Mercator
                    let to_world = |c: &Coord<f64>| -> Coord<f64> {
                        let (x, y) =
                            projection.to_mercator(origin.0 as f64 + c.x, origin.1 as f64 - c.y);
                        Coord { x, y }
                    };
                    let map_ring = |line: &LineString<f64>| {
                        LineString::from(line.coords().map(to_world).collect::<Vec<_>>())
                    };
                    features.push(PolygonFeature {
                        polygon: Polygon::new(
                            map_ring(simplified.exterior()),
                            simplified.interiors().iter().map(map_ring).collect(),
                        ),
                        props: props.clone(),
                    });
                }
                features
            })
            .collect::<Vec<_>>()
    });
    if log::log_enabled!(log::Level::Debug) {
        let mut emitted_by_label = std::collections::BTreeMap::new();
        for e in emitted {
            let key = match e.label {
                Label::Open => 0,
                Label::Green(l) => l as i64,
            };
            *emitted_by_label.entry(key).or_insert(0usize) += 1;
        }
        let mut polygons_by_level = std::collections::BTreeMap::new();
        for f in &features {
            if let Value::Int(l) = f.props[1].1 {
                *polygons_by_level.entry(l).or_insert(0usize) += 1;
            }
        }
        log::debug!(
            "vegetation areas by level (0 = open): {emitted_by_label:?}; polygons by level: {polygons_by_level:?}"
        );
    }
    features
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packed_run_containment_matches_square_dilation() {
        let child = Emitted {
            label: Label::Green(3),
            ox: 27,
            oy: 8,
            parent: Some(0),
            mask: raster::label(&[true; 85 * 5], 85, 5).pop().unwrap(),
        };
        let (pw, ph) = (139, 25);
        for hole in [None, Some((25, 7)), Some((64, 9)), Some((118, 15))] {
            let mut mask = raster::CellMask::new(pw * ph);
            for y in 0..ph {
                for x in 0..pw {
                    if Some((x, y)) != hole {
                        mask.set(y * pw + x);
                    }
                }
            }
            let parent = Emitted {
                label: Label::Green(1),
                ox: 0,
                oy: 0,
                parent: None,
                mask: raster::Component {
                    x0: 0,
                    y0: 0,
                    w: pw,
                    h: ph,
                    cells: pw * ph,
                    mask,
                },
            };
            for margin in [0, 1, 2, 6, 8, 9, 27] {
                let (w, h) = (85 + 2 * margin, 5 + 2 * margin);
                let mut padded = vec![false; w * h];
                for y in margin..h - margin {
                    padded[y * w + margin..(y + 1) * w - margin].fill(true);
                }
                let expanded = raster::dilate(&padded, w, h, 2 * margin + 1);
                let expected = expanded.iter().enumerate().all(|(i, &on)| {
                    let x = (child.ox + i % w).checked_sub(margin);
                    let y = (child.oy + i / w).checked_sub(margin);
                    !on || x.zip(y).is_some_and(|(x, y)| {
                        x < pw && y < ph && parent.mask.mask.contains(y * pw + x)
                    })
                });
                assert_eq!(
                    child_is_deep_inside(&child, &parent, margin),
                    expected,
                    "hole {hole:?}, margin {margin}"
                );
            }
        }
    }

    #[test]
    fn strip_morphology_matches_full_grid_across_water_and_open_gaps() {
        let (w, h) = (53, 67);
        let mut classes: Vec<_> = (0..w * h)
            .map(|i| match ((i * 71) ^ (i * i + 31)) % 13 {
                0..=4 => OPEN,
                5..=8 => FIRST_GREEN,
                _ => BACKGROUND,
            })
            .collect();
        // Open patches span strip boundaries and touch the real raster edges.
        for y in 0..h {
            for x in 3..19 {
                classes[y * w + x] = if y % 13 < 3 { BACKGROUND } else { OPEN };
            }
        }
        // A sparse pond intersects the open patches; also include duplicates,
        // unsorted water cells and points outside the mosaic.
        let mut water = vec![(5, 35), (-1, 5), (0, -1), (20, h as i64)];
        for y in (19..53).step_by(3) {
            for x in (5..23).step_by(3) {
                water.push((x, y));
            }
        }
        water.extend([(w as i64 - 1, 0), (5, 35)]);
        for params in [
            Params::default(),
            Params {
                water_close_cells: 0,
                ..Params::default()
            },
            Params {
                close_open_cells: 0,
                ..Params::default()
            },
            no_closing(),
        ] {
            let full = Grid::prepare(classes.clone(), w, h, &water, &params);
            for rows in [1, 2, 7, 12, 13, 31, 66, 67, 100] {
                let blocks = raster::BlockGrid {
                    x0: -3,
                    y0: 12,
                    width: w,
                    height: h,
                    classes: classes.clone(),
                    water: water.clone(),
                };
                let result = Grid::prepare_in_strips(blocks, rows, &params);
                assert_eq!(result.classes, full.classes, "strip height {rows}");
            }
        }
    }

    #[test]
    fn smoothing_matches_scipy() {
        let ring = [
            (0.0, 0.0),
            (90.0, 0.0),
            (90.0, 30.0),
            (60.0, 30.0),
            (60.0, 60.0),
            (0.0, 60.0),
            (0.0, 0.0),
        ];
        let out = smooth_ring(&ring, 6.0, 1.5);
        assert_eq!(out.len(), 201);
        // a Gaussian filter along the ring (resample, then scipy's gaussian_filter1d with mode wrap as the reference)
        for (i, x, y) in [
            (0, 2.3807682114684785, 2.3807682114684785),
            (1, 3.205572536116718, 1.705572536116718),
            (7, 10.59408969267887, 0.09408969267886669),
            (40, 60.00000000000001, 0.0),
            (55, 82.20249665689062, 0.2975033431094014),
            (100, 62.38076821146849, 32.380768211468485),
            (199, 1.705572536116718, 3.205572536116718),
        ] {
            assert!(
                (out[i].0 - x).abs() < 1e-9 && (out[i].1 - y).abs() < 1e-9,
                "sample {i}: {:?} vs ({x}, {y})",
                out[i]
            );
        }
        assert_eq!(out.first(), out.last());
    }

    #[test]
    fn a_ring_too_short_to_resample_is_left_alone() {
        // 16 m round: fewer than 12 samples of 1.5 m
        let ring = [(0.0, 0.0), (4.0, 0.0), (4.0, 4.0), (0.0, 4.0), (0.0, 0.0)];
        assert_eq!(smooth_ring(&ring, 6.0, 1.5), ring.to_vec());
    }

    fn mosaic(rows: &[&str], water: Vec<(i64, i64)>) -> Mosaic {
        // 1 m pixels: every character is a 3 x 3 m block of one class: '.' background, 'y' open, '1'..'7' green levels
        let (h, w) = (rows.len() * 3, rows[0].len() * 3);
        let mut classes = vec![0u8; w * h];
        for (by, row) in rows.iter().enumerate() {
            for (bx, c) in row.chars().enumerate() {
                let class = match c {
                    'y' => OPEN,
                    '1'..='7' => FIRST_GREEN + (c as u8 - b'1'),
                    _ => BACKGROUND,
                };
                for dy in 0..3 {
                    for dx in 0..3 {
                        classes[(by * 3 + dy) * w + bx * 3 + dx] = class;
                    }
                }
            }
        }
        Mosaic {
            x0: 400_000,
            y0: 7_000_000,
            width: w,
            height: h,
            classes,
            water,
        }
    }

    fn no_closing() -> Params {
        Params {
            close_open_cells: 0,
            water_close_cells: 0,
            smooth_sigma_m: 0.001,
            ..Params::default()
        }
    }

    #[test]
    fn a_distant_lighter_cell_changes_the_level_of_a_connected_forest() {
        // A finite halo cannot determine the lightest level of a whole component.
        // The right half is identical, but the distant level 1 changes its parent
        // from level 2 to level 1. Level 2 is then suppressed by min_step = 2.
        let full = mosaic(&["122222222222", "122222222222"], vec![]);
        let cropped = mosaic(&["222222", "222222"], vec![]);
        let labels = |m: &Mosaic| {
            let params = no_closing();
            let mut grid = Grid::from_mosaic(m, &params);
            let (w, h) = (grid.w, grid.h);
            let mut collector = Collector {
                params: &params,
                emitted: Vec::new(),
            };
            collector
                .green(
                    &mut grid,
                    Region {
                        ox: 0,
                        oy: 0,
                        w,
                        h,
                        mask: vec![true; w * h],
                    },
                    None,
                )
                .unwrap();
            collector
                .emitted
                .iter()
                .map(|e| e.label)
                .collect::<Vec<_>>()
        };
        assert_eq!(labels(&full), vec![Label::Green(1)]);
        assert_eq!(labels(&cropped), vec![Label::Green(2)]);
    }

    #[test]
    fn denser_green_is_nested_only_when_two_levels_denser_and_inside_the_lighter() {
        let rows = [
            "............",
            "............",
            "............",
            "..1111111...",
            "..1133311...",
            "..1155511...",
            "..1155511...",
            "..1111111...",
            "............",
        ];
        let m = mosaic(&rows, vec![]);
        let projection = super::super::project::Crs::default().projection();
        let features = polygons(m, &no_closing(), &projection, 2).unwrap();
        let level = |f: &PolygonFeature| match f.props[1].1 {
            Value::Int(l) => l,
            _ => panic!(),
        };
        let levels: Vec<i64> = features.iter().map(level).collect();
        // the light area (level 1); the 3s are 2 levels denser -> a patch of level 3, and inside it the 5s (2 more) -> a patch of level 5
        assert_eq!(levels, vec![1, 3, 5]);
        let area = |f: &PolygonFeature| f.polygon.unsigned_area();
        assert!(area(&features[0]) > area(&features[1]) && area(&features[1]) > area(&features[2]));
    }

    #[test]
    fn open_areas_and_small_areas() {
        // one open area of 3 x 2 blocks and a single block (9 m2 < 36 m2) that is dropped
        let m = mosaic(&["yyy..", "yyy.y", ".....", "....."], vec![]);
        let features = polygons(m, &no_closing(), &Projection::default(), 1).unwrap();
        assert_eq!(features.len(), 1);
        assert_eq!(features[0].props[0].1, Value::Str("open".into()));
    }

    #[test]
    fn water_cells_leave_the_vegetation_out() {
        let rows = ["yyyyyy", "yyyyyy", "yyyyyy", "yyyyyy"];
        let dry = polygons(
            mosaic(&rows, vec![]),
            &no_closing(),
            &Projection::default(),
            1,
        )
        .unwrap();
        let wet = polygons(
            mosaic(
                &rows,
                (0..3).flat_map(|y| (0..2).map(move |x| (x, y))).collect(),
            ),
            &no_closing(),
            &Projection::default(),
            1,
        )
        .unwrap();
        let area = |f: &[PolygonFeature]| f.iter().map(|p| p.polygon.unsigned_area()).sum::<f64>();
        assert_eq!(dry.len(), 1);
        assert!(
            area(&wet) < area(&dry) * 0.8,
            "{} vs {}",
            area(&wet),
            area(&dry)
        );
    }
}
