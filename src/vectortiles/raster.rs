//! Raster operations on the vegetation class grid: the mosaic of the sheets, the block mode filter, binary morphology, connected components
//! and tracing the outline of a mask.

use anyhow::Context;
use rustc_hash::FxHashMap;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};

pub const BACKGROUND: u8 = 0;
pub const OPEN: u8 = 1;
/// Class of the lightest green; the denser shades follow (class - 1 is the green level 1, 2, ...)
pub const FIRST_GREEN: u8 = 2;

/// Palette indices of pullautin's vegetation.png (palette.rs): yellow, and the first of the green shades
const PALETTE_YELLOW: u8 = 3;
const PALETTE_FIRST_GREEN: u8 = 16;
const PALETTE_GREEN_SHADES: u8 = 64;

/// Size of a water cell in metres (water.txt)
pub const WATER_CELL_M: f64 = 3.0;

pub struct Mosaic {
    /// Map coordinates of the top-left corner of the mosaic (1 m pixels, north up)
    pub x0: i64,
    pub y0: i64,
    pub width: usize,
    pub height: usize,
    pub classes: Vec<u8>,
    /// the 3 m cells with water, counted from the top-left corner of the mosaic
    pub water: Vec<(i64, i64)>,
}

fn class_of_palette_index(i: u8) -> u8 {
    if i == PALETTE_YELLOW {
        OPEN
    } else if (PALETTE_FIRST_GREEN..PALETTE_FIRST_GREEN + PALETTE_GREEN_SHADES).contains(&i) {
        FIRST_GREEN + (i - PALETTE_FIRST_GREEN)
    } else {
        BACKGROUND
    }
}

struct Sheet {
    x0: i64,
    y0: i64,
    width: usize,
    height: usize,
    classes: Vec<u8>,
    water: Vec<(i64, i64)>,
}

fn compose_classes(dst: &mut [u8], src: &[u8], may_overlap: bool) {
    if may_overlap {
        for (dst_class, &src_class) in dst.iter_mut().zip(src) {
            *dst_class = (*dst_class).max(src_class);
        }
    } else {
        dst.copy_from_slice(src);
    }
}

/// The world file of vegetation.pgw: 1 m pixels, north up; returns the map coordinates of the top-left corner
fn read_pgw(path: &Path) -> anyhow::Result<(i64, i64)> {
    let text = std::fs::read_to_string(path)?;
    let v: Vec<f64> = text
        .split_whitespace()
        .map(|s| s.parse())
        .collect::<Result<_, _>>()?;
    anyhow::ensure!(v.len() >= 6, "{} has fewer than 6 lines", path.display());
    anyhow::ensure!(
        v[..6].iter().all(|value| value.is_finite()),
        "{}: world file values must be finite",
        path.display()
    );
    anyhow::ensure!(
        v[0] == 1.0 && v[3] == -1.0,
        "{}: pixels must be 1 m, north up",
        path.display()
    );
    anyhow::ensure!(
        v[1] == 0.0 && v[2] == 0.0,
        "{}: rotated pixels are not supported",
        path.display()
    );
    Ok((v[4].round() as i64, v[5].round() as i64))
}

/// Where the files of a pullautin run are (`vegetation.png`, the `.dxf.bin` layers ...): the `temp` folder of the run folder, or the folder itself when it
/// has no `temp` folder (a `temp`, `temp1` ... folder of the working directory, or one saved by the batch mode's `savetempfolders`: `temp_<name>_dir`)
pub fn temp_of(folder: &Path) -> PathBuf {
    let temp = folder.join("temp");
    if temp.is_dir() {
        temp
    } else {
        folder.to_path_buf()
    }
}

/// Whether a folder is a pullautin run: it has a `temp` folder, or it is itself a temp folder (it has the `vegetation.png` of a `vector_output = 1` run)
pub fn is_run(folder: &Path) -> bool {
    folder.join("temp").is_dir() || folder.join("vegetation.png").is_file()
}

/// The map coordinates of a sheet's raster: (min x, min y, max x, max y), from `vegetation.pgw` and the size in the PNG header
pub fn sheet_bounds(folder: &Path) -> anyhow::Result<(f64, f64, f64, f64)> {
    let temp = temp_of(folder);
    let (x0, y0) = read_pgw(&temp.join("vegetation.pgw"))?;
    let reader = png::Decoder::new(std::io::BufReader::new(std::fs::File::open(
        temp.join("vegetation.png"),
    )?))
    .read_info()?;
    let (w, h) = (reader.info().width as f64, reader.info().height as f64);
    Ok((x0 as f64, y0 as f64 - h, x0 as f64 + w, y0 as f64))
}

fn read_sheet(folder: &Path) -> anyhow::Result<Sheet> {
    let mut sheet = read_sheet_image(folder)?;
    sheet.water = read_water(folder)?;
    Ok(sheet)
}

fn decode_sheet_classes(
    mut reader: png::Reader<BufReader<std::fs::File>>,
) -> anyhow::Result<(usize, usize, Vec<u8>)> {
    let (width, height) = (reader.info().width as usize, reader.info().height as usize);
    let output_size = reader
        .output_buffer_size()
        .ok_or_else(|| anyhow::anyhow!("vegetation.png is too large"))?;
    let mut buffer = Vec::new();
    buffer
        .try_reserve_exact(output_size)
        .context("could not allocate decoded vegetation image")?;
    buffer.resize(output_size, 0);
    let frame = reader.next_frame(&mut buffer)?;
    let decoded_size = frame.buffer_size();
    for index in &mut buffer[..decoded_size] {
        *index = class_of_palette_index(*index);
    }
    buffer.truncate(decoded_size);
    Ok((width, height, buffer))
}

fn sheet_image_from_decoder(
    folder: &Path,
    reader: png::Reader<BufReader<std::fs::File>>,
) -> anyhow::Result<Sheet> {
    let temp = temp_of(folder);
    let (x0, y0) = read_pgw(&temp.join("vegetation.pgw"))?;
    let (width, height, classes) = decode_sheet_classes(reader)?;
    Ok(Sheet {
        x0,
        y0,
        width,
        height,
        classes,
        water: Vec::new(),
    })
}

fn read_sheet_image(folder: &Path) -> anyhow::Result<Sheet> {
    sheet_image_from_decoder(folder, open_sheet_decoder(folder)?)
}

fn open_sheet_decoder(folder: &Path) -> anyhow::Result<png::Reader<BufReader<std::fs::File>>> {
    let temp = temp_of(folder);
    let mut decoder = png::Decoder::new(BufReader::new(std::fs::File::open(
        temp.join("vegetation.png"),
    )?));
    decoder.set_transformations(png::Transformations::IDENTITY);
    let reader = decoder.read_info()?;
    let (color, depth) = reader.output_color_type();
    anyhow::ensure!(
        color == png::ColorType::Indexed && depth == png::BitDepth::Eight,
        "{}: vegetation.png must be an 8-bit indexed PNG",
        folder.display()
    );
    Ok(reader)
}

struct SequentialSheet {
    reader: png::Reader<BufReader<std::fs::File>>,
    next_row: usize,
    height: usize,
}

impl SequentialSheet {
    fn new(reader: png::Reader<BufReader<std::fs::File>>) -> Self {
        Self {
            height: reader.info().height as usize,
            reader,
            next_row: 0,
        }
    }

    fn skip_to(&mut self, row: usize) -> anyhow::Result<()> {
        while self.next_row < row {
            anyhow::ensure!(
                self.reader.next_row()?.is_some(),
                "vegetation.png ended before its declared height"
            );
            self.next_row += 1;
        }
        Ok(())
    }

    fn next_row(&mut self) -> anyhow::Result<&[u8]> {
        let row = self
            .reader
            .next_row()?
            .ok_or_else(|| anyhow::anyhow!("vegetation.png ended before its declared height"))?;
        self.next_row += 1;
        Ok(row.data())
    }

    fn finish(&mut self) -> anyhow::Result<()> {
        anyhow::ensure!(
            self.reader.next_row()?.is_none(),
            "vegetation.png has more rows than its declared height"
        );
        Ok(())
    }
}

fn compose_palette_row(dst: &mut [u8], src: &[u8], may_overlap: bool) {
    if may_overlap {
        for (dst_class, &index) in dst.iter_mut().zip(src) {
            *dst_class = (*dst_class).max(class_of_palette_index(index));
        }
    } else {
        for (dst_class, &index) in dst.iter_mut().zip(src) {
            *dst_class = class_of_palette_index(index);
        }
    }
}

fn read_water(folder: &Path) -> anyhow::Result<Vec<(i64, i64)>> {
    let temp = temp_of(folder);
    // water.txt: "x y water total" per 3 m cell, from the top-left corner of this sheet
    let mut water = Vec::new();
    for path in [temp.join("water.txt"), folder.join("water.txt")] {
        if path.exists() {
            for (index, line) in BufReader::new(std::fs::File::open(&path)?)
                .lines()
                .enumerate()
            {
                let line = line?;
                if line.trim().is_empty() {
                    continue;
                }
                let line_number = index + 1;
                let mut fields = line.split_whitespace();
                let x = fields
                    .next()
                    .ok_or_else(|| {
                        anyhow::anyhow!("{}:{line_number}: missing x coordinate", path.display())
                    })?
                    .parse::<i64>()
                    .with_context(|| {
                        format!("{}:{line_number}: invalid x coordinate", path.display())
                    })?;
                let y = fields
                    .next()
                    .ok_or_else(|| {
                        anyhow::anyhow!("{}:{line_number}: missing y coordinate", path.display())
                    })?
                    .parse::<i64>()
                    .with_context(|| {
                        format!("{}:{line_number}: invalid y coordinate", path.display())
                    })?;
                let water_count = fields
                    .next()
                    .ok_or_else(|| {
                        anyhow::anyhow!("{}:{line_number}: missing water count", path.display())
                    })?
                    .parse::<u32>()
                    .with_context(|| {
                        format!("{}:{line_number}: invalid water count", path.display())
                    })?;
                fields
                    .next()
                    .ok_or_else(|| {
                        anyhow::anyhow!("{}:{line_number}: missing total count", path.display())
                    })?
                    .parse::<u32>()
                    .with_context(|| {
                        format!("{}:{line_number}: invalid total count", path.display())
                    })?;
                if water_count > 0 {
                    water.push((x, y));
                }
            }
            break;
        }
    }
    Ok(water)
}

fn offset_water_cells(
    cells: impl IntoIterator<Item = (i64, i64)>,
    dx: i64,
    dy: i64,
) -> anyhow::Result<Vec<(i64, i64)>> {
    cells
        .into_iter()
        .map(|(x, y)| {
            Ok((
                x.checked_add(dx)
                    .context("water cell x coordinate overflows i64")?,
                y.checked_add(dy)
                    .context("water cell y coordinate overflows i64")?,
            ))
        })
        .collect()
}

/// Joins overlapping sheets by keeping the highest vegetation class at each pixel.
pub fn read_mosaic(folders: &[PathBuf]) -> anyhow::Result<Mosaic> {
    read_mosaic_aligned(folders, 1)
}

/// Align the mosaic edges to multiples of `alignment` metres in the source CRS.
/// Only one decoded sheet is retained alongside the mosaic.
pub fn read_mosaic_aligned(folders: &[PathBuf], alignment: usize) -> anyhow::Result<Mosaic> {
    let layout = mosaic_layout(folders, alignment)?;
    let (x_min, y_max, width, height) = (layout.x0, layout.y0, layout.width, layout.height);

    let cells = width
        .checked_mul(height)
        .ok_or_else(|| anyhow::anyhow!("mosaic dimensions overflow"))?;
    let mut classes = Vec::new();
    classes.try_reserve_exact(cells)?;
    classes.resize(cells, BACKGROUND);
    let mut water = Vec::new();
    for (index, folder) in folders.iter().enumerate() {
        let s = read_sheet(folder)?;
        let (left, top) = ((s.x0 - x_min) as usize, (y_max - s.y0) as usize);
        for row in 0..s.height {
            let dst = (top + row) * width + left;
            compose_classes(
                &mut classes[dst..dst + s.width],
                &s.classes[row * s.width..(row + 1) * s.width],
                layout.has_prior_overlap[index],
            );
        }
        let dx = ((s.x0 - x_min) as f64 / WATER_CELL_M).round() as i64;
        let dy = ((y_max - s.y0) as f64 / WATER_CELL_M).round() as i64;
        water.extend(offset_water_cells(s.water, dx, dy)?);
    }
    Ok(Mosaic {
        x0: x_min,
        y0: y_max,
        width,
        height,
        classes,
        water,
    })
}

struct MosaicLayout {
    x0: i64,
    y0: i64,
    width: usize,
    height: usize,
    bounds: Vec<(f64, f64, f64, f64)>,
    has_prior_overlap: Vec<bool>,
}

type SheetEnvelope = rstar::AABB<[f64; 2]>;

#[derive(Clone, Copy)]
struct PreviousSheet {
    bounds: (f64, f64, f64, f64),
    envelope: SheetEnvelope,
}

impl rstar::RTreeObject for PreviousSheet {
    type Envelope = SheetEnvelope;

    fn envelope(&self) -> Self::Envelope {
        self.envelope
    }
}

fn prior_sheet_overlaps(bounds: &[(f64, f64, f64, f64)]) -> Vec<bool> {
    let mut previous = rstar::RTree::new();
    bounds
        .iter()
        .map(|&current| {
            let envelope =
                SheetEnvelope::from_corners([current.0, current.1], [current.2, current.3]);
            let overlaps =
                previous
                    .locate_in_envelope_intersecting(&envelope)
                    .any(|sheet: &PreviousSheet| {
                        current.0 < sheet.bounds.2
                            && sheet.bounds.0 < current.2
                            && current.1 < sheet.bounds.3
                            && sheet.bounds.1 < current.3
                    });
            previous.insert(PreviousSheet {
                bounds: current,
                envelope,
            });
            overlaps
        })
        .collect()
}

fn aligned_bound(
    value: f64,
    alignment: usize,
    round: impl FnOnce(f64) -> f64,
) -> anyhow::Result<i64> {
    let alignment_f64 = alignment as f64;
    let cells = round(value / alignment_f64);
    anyhow::ensure!(
        cells.is_finite() && cells >= i64::MIN as f64 && cells < i64::MAX as f64,
        "mosaic bounds exceed the supported coordinate range"
    );
    let alignment = i64::try_from(alignment)?;
    (cells as i64)
        .checked_mul(alignment)
        .context("aligned mosaic bound overflows i64")
}

fn mosaic_layout(folders: &[PathBuf], alignment: usize) -> anyhow::Result<MosaicLayout> {
    anyhow::ensure!(
        alignment > 0 && alignment <= i32::MAX as usize,
        "invalid grid alignment"
    );
    let bounds: Vec<_> = folders
        .iter()
        .map(|f| sheet_bounds(f))
        .collect::<anyhow::Result<_>>()?;
    anyhow::ensure!(!bounds.is_empty(), "no sheets");
    let (min_x, min_y, max_x, max_y) = (
        bounds.iter().map(|b| b.0).fold(f64::INFINITY, f64::min),
        bounds.iter().map(|b| b.1).fold(f64::INFINITY, f64::min),
        bounds.iter().map(|b| b.2).fold(f64::NEG_INFINITY, f64::max),
        bounds.iter().map(|b| b.3).fold(f64::NEG_INFINITY, f64::max),
    );
    let x_min = aligned_bound(min_x, alignment, f64::floor)?;
    let y_min = aligned_bound(min_y, alignment, f64::floor)?;
    let x_max = aligned_bound(max_x, alignment, f64::ceil)?;
    let y_max = aligned_bound(max_y, alignment, f64::ceil)?;
    let width = usize::try_from(
        x_max
            .checked_sub(x_min)
            .context("mosaic width overflows i64")?,
    )?;
    let height = usize::try_from(
        y_max
            .checked_sub(y_min)
            .context("mosaic height overflows i64")?,
    )?;
    let has_prior_overlap = prior_sheet_overlaps(&bounds);

    Ok(MosaicLayout {
        x0: x_min,
        y0: y_max,
        width,
        height,
        bounds,
        has_prior_overlap,
    })
}

/// The block-filtered grid in source CRS metres. Water coordinates use 3 m cells.
pub struct BlockGrid {
    pub x0: i64,
    pub y0: i64,
    pub width: usize,
    pub height: usize,
    pub classes: Vec<u8>,
    pub water: Vec<(i64, i64)>,
}

/// Compose at most `strip_rows * block` raster rows before reducing to blocks.
/// Overlapping sheets keep the highest vegetation class before voting, so background cannot erase a classified pixel.
pub fn read_block_grid(
    folders: &[PathBuf],
    alignment: usize,
    block: usize,
    strip_rows: usize,
) -> anyhow::Result<BlockGrid> {
    read_block_grid_cached(folders, alignment, block, strip_rows, None)
}

pub(super) fn read_block_grid_cached(
    folders: &[PathBuf],
    alignment: usize,
    block: usize,
    strip_rows: usize,
    cache_directory: Option<&Path>,
) -> anyhow::Result<BlockGrid> {
    let mut reader = BlockStripReader::new(folders, alignment, block, strip_rows, cache_directory)?;
    let (width, height) = (reader.width, reader.height);
    let cells = width
        .checked_mul(height)
        .ok_or_else(|| anyhow::anyhow!("block grid dimensions overflow"))?;
    let mut classes = Vec::new();
    classes.try_reserve_exact(cells)?;
    classes.resize(cells, BACKGROUND);
    for top in (0..height).step_by(strip_rows) {
        let rows = strip_rows.min(height - top);
        reader.read(top, &mut classes[top * width..(top + rows) * width])?;
    }
    reader.log_cache();
    Ok(BlockGrid {
        x0: reader.layout.x0,
        y0: reader.layout.y0,
        width,
        height,
        classes,
        water: reader.water,
    })
}

pub(super) struct BlockStripReader<'a> {
    folders: &'a [PathBuf],
    sheet_readers: Vec<Option<SequentialSheet>>,
    /// Adam7 images cannot be consumed a row at a time. Keep each decoded
    /// image after its first strip instead of decoding it again for every strip.
    interlaced_sheets: Vec<Option<Sheet>>,
    layout: MosaicLayout,
    block: usize,
    pub strip_rows: usize,
    pub width: usize,
    pub height: usize,
    pub water: Vec<(i64, i64)>,
    pub cache: Option<super::strip_cache::StripCache>,
}

impl<'a> BlockStripReader<'a> {
    pub fn origin(&self) -> (i64, i64) {
        (self.layout.x0, self.layout.y0)
    }

    pub fn new(
        folders: &'a [PathBuf],
        alignment: usize,
        block: usize,
        strip_rows: usize,
        cache_directory: Option<&Path>,
    ) -> anyhow::Result<Self> {
        anyhow::ensure!(
            block > 0 && strip_rows > 0,
            "block and strip rows must be positive"
        );
        let layout = mosaic_layout(folders, alignment)?;
        let (width, height) = (layout.width / block, layout.height / block);
        width
            .checked_mul(height)
            .ok_or_else(|| anyhow::anyhow!("block grid dimensions overflow"))?;
        let cache = cache_directory
            .map(|directory| {
                super::strip_cache::StripCache::open(
                    directory,
                    folders,
                    [alignment, block, strip_rows],
                )
            })
            .transpose()?;
        let mut water = Vec::new();
        for (folder, bounds) in folders.iter().zip(&layout.bounds) {
            let dx = ((bounds.0 - layout.x0 as f64) / WATER_CELL_M).round() as i64;
            let dy = ((layout.y0 as f64 - bounds.3) / WATER_CELL_M).round() as i64;
            water.extend(offset_water_cells(read_water(folder)?, dx, dy)?);
        }
        Ok(Self {
            folders,
            sheet_readers: std::iter::repeat_with(|| None)
                .take(folders.len())
                .collect(),
            interlaced_sheets: std::iter::repeat_with(|| None)
                .take(folders.len())
                .collect(),
            layout,
            block,
            strip_rows,
            width,
            height,
            water,
            cache,
        })
    }

    pub fn read(&mut self, top: usize, output: &mut [u8]) -> anyhow::Result<()> {
        let rows = self.strip_rows.min(self.height - top);
        let block = self.block;
        let layout = &self.layout;
        if let Some(cache) = &mut self.cache
            && cache.read(top, output)?
        {
            return Ok(());
        }
        let raster_top = top * block;
        let raster_rows = rows * block;
        let count = layout
            .width
            .checked_mul(raster_rows)
            .ok_or_else(|| anyhow::anyhow!("raster strip dimensions overflow"))?;
        let mut strip = Vec::new();
        strip.try_reserve_exact(count)?;
        strip.resize(count, BACKGROUND);
        for (index, (folder, bounds)) in self.folders.iter().zip(&layout.bounds).enumerate() {
            let sheet_top = (layout.y0 - bounds.3 as i64) as usize;
            let sheet_bottom = (layout.y0 - bounds.1 as i64) as usize;
            let start = raster_top.max(sheet_top);
            let end = (raster_top + raster_rows).min(sheet_bottom);
            if start >= end {
                continue;
            }
            if self.sheet_readers[index].is_none() && self.interlaced_sheets[index].is_none() {
                let reader = open_sheet_decoder(folder)?;
                if reader.info().interlaced {
                    self.interlaced_sheets[index] = Some(sheet_image_from_decoder(folder, reader)?);
                } else {
                    self.sheet_readers[index] = Some(SequentialSheet::new(reader));
                }
            }
            let left = (bounds.0 as i64 - layout.x0) as usize;
            if let Some(reader) = self.sheet_readers[index].as_mut() {
                reader.skip_to(start - sheet_top)?;
                for row in start..end {
                    let src = reader.next_row()?;
                    let dst = (row - raster_top) * layout.width + left;
                    compose_palette_row(
                        &mut strip[dst..dst + (bounds.2 - bounds.0) as usize],
                        src,
                        layout.has_prior_overlap[index],
                    );
                }
                if reader.next_row >= reader.height {
                    reader.finish()?;
                    self.sheet_readers[index] = None;
                }
            } else {
                // Adam7 rows are not available in final raster order until all
                // passes have been combined, so retain one decoded frame for reuse.
                let sheet = self.interlaced_sheets[index].as_ref().ok_or_else(|| {
                    anyhow::anyhow!("missing decoded vegetation image for {}", folder.display())
                })?;
                for row in start..end {
                    let src = (row - sheet_top) * sheet.width;
                    let dst = (row - raster_top) * layout.width + left;
                    compose_classes(
                        &mut strip[dst..dst + sheet.width],
                        &sheet.classes[src..src + sheet.width],
                        layout.has_prior_overlap[index],
                    );
                }
            }
        }
        block_mode_into(&strip, layout.width, block, output);
        if let Some(cache) = &mut self.cache {
            cache.write(top, output)?;
        }
        Ok(())
    }

    pub fn log_cache(&self) {
        if let Some(cache) = &self.cache {
            cache.log_summary("raster");
        }
    }
}

/// The most common class of every `block` x `block` pixels (ties go to the lower class). Returns the grid and its size.
pub fn block_mode(
    classes: &[u8],
    width: usize,
    height: usize,
    block: usize,
) -> (Vec<u8>, usize, usize) {
    let (wc, hc) = (width / block, height / block);
    let mut out = vec![0u8; wc * hc];
    if wc > 0 && hc > 0 {
        block_mode_into(classes, width, block, &mut out);
    }
    (out, wc, hc)
}

/// Vote blocks directly into `out`. `out.len()` is `(width / block) * row_count`.
fn block_mode_into(classes: &[u8], width: usize, block: usize, out: &mut [u8]) {
    let wc = width / block;
    assert!(wc > 0 && out.len().is_multiple_of(wc));
    let hc = out.len() / wc;
    let mut counts = [0usize; 256];
    let mut present = [0u8; 256];
    for by in 0..hc {
        for bx in 0..wc {
            let mut n_present = 0usize;
            for dy in 0..block {
                let row = (by * block + dy) * width + bx * block;
                for &c in &classes[row..row + block] {
                    if counts[c as usize] == 0 {
                        present[n_present] = c;
                        n_present += 1;
                    }
                    counts[c as usize] += 1;
                }
            }
            let (mut best, mut best_n) = (0u8, 0usize);
            for &c in &present[..n_present] {
                let n = counts[c as usize];
                if n > best_n || (n == best_n && c < best) {
                    best = c;
                    best_n = n;
                }
                counts[c as usize] = 0;
            }
            out[by * wc + bx] = best;
        }
    }
}

/// Binary dilation or erosion with a k x k square (k odd); the outside of the array counts as false.
fn window_op(src: &[bool], w: usize, h: usize, k: usize, dilate: bool) -> Vec<bool> {
    let mut dst = vec![false; w * h];
    let mut tmp = vec![false; w * h];
    let mut pass = MorphologyPass::new(k, dilate);
    pass.horizontal(src, &mut tmp, w, h);
    pass.vertical(&tmp, &mut dst, w, h);
    dst
}

/// Square morphology split so a closing can reuse one scratch buffer and write back into its source.
struct MorphologyPass {
    radius: usize,
    kernel: usize,
    dilate: bool,
    prefix: Vec<u32>,
}

impl MorphologyPass {
    fn new(k: usize, dilate: bool) -> Self {
        Self {
            radius: k / 2,
            kernel: k,
            dilate,
            prefix: Vec::new(),
        }
    }

    fn apply(&mut self, len: usize, get: &dyn Fn(usize) -> bool, set: &mut dyn FnMut(usize, bool)) {
        let radius = self.radius;
        let kernel = self.kernel;
        let dilate = self.dilate;
        self.prefix.resize(len + 1, 0);
        self.prefix[0] = 0;
        for i in 0..len {
            self.prefix[i + 1] = self.prefix[i] + get(i) as u32;
        }
        for i in 0..len {
            let (lo, hi) = (i as isize - radius as isize, i + radius);
            let count = self.prefix[(hi + 1).min(len)] - self.prefix[lo.max(0) as usize];
            let inside = lo >= 0 && hi < len;
            set(
                i,
                if dilate {
                    count > 0
                } else {
                    inside && count as usize == kernel
                },
            );
        }
    }

    fn horizontal(&mut self, src: &[bool], tmp: &mut [bool], w: usize, h: usize) {
        for y in 0..h {
            let row = &src[y * w..(y + 1) * w];
            let out_row = &mut tmp[y * w..(y + 1) * w];
            self.apply(w, &|i| row[i], &mut |i, v| out_row[i] = v);
        }
    }

    fn vertical(&mut self, tmp: &[bool], dst: &mut [bool], w: usize, h: usize) {
        let mut column = vec![false; h];
        for x in 0..w {
            self.apply(h, &|i| tmp[i * w + x], &mut |i, v| column[i] = v);
            for y in 0..h {
                dst[y * w + x] = column[y];
            }
        }
    }
}

/// Binary dilation with a k x k square (k odd); the outside of the array counts as false.
pub fn dilate(src: &[bool], w: usize, h: usize, k: usize) -> Vec<bool> {
    window_op(src, w, h, k, true)
}

/// scipy.ndimage.binary_closing with a k x k square after `np.pad(mask, pad, mode="edge")`, cropped back: gaps up to k - 1 cells close,
/// and the edge of the array is not treated as empty.
pub fn closing_padded(mask: &[bool], w: usize, h: usize, k: usize, pad: usize) -> Vec<bool> {
    let (pw, ph) = (w + 2 * pad, h + 2 * pad);
    // Dilation and erosion share one scratch buffer and write back into the padded grid.
    let mut padded = vec![false; pw * ph];
    for y in 0..ph {
        let sy = y.saturating_sub(pad).min(h - 1);
        for x in 0..pw {
            let sx = x.saturating_sub(pad).min(w - 1);
            padded[y * pw + x] = mask[sy * w + sx];
        }
    }
    let mut scratch = vec![false; pw * ph];
    let mut dilate = MorphologyPass::new(k, true);
    dilate.horizontal(&padded, &mut scratch, pw, ph);
    dilate.vertical(&scratch, &mut padded, pw, ph);
    let mut erode = MorphologyPass::new(k, false);
    erode.horizontal(&padded, &mut scratch, pw, ph);
    erode.vertical(&scratch, &mut padded, pw, ph);
    drop(scratch);
    let mut out = vec![false; w * h];
    for y in 0..h {
        out[y * w..(y + 1) * w]
            .copy_from_slice(&padded[(y + pad) * pw + pad..(y + pad) * pw + pad + w]);
    }
    out
}

/// A 4-connected component of a mask: its bounding box (relative to the mask that was labelled) and a mask cropped to the box
pub struct Component {
    pub x0: usize,
    pub y0: usize,
    pub w: usize,
    pub h: usize,
    pub cells: usize,
    pub mask: CellMask,
}

/// Raster-order occupancy, one bit per cell.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct CellMask {
    words: Vec<u64>,
}

impl CellMask {
    pub(super) fn new(cells: usize) -> Self {
        Self {
            words: vec![0; cells.div_ceil(64)],
        }
    }

    #[inline]
    pub fn contains(&self, cell: usize) -> bool {
        self.words[cell / 64] & (1 << (cell % 64)) != 0
    }

    pub(super) fn set(&mut self, cell: usize) {
        self.words[cell / 64] |= 1 << (cell % 64);
    }

    pub(super) fn set_run(&mut self, start: usize, end: usize) {
        let first = start / 64;
        let last = (end - 1) / 64;
        let left = u64::MAX << (start % 64);
        let right = u64::MAX >> (63 - (end - 1) % 64);
        if first == last {
            self.words[first] |= left & right;
        } else {
            self.words[first] |= left;
            self.words[first + 1..last].fill(u64::MAX);
            self.words[last] |= right;
        }
    }

    pub(super) fn bytes(&self) -> usize {
        self.words.capacity() * std::mem::size_of::<u64>()
    }

    /// Return whether every bit in a nonempty half-open interval is set.
    pub(super) fn covers_run(&self, start: usize, end: usize) -> bool {
        let first = start / 64;
        let last = (end - 1) / 64;
        let left = u64::MAX << (start % 64);
        let right = u64::MAX >> (63 - (end - 1) % 64);
        if first == last {
            let bits = left & right;
            return self.words[first] & bits == bits;
        }
        self.words[first] & left == left
            && self.words[last] & right == right
            && self.words[first + 1..last]
                .iter()
                .all(|&word| word == u64::MAX)
    }
}

/// The 4-connected components, in the order of their first cell in raster order (like scipy.ndimage.label)
pub fn label(mask: &[bool], w: usize, h: usize) -> Vec<Component> {
    assert_eq!(mask.len(), w * h);
    label_cells(w, h, |i| mask[i])
}

/// Components as a run index, or as masks when a fragmented grid would make the index larger than the old one-byte scratch buffer.
pub(super) enum ComponentSet {
    Runs(super::components::ComponentIndex),
    Ready(Vec<Component>),
}

impl ComponentSet {
    /// `keep` sees the cell count. Run indexes allocate a mask only for kept components.
    pub(super) fn for_each<E>(
        self,
        keep: impl Fn(usize) -> bool,
        mut emit: impl FnMut(Component) -> Result<(), E>,
    ) -> Result<(), E> {
        match self {
            Self::Runs(index) => {
                for component in index.into_components(&keep) {
                    emit(component)?;
                }
            }
            Self::Ready(components) => {
                for component in components {
                    if keep(component.cells) {
                        emit(component)?;
                    }
                }
            }
        }
        Ok(())
    }
}

pub(super) fn component_set(w: usize, h: usize, contains: impl Fn(usize) -> bool) -> ComponentSet {
    if w == 0 || h == 0 {
        return ComponentSet::Runs(super::components::ComponentIndex::new(w));
    }
    let cells = w.checked_mul(h);
    // Positions in the flood fill are u32. A grid past that limit, or one whose
    // size overflows, stays a run index with no scratch-budget check.
    let budget = cells
        .filter(|cells| *cells <= u32::MAX as usize)
        .map(|cells| cells / (2 * super::components::INDEX_BYTES_PER_RUN));
    let mut index = super::components::ComponentIndex::new(w);
    for y in 0..h {
        index.push_row_with(|x| contains(y * w + x));
        if budget.is_some_and(|budget| index.run_count() > budget) {
            return ComponentSet::Ready(label_flood_fill_with(w, h, contains));
        }
    }
    ComponentSet::Runs(index)
}

pub(super) fn label_cells(w: usize, h: usize, contains: impl Fn(usize) -> bool) -> Vec<Component> {
    let mut out = Vec::new();
    component_set(w, h, contains)
        .for_each(
            |_| true,
            |component| {
                out.push(component);
                Ok::<(), std::convert::Infallible>(())
            },
        )
        .unwrap();
    out
}

/// Label rows supplied in global north-to-south order, including across strip
/// boundaries. All strips must use the same width and source grid origin.
pub fn label_rows<'a>(rows: impl IntoIterator<Item = &'a [bool]>, width: usize) -> Vec<Component> {
    let mut index = super::components::ComponentIndex::new(width);
    for row in rows {
        index.push_row(row);
    }
    index.finish()
}

#[cfg(test)]
fn label_flood_fill(mask: &[bool], w: usize, h: usize) -> Vec<Component> {
    label_flood_fill_with(w, h, |i| mask[i])
}

fn label_flood_fill_with(w: usize, h: usize, contains: impl Fn(usize) -> bool) -> Vec<Component> {
    let mut visited = CellMask::new(w * h);
    let mut components = Vec::new();
    let mut stack: Vec<u32> = Vec::new();
    let mut cells: Vec<u32> = Vec::new();
    for start in 0..w * h {
        if !contains(start) || visited.contains(start) {
            continue;
        }
        cells.clear();
        stack.push(start as u32);
        visited.set(start);
        let (mut x0, mut y0, mut x1, mut y1) = (usize::MAX, usize::MAX, 0usize, 0usize);
        while let Some(i) = stack.pop() {
            cells.push(i);
            let (x, y) = (i as usize % w, i as usize / w);
            x0 = x0.min(x);
            x1 = x1.max(x);
            y0 = y0.min(y);
            y1 = y1.max(y);
            let mut visit = |j: usize| {
                if contains(j) && !visited.contains(j) {
                    visited.set(j);
                    stack.push(j as u32);
                }
            };
            if x > 0 {
                visit(i as usize - 1);
            }
            if x + 1 < w {
                visit(i as usize + 1);
            }
            if y > 0 {
                visit(i as usize - w);
            }
            if y + 1 < h {
                visit(i as usize + w);
            }
        }
        let (cw, ch) = (x1 - x0 + 1, y1 - y0 + 1);
        let mut crop = CellMask::new(cw * ch);
        for &i in &cells {
            let (x, y) = (i as usize % w, i as usize / w);
            crop.set((y - y0) * cw + (x - x0));
        }
        components.push(Component {
            x0,
            y0,
            w: cw,
            h: ch,
            cells: cells.len(),
            mask: crop,
        });
    }
    components
}

pub type Ring = Vec<(i32, i32)>;

pub struct TracedPolygon {
    pub exterior: Ring,
    pub holes: Vec<Ring>,
}

fn area2(ring: &[(i32, i32)]) -> i64 {
    let mut s = 0i64;
    for i in 0..ring.len() {
        let (x0, y0) = ring[i];
        let (x1, y1) = ring[(i + 1) % ring.len()];
        s += x0 as i64 * y1 as i64 - x1 as i64 * y0 as i64;
    }
    s
}

fn point_in_ring(p: (f64, f64), ring: &[(i32, i32)]) -> bool {
    let mut inside = false;
    for i in 0..ring.len() {
        let (ax, ay) = (ring[i].0 as f64, ring[i].1 as f64);
        let (bx, by) = (
            ring[(i + 1) % ring.len()].0 as f64,
            ring[(i + 1) % ring.len()].1 as f64,
        );
        if (ay > p.1) != (by > p.1) && p.0 < (bx - ax) * (p.1 - ay) / (by - ay) + ax {
            inside = !inside;
        }
    }
    inside
}

/// The outline of a mask as polygons with holes, with corners at the cell corners (x right, y down). Cells that touch only at a corner are
/// not joined (the mask is read 4-connected).
pub fn trace(mask: &[bool], w: usize, h: usize) -> Vec<TracedPolygon> {
    trace_cells(w, h, |i| mask[i])
}

pub(super) fn trace_cells(
    w: usize,
    h: usize,
    contains: impl Fn(usize) -> bool,
) -> Vec<TracedPolygon> {
    let on = |x: isize, y: isize| {
        x >= 0
            && y >= 0
            && (x as usize) < w
            && (y as usize) < h
            && contains(y as usize * w + x as usize)
    };
    // directed edges with the cell on the right (y down: clockwise on screen around an exterior)
    let mut edges: FxHashMap<(i32, i32), Vec<(i32, i32)>> = FxHashMap::default();
    for y in 0..h as isize {
        for x in 0..w as isize {
            if !on(x, y) {
                continue;
            }
            let (xi, yi) = (x as i32, y as i32);
            if !on(x, y - 1) {
                edges.entry((xi, yi)).or_default().push((xi + 1, yi));
            }
            if !on(x + 1, y) {
                edges
                    .entry((xi + 1, yi))
                    .or_default()
                    .push((xi + 1, yi + 1));
            }
            if !on(x, y + 1) {
                edges
                    .entry((xi + 1, yi + 1))
                    .or_default()
                    .push((xi, yi + 1));
            }
            if !on(x - 1, y) {
                edges.entry((xi, yi + 1)).or_default().push((xi, yi));
            }
        }
    }

    let mut rings: Vec<Ring> = Vec::new();
    // start from vertices with one way out first, so that a ring never starts at a corner shared with another ring
    let mut starts: Vec<(i32, i32)> = edges.keys().copied().collect();
    starts.sort_unstable_by_key(|v| (edges[v].len(), v.1, v.0));
    for start in starts {
        while edges.get(&start).is_some_and(|e| !e.is_empty()) {
            let mut ring = vec![start];
            let mut v = start;
            let mut prev_dir: Option<(i32, i32)> = None;
            loop {
                let outs = edges
                    .get_mut(&v)
                    .expect("every vertex of a ring has a way out");
                let pick = if outs.len() == 1 {
                    0
                } else {
                    // two ways out at a corner shared by two cells: turn right, around the cell the ring has been following
                    let (dx, dy) = prev_dir.expect("a ring starts at a vertex with one way out");
                    let right = (-dy, dx);
                    outs.iter()
                        .position(|o| (o.0 - v.0, o.1 - v.1) == right)
                        .unwrap_or(0)
                };
                let next = outs.swap_remove(pick);
                prev_dir = Some((next.0 - v.0, next.1 - v.1));
                v = next;
                if v == start {
                    break;
                }
                ring.push(v);
            }
            // keep only the corners: drop the vertices in the middle of a straight run
            let n = ring.len();
            let mut corners = Vec::with_capacity(n);
            for i in 0..n {
                let (a, b, c) = (ring[(i + n - 1) % n], ring[i], ring[(i + 1) % n]);
                if (b.0 - a.0, b.1 - a.1) != (c.0 - b.0, c.1 - b.1) {
                    corners.push(b);
                }
            }
            rings.push(corners);
        }
    }

    let mut polygons: Vec<TracedPolygon> = Vec::new();
    let mut holes: Vec<Ring> = Vec::new();
    let mut exterior_bounds = rstar::RTree::new();
    for ring in rings {
        if area2(&ring) > 0 {
            let (min_x, max_x) = ring
                .iter()
                .map(|point| point.0)
                .fold((i32::MAX, i32::MIN), |(min, max), x| {
                    (min.min(x), max.max(x))
                });
            let (min_y, max_y) = ring
                .iter()
                .map(|point| point.1)
                .fold((i32::MAX, i32::MIN), |(min, max), y| {
                    (min.min(y), max.max(y))
                });
            let index = polygons.len();
            exterior_bounds.insert(ExteriorBounds {
                envelope: rstar::AABB::from_corners(
                    (f64::from(min_x), f64::from(min_y)),
                    (f64::from(max_x), f64::from(max_y)),
                ),
                index,
            });
            polygons.push(TracedPolygon {
                exterior: ring,
                holes: Vec::new(),
            });
        } else {
            holes.push(ring);
        }
    }
    for hole in holes {
        // a point just inside the hole's first edge identifies the exterior it belongs to
        let (a, b) = (hole[0], hole[1 % hole.len()]);
        let probe = ((a.0 + b.0) as f64 / 2.0, (a.1 + b.1) as f64 / 2.0);
        let point_envelope = rstar::AABB::from_point((probe.0, probe.1));
        let owner = exterior_bounds
            .locate_in_envelope_intersecting(&point_envelope)
            .filter(|candidate| point_in_ring(probe, &polygons[candidate.index].exterior))
            .map(|candidate| candidate.index)
            // Preserve the original first-containing-exterior behavior even
            // though R-tree query results are not ordered.
            .min()
            .unwrap_or(0);
        polygons[owner].holes.push(hole);
    }
    polygons
}

struct ExteriorBounds {
    envelope: rstar::AABB<(f64, f64)>,
    index: usize,
}

impl rstar::RTreeObject for ExteriorBounds {
    type Envelope = rstar::AABB<(f64, f64)>;

    fn envelope(&self) -> Self::Envelope {
        self.envelope
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn water_reader_rejects_malformed_rows_with_line_numbers() {
        let root = std::env::temp_dir().join(format!("vt_water_validation_{}", std::process::id()));
        std::fs::create_dir_all(&root).unwrap();
        let path = root.join("water.txt");
        std::fs::write(&path, "1 2 0 5\n3 nope 1 4\n").unwrap();

        let error = read_water(&root).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("water.txt:2: invalid y coordinate")
        );
        std::fs::write(&path, "1 2 0 5\n3 4 1 4\n").unwrap();
        assert_eq!(read_water(&root).unwrap(), [(3, 4)]);

        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn aligned_bounds_check_coordinate_range_and_preserve_rounding() {
        assert_eq!(aligned_bound(10.0, 3, f64::floor).unwrap(), 9);
        assert_eq!(aligned_bound(10.0, 3, f64::ceil).unwrap(), 12);
        assert!(aligned_bound(f64::MAX, 3, f64::ceil).is_err());
    }

    #[test]
    fn spatial_overlap_index_matches_ordered_rectangle_scan() {
        let bounds = [
            (0.0, 0.0, 10.0, 10.0),
            (10.0, 0.0, 20.0, 10.0),
            (3.0, 4.0, 8.0, 9.0),
            (30.0, 30.0, 40.0, 40.0),
            (7.0, 8.0, 11.0, 12.0),
        ];
        let expected: Vec<_> = bounds
            .iter()
            .enumerate()
            .map(|(index, current)| {
                bounds[..index].iter().any(|previous| {
                    current.0 < previous.2
                        && previous.0 < current.2
                        && current.1 < previous.3
                        && previous.1 < current.3
                })
            })
            .collect();
        assert_eq!(prior_sheet_overlaps(&bounds), expected);
    }

    #[test]
    fn water_cell_offsets_reject_coordinate_overflow() {
        assert!(offset_water_cells([(i64::MAX, 0)], 1, 0).is_err());
        assert_eq!(offset_water_cells([(2, 3)], -1, 1).unwrap(), [(1, 4)]);
    }

    #[test]
    fn world_file_rejects_rotation_and_non_finite_origins() {
        let root = std::env::temp_dir().join(format!("vt_pgw_validation_{}", std::process::id()));
        std::fs::create_dir_all(&root).unwrap();
        let path = root.join("vegetation.pgw");

        for contents in ["1\n0.1\n0\n-1\n10\n20\n", "1\n0\n0\n-1\nNaN\n20\n"] {
            std::fs::write(&path, contents).unwrap();
            assert!(read_pgw(&path).is_err(), "accepted {contents:?}");
        }

        std::fs::write(&path, "1\n0\n0\n-1\n10\n20\n").unwrap();
        assert_eq!(read_pgw(&path).unwrap(), (10, 20));
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn sequential_sheet_rejects_corrupt_png_image_data() {
        let root = std::env::temp_dir().join(format!("vt_png_trailer_{}", std::process::id()));
        std::fs::create_dir_all(&root).unwrap();
        let path = root.join("vegetation.png");
        let file = std::fs::File::create(&path).unwrap();
        let mut encoder = png::Encoder::new(file, 1, 1);
        encoder.set_color(png::ColorType::Indexed);
        encoder.set_depth(png::BitDepth::Eight);
        encoder.set_palette(vec![0; 256 * 3]);
        encoder
            .write_header()
            .unwrap()
            .write_image_data(&[PALETTE_YELLOW])
            .unwrap();

        let mut bytes = std::fs::read(&path).unwrap();
        let mut chunk = 8;
        loop {
            let length = u32::from_be_bytes(bytes[chunk..chunk + 4].try_into().unwrap()) as usize;
            if &bytes[chunk + 4..chunk + 8] == b"IDAT" {
                bytes[chunk + 8 + length] ^= 1;
                break;
            }
            chunk += length + 12;
            assert!(chunk < bytes.len(), "PNG has no image data chunk");
        }
        std::fs::write(&path, bytes).unwrap();

        let mut sheet = SequentialSheet::new(open_sheet_decoder(&root).unwrap());
        let result = match sheet.next_row() {
            Ok(_) => sheet.finish(),
            Err(error) => Err(error),
        };
        assert!(result.is_err());
    }

    #[test]
    fn aligned_mosaics_share_block_and_water_coordinates() {
        let root = std::env::temp_dir().join(format!("vt_aligned_{}", std::process::id()));
        let write_sheet = |name: &str, x: i64, y: i64, class: u8| {
            let path = root.join(name);
            std::fs::create_dir_all(&path).unwrap();
            std::fs::write(
                path.join("vegetation.pgw"),
                format!("1\n0\n0\n-1\n{x}\n{y}\n"),
            )
            .unwrap();
            std::fs::write(path.join("water.txt"), "1 1 1 1\n").unwrap();
            let file = std::fs::File::create(path.join("vegetation.png")).unwrap();
            let mut encoder = png::Encoder::new(file, 6, 6);
            encoder.set_color(png::ColorType::Indexed);
            encoder.set_depth(png::BitDepth::Eight);
            encoder.set_palette(vec![0; 256 * 3]);
            encoder
                .write_header()
                .unwrap()
                .write_image_data(&[class; 36])
                .unwrap();
            path
        };
        let west = write_sheet("west", -8, 8, PALETTE_YELLOW);
        let east = write_sheet("east", -2, 7, PALETTE_FIRST_GREEN);
        let full = read_mosaic_aligned(&[west.clone(), east.clone()], 3).unwrap();
        let part = read_mosaic_aligned(std::slice::from_ref(&east), 3).unwrap();
        assert_eq!((full.x0, full.y0), (-9, 9));
        assert_eq!((part.x0, part.y0), (-3, 9));
        let (full_grid, fw, _) = block_mode(&full.classes, full.width, full.height, 3);
        let (part_grid, pw, ph) = block_mode(&part.classes, part.width, part.height, 3);
        let dx = ((part.x0 - full.x0) / 3) as usize;
        // Ignore the first block, where the west sheet supplies extra context.
        for y in 0..ph {
            for x in 1..pw {
                assert_eq!(full_grid[y * fw + x + dx], part_grid[y * pw + x]);
            }
        }
        assert_eq!(
            full.water[1],
            (part.water[0].0 + dx as i64, part.water[0].1)
        );
        let legacy = read_mosaic(&[west.clone(), east.clone()]).unwrap();
        assert_eq!(
            (legacy.x0, legacy.y0, legacy.width, legacy.height),
            (-8, 8, 12, 7)
        );
        let overlay = write_sheet("background", -5, 7, 0);
        let distant = write_sheet("distant", 10, -10, PALETTE_FIRST_GREEN);
        for folders in [
            vec![west.clone(), east.clone()],
            vec![east.clone(), west.clone()],
            vec![west.clone(), east.clone(), overlay],
            vec![west.clone(), distant],
        ] {
            for alignment in [1, 3] {
                let full = read_mosaic_aligned(&folders, alignment).unwrap();
                let (expected, w, h) = block_mode(&full.classes, full.width, full.height, 3);
                for rows in [1, 2, 4, 100] {
                    let strip = read_block_grid(&folders, alignment, 3, rows).unwrap();
                    assert_eq!(
                        (strip.x0, strip.y0, strip.width, strip.height),
                        (full.x0, full.y0, w, h)
                    );
                    assert_eq!(strip.classes, expected);
                    assert_eq!(strip.water, full.water);
                }
            }
        }
        assert!(read_block_grid(std::slice::from_ref(&west), 3, 3, 0).is_err());
        let folders = [west.clone(), east.clone()];
        let expected = read_block_grid(&folders, 3, 3, 1).unwrap();
        let cache = root.join("cache");
        let first = read_block_grid_cached(&folders, 3, 3, 1, Some(&cache)).unwrap();
        assert_eq!(first.classes, expected.classes);
        let directory = std::fs::read_dir(&cache)
            .unwrap()
            .next()
            .unwrap()
            .unwrap()
            .path();
        let strip = directory.join("0.bin");
        let original = std::fs::read(&strip).unwrap();
        let mut damaged = original.clone();
        *damaged.last_mut().unwrap() ^= 1;
        std::fs::write(&strip, damaged).unwrap();
        std::fs::remove_file(directory.join("1.bin")).unwrap();
        std::fs::write(directory.join("1-abandoned.partial"), b"incomplete").unwrap();
        let recovered = read_block_grid_cached(&folders, 3, 3, 1, Some(&cache)).unwrap();
        assert_eq!(recovered.classes, expected.classes);
        assert_eq!(std::fs::read(strip).unwrap(), original);
        assert!(directory.join("1.bin").exists());
        std::fs::write(west.join("vegetation.pgw"), "1\n0\n0\n-1\n-11\n8\n").unwrap();
        let updated = read_block_grid_cached(&folders, 3, 3, 1, Some(&cache)).unwrap();
        assert_eq!(
            updated.classes,
            read_block_grid(&folders, 3, 3, 1).unwrap().classes
        );
        assert_ne!(updated.x0, expected.x0);
        assert_eq!(std::fs::read_dir(cache).unwrap().count(), 2);
        let overlap = read_mosaic(&[east.clone(), east]).unwrap();
        assert!(overlap.classes.iter().all(|&c| c == FIRST_GREEN));
        std::fs::remove_dir_all(root).unwrap();
    }

    fn mask_of(rows: &[&str]) -> (Vec<bool>, usize, usize) {
        let h = rows.len();
        let w = rows[0].len();
        (
            rows.iter()
                .flat_map(|r| r.chars().map(|c| c == '#'))
                .collect(),
            w,
            h,
        )
    }

    fn rows_of(mask: &[bool], w: usize) -> Vec<String> {
        mask.chunks(w)
            .map(|r| r.iter().map(|&b| if b { '#' } else { '.' }).collect())
            .collect()
    }

    #[test]
    fn block_mode_takes_the_most_common_class_and_the_lower_on_a_tie() {
        // 4x2 pixels, blocks of 2: left block 1,1,0,2 -> class 1 (twice); right block 3,3,2,2 -> tie of 2 and 3 -> 2
        let classes = [1, 1, 3, 3, 0, 2, 2, 2];
        let (grid, wc, hc) = block_mode(&classes, 4, 2, 2);
        assert_eq!((wc, hc), (2, 1));
        assert_eq!(grid, vec![1, 2]);
    }

    #[test]
    fn closing_fills_gaps_narrower_than_the_square_and_keeps_the_edge() {
        // scipy: np.pad(edge, 3), binary_closing(5x5), crop, for this mask (computed with scipy 1.17)
        let (mask, w, h) = mask_of(&[
            "###...##.#",
            "###...##..",
            "..........",
            "...#..#...",
            "...#..#...",
            "...#..#...",
            "..........",
            "#........#",
            "#........#",
            "#........#",
        ]);
        let expected = [
            "##########",
            "########..",
            "...####...",
            "...####...",
            "...####...",
            "...####...",
            "..........",
            "#........#",
            "#........#",
            "#........#",
        ];
        let got = rows_of(&closing_padded(&mask, w, h, 5, 5), w);
        assert_eq!(got, expected.map(String::from).to_vec());
    }

    #[test]
    fn labels_are_4_connected_and_in_raster_order() {
        let (mask, w, h) = mask_of(&["#..#", ".#..", "...#", "##.#"]);
        let comps = label(&mask, w, h);
        // the diagonal neighbours do not join: (0,0), (3,0), (1,1), the right column from (3,2), and (0,3)-(1,3)
        let sizes: Vec<_> = comps.iter().map(|c| (c.x0, c.y0, c.cells)).collect();
        assert_eq!(
            sizes,
            vec![(0, 0, 1), (3, 0, 1), (1, 1, 1), (3, 2, 2), (0, 3, 2)]
        );
    }

    #[test]
    fn streamed_components_match_flood_fill_for_every_four_by_four_mask() {
        for bits in 0u32..(1 << 16) {
            let mask: Vec<bool> = (0..16).map(|i| bits & (1 << i) != 0).collect();
            let expected = label_flood_fill(&mask, 4, 4);
            let actual = label_rows(mask.chunks_exact(4), 4);
            assert_eq!(actual.len(), expected.len(), "mask {bits}");
            for (a, b) in actual.iter().zip(&expected) {
                assert_eq!(
                    (a.x0, a.y0, a.w, a.h, a.cells),
                    (b.x0, b.y0, b.w, b.h, b.cells),
                    "mask {bits}"
                );
                assert_eq!(a.mask, b.mask, "mask {bits}");
            }
        }
    }

    #[test]
    fn streamed_components_match_flood_fill_on_larger_patterns() {
        for seed in 0..32usize {
            let mask: Vec<bool> = (0..(37 * 29))
                .map(|i| ((i * 71 + seed * 31) ^ (i * i + seed)) % 17 < seed % 18)
                .collect();
            let expected = label_flood_fill(&mask, 37, 29);
            let actual = label_rows(mask.chunks_exact(37), 37);
            assert_eq!(actual.len(), expected.len());
            for (a, b) in actual.iter().zip(&expected) {
                assert_eq!(
                    (a.x0, a.y0, a.w, a.h, a.cells),
                    (b.x0, b.y0, b.w, b.h, b.cells)
                );
                assert_eq!(a.mask, b.mask);
            }
        }
    }

    #[test]
    fn adaptive_labeling_preserves_both_dense_and_fragmented_masks() {
        for mask in [
            vec![true; 128 * 128],
            (0..128 * 128)
                .map(|i| (i / 128 + i % 128) % 2 == 0)
                .collect(),
        ] {
            let expected = label_flood_fill(&mask, 128, 128);
            let actual = label(&mask, 128, 128);
            assert_eq!(actual.len(), expected.len());
            for (a, b) in actual.iter().zip(&expected) {
                assert_eq!(
                    (a.x0, a.y0, a.w, a.h, a.cells),
                    (b.x0, b.y0, b.w, b.h, b.cells)
                );
                assert_eq!(a.mask, b.mask);
            }
        }
    }

    #[test]
    fn traces_a_square_with_a_hole() {
        let (mask, w, h) = mask_of(&["####", "#..#", "#..#", "####"]);
        let polygons = trace(&mask, w, h);
        assert_eq!(polygons.len(), 1);
        assert_eq!(polygons[0].exterior.len(), 4);
        assert_eq!(area2(&polygons[0].exterior), 32);
        assert_eq!(polygons[0].holes.len(), 1);
        assert_eq!(area2(&polygons[0].holes[0]), -8);
    }

    #[test]
    fn cells_that_touch_at_a_corner_are_separate_polygons() {
        let (mask, w, h) = mask_of(&["#.", ".#"]);
        let polygons = trace(&mask, w, h);
        assert_eq!(polygons.len(), 2);
        assert!(
            polygons
                .iter()
                .all(|p| p.exterior.len() == 4 && area2(&p.exterior) == 2)
        );
    }

    #[test]
    fn an_l_shape_has_six_corners() {
        let (mask, w, h) = mask_of(&["#.", "##"]);
        let polygons = trace(&mask, w, h);
        assert_eq!(polygons[0].exterior.len(), 6);
        assert_eq!(area2(&polygons[0].exterior), 6);
    }
}
