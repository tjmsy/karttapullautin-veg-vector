//! Cuts the features into Web Mercator tiles of one zoom level, clips them with a buffer and encodes the tiles as MVT.

use super::features::{Features, LineFeature, PointFeature, PolygonFeature};
use super::mvt::{self, EXTENT, Layer, Point};
use super::pmtiles::tile_id;
use super::project::MERCATOR_ORIGIN;
use geo::{BooleanOps, Coord, LineString, Polygon};
use rayon::prelude::*;

/// How far a tile's geometry runs past its edge, in tile units
pub const BUFFER_UNITS: f64 = 64.0;

/// The layers in the order they have in a tile, with their names
pub const LAYER_NAMES: [&str; 5] = ["contour", "formline", "cliff", "knoll", "vegetation"];

/// One parent tile and its descendants, assigned to a single build.
#[derive(Clone, Copy, Debug)]
pub struct TileOwner {
    zoom: u8,
    x: u32,
    y: u32,
}

impl std::str::FromStr for TileOwner {
    type Err = anyhow::Error;

    fn from_str(value: &str) -> anyhow::Result<Self> {
        let (zoom, coordinates) = value
            .split_once('/')
            .ok_or_else(|| anyhow::anyhow!("tile owner must be z/x/y"))?;
        let (x, y) = coordinates
            .split_once('/')
            .ok_or_else(|| anyhow::anyhow!("tile owner must be z/x/y"))?;
        anyhow::ensure!(!y.contains('/'), "tile owner must be z/x/y");
        let owner = Self {
            zoom: zoom.parse()?,
            x: x.parse()?,
            y: y.parse()?,
        };
        anyhow::ensure!(owner.zoom <= 31, "tile owner zoom must be <= 31");
        let limit = 1u32 << owner.zoom;
        anyhow::ensure!(
            owner.x < limit && owner.y < limit,
            "tile owner coordinates exceed zoom bounds"
        );
        Ok(owner)
    }
}

impl TileOwner {
    pub fn validate_zoom(self, zoom: u8) -> anyhow::Result<()> {
        anyhow::ensure!(
            zoom >= self.zoom && zoom <= 31,
            "output zoom must be between the owner zoom and 31"
        );
        Ok(())
    }

    pub fn contains(self, zoom: u8, x: u32, y: u32) -> bool {
        zoom >= self.zoom
            && zoom <= 31
            && x >> (zoom - self.zoom) == self.x
            && y >> (zoom - self.zoom) == self.y
    }
}

#[derive(Default, Clone, Debug)]
pub struct TileRefs {
    pub contour: Vec<u32>,
    pub formline: Vec<u32>,
    pub cliff: Vec<u32>,
    pub knoll: Vec<u32>,
    pub vegetation: Vec<u32>,
}

#[derive(Clone, Copy, Debug)]
struct Rect {
    minx: f64,
    miny: f64,
    maxx: f64,
    maxy: f64,
}

impl Rect {
    fn expand(&self, by: f64) -> Rect {
        Rect {
            minx: self.minx - by,
            miny: self.miny - by,
            maxx: self.maxx + by,
            maxy: self.maxy + by,
        }
    }

    fn contains_rect(&self, other: &Rect) -> bool {
        other.minx >= self.minx
            && other.maxx <= self.maxx
            && other.miny >= self.miny
            && other.maxy <= self.maxy
    }

    fn polygon(&self) -> Polygon<f64> {
        Polygon::new(
            LineString::from(vec![
                (self.minx, self.miny),
                (self.maxx, self.miny),
                (self.maxx, self.maxy),
                (self.minx, self.maxy),
                (self.minx, self.miny),
            ]),
            vec![],
        )
    }
}

/// Tile size in Web Mercator metres at a zoom level
pub fn tile_size(zoom: u8) -> f64 {
    2.0 * MERCATOR_ORIGIN / (1u64 << zoom) as f64
}

fn tile_rect(zoom: u8, tx: u32, ty: u32) -> Rect {
    let size = tile_size(zoom);
    Rect {
        minx: -MERCATOR_ORIGIN + tx as f64 * size,
        maxx: -MERCATOR_ORIGIN + (tx + 1) as f64 * size,
        maxy: MERCATOR_ORIGIN - ty as f64 * size,
        miny: MERCATOR_ORIGIN - (ty + 1) as f64 * size,
    }
}

fn bounds_of(points: impl Iterator<Item = (f64, f64)>) -> Option<Rect> {
    let mut r: Option<Rect> = None;
    for (x, y) in points {
        r = Some(match r {
            None => Rect {
                minx: x,
                miny: y,
                maxx: x,
                maxy: y,
            },
            Some(r) => Rect {
                minx: r.minx.min(x),
                miny: r.miny.min(y),
                maxx: r.maxx.max(x),
                maxy: r.maxy.max(y),
            },
        });
    }
    r
}

/// The tiles that world metres bounds (min x, min y, max x, max y) touch at a zoom
pub fn tiles_of_bounds(
    (minx, miny, maxx, maxy): (f64, f64, f64, f64),
    zoom: u8,
) -> (std::ops::RangeInclusive<u32>, std::ops::RangeInclusive<u32>) {
    tiles_of(
        &Rect {
            minx,
            miny,
            maxx,
            maxy,
        },
        zoom,
    )
}

/// Which tiles a feature with these bounds touches
fn tiles_of(
    bounds: &Rect,
    zoom: u8,
) -> (std::ops::RangeInclusive<u32>, std::ops::RangeInclusive<u32>) {
    let size = tile_size(zoom);
    let max = (1u64 << zoom) as f64 - 1.0;
    let tx0 = ((bounds.minx + MERCATOR_ORIGIN) / size)
        .floor()
        .clamp(0.0, max) as u32;
    let tx1 = ((bounds.maxx + MERCATOR_ORIGIN) / size)
        .floor()
        .clamp(0.0, max) as u32;
    let ty0 = ((MERCATOR_ORIGIN - bounds.maxy) / size)
        .floor()
        .clamp(0.0, max) as u32;
    let ty1 = ((MERCATOR_ORIGIN - bounds.miny) / size)
        .floor()
        .clamp(0.0, max) as u32;
    (tx0..=tx1, ty0..=ty1)
}

type TileEnvelope = rstar::AABB<[i64; 2]>;

pub(super) struct TileRange<T> {
    envelope: TileEnvelope,
    pub data: T,
}

impl<T> TileRange<T> {
    pub fn new(
        xs: std::ops::RangeInclusive<u32>,
        ys: std::ops::RangeInclusive<u32>,
        data: T,
    ) -> Self {
        Self {
            envelope: TileEnvelope::from_corners(
                [i64::from(*xs.start()), i64::from(*ys.start())],
                [i64::from(*xs.end()), i64::from(*ys.end())],
            ),
            data,
        }
    }
}

impl<T> rstar::RTreeObject for TileRange<T> {
    type Envelope = TileEnvelope;

    fn envelope(&self) -> TileEnvelope {
        self.envelope
    }
}

fn subtree_bounds(target_zoom: u8, z: u8, x: u32, y: u32) -> TileEnvelope {
    let scale = 1i64 << (target_zoom - z);
    let (left, top) = (i64::from(x) * scale, i64::from(y) * scale);
    TileEnvelope::from_corners([left, top], [left + scale - 1, top + scale - 1])
}

#[derive(Clone, Copy)]
enum LayerRef {
    Contour(u32),
    Formline(u32),
    Cliff(u32),
    Knoll(u32),
    Vegetation(u32),
}

/// Visit candidates in PMTiles order, retaining the references of only the
/// current tile. Feature envelopes are stored once, even for large polygons.
pub(super) fn visit_tiles<E>(
    features: &Features,
    zoom: u8,
    owner: Option<TileOwner>,
    mut visit: impl FnMut(u64, u32, u32, &TileRefs) -> Result<(), E>,
) -> Result<(), E> {
    let root = owner.unwrap_or(TileOwner {
        zoom: 0,
        x: 0,
        y: 0,
    });
    let root_bounds = subtree_bounds(zoom, root.zoom, root.x, root.y);
    let buffer = tile_size(zoom) * BUFFER_UNITS / EXTENT as f64;
    let mut ranges = Vec::new();
    let mut add = |bounds: Option<Rect>, data| {
        if let Some(bounds) = bounds {
            let (xs, ys) = tiles_of(&bounds.expand(buffer), zoom);
            let range = TileRange::new(xs, ys, data);
            if rstar::Envelope::intersects(&root_bounds, &range.envelope) {
                ranges.push(range);
            }
        }
    };
    for (i, f) in features.contour.iter().enumerate() {
        add(
            bounds_of(f.line.coords().map(|c| (c.x, c.y))),
            LayerRef::Contour(i as u32),
        );
    }
    for (i, f) in features.formline.iter().enumerate() {
        add(
            bounds_of(f.line.coords().map(|c| (c.x, c.y))),
            LayerRef::Formline(i as u32),
        );
    }
    for (i, f) in features.cliff.iter().enumerate() {
        add(
            bounds_of(f.line.coords().map(|c| (c.x, c.y))),
            LayerRef::Cliff(i as u32),
        );
    }
    for (i, f) in features.knoll.iter().enumerate() {
        add(
            bounds_of(std::iter::once(f.point.x_y())),
            LayerRef::Knoll(i as u32),
        );
    }
    for (i, f) in features.vegetation.iter().enumerate() {
        add(
            bounds_of(f.polygon.exterior().coords().map(|c| (c.x, c.y))),
            LayerRef::Vegetation(i as u32),
        );
    }

    fn walk<E>(
        tree: &rstar::RTree<TileRange<LayerRef>>,
        zoom: u8,
        z: u8,
        x: u32,
        y: u32,
        visit: &mut impl FnMut(u64, u32, u32, &TileRefs) -> Result<(), E>,
    ) -> Result<(), E> {
        let area = subtree_bounds(zoom, z, x, y);
        let mut hits = tree.locate_in_envelope_intersecting(&area).peekable();
        if hits.peek().is_none() {
            return Ok(());
        }
        if z == zoom {
            let mut refs = TileRefs::default();
            for hit in hits {
                match hit.data {
                    LayerRef::Contour(i) => refs.contour.push(i),
                    LayerRef::Formline(i) => refs.formline.push(i),
                    LayerRef::Cliff(i) => refs.cliff.push(i),
                    LayerRef::Knoll(i) => refs.knoll.push(i),
                    LayerRef::Vegetation(i) => refs.vegetation.push(i),
                }
            }
            for layer in [
                &mut refs.contour,
                &mut refs.formline,
                &mut refs.cliff,
                &mut refs.knoll,
                &mut refs.vegetation,
            ] {
                layer.sort_unstable();
            }
            return visit(tile_id(z, x, y), x, y, &refs);
        }
        drop(hits);
        // A PMTiles Hilbert parent covers one contiguous interval at any
        // descendant zoom. Order its four children by their Hilbert IDs.
        let mut children = [
            (2 * x, 2 * y),
            (2 * x + 1, 2 * y),
            (2 * x, 2 * y + 1),
            (2 * x + 1, 2 * y + 1),
        ];
        children.sort_unstable_by_key(|&(cx, cy)| tile_id(z + 1, cx, cy));
        for (cx, cy) in children {
            walk(tree, zoom, z + 1, cx, cy, visit)?;
        }
        Ok(())
    }

    let tree = rstar::RTree::bulk_load(ranges);
    walk(&tree, zoom, root.zoom, root.x, root.y, &mut visit)
}

pub(super) struct EncodedTile {
    pub id: u64,
    pub x: u32,
    pub y: u32,
    pub bytes: Vec<u8>,
    pub counts: LayerCounts,
}

struct PendingTile {
    id: u64,
    x: u32,
    y: u32,
    refs: TileRefs,
    years: Option<(u16, u16)>,
}

fn collect_pending(
    features: &Features,
    zoom: u8,
    owner: Option<TileOwner>,
    years: &rstar::RTree<TileRange<u16>>,
) -> Vec<PendingTile> {
    let mut pending = Vec::new();
    visit_tiles(features, zoom, owner, |id, x, y, refs| {
        pending.push(PendingTile {
            id,
            x,
            y,
            refs: refs.clone(),
            years: scan_years_at(years, x, y),
        });
        Ok::<(), std::convert::Infallible>(())
    })
    .unwrap();
    pending
}

fn tile_pool(threads: usize) -> anyhow::Result<rayon::ThreadPool> {
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .map_err(|error| anyhow::anyhow!("tile thread pool: {error}"))
}

fn encode_raw(builder: &TileBuilder, tile: &PendingTile) -> Option<EncodedTile> {
    let mut counts = LayerCounts::default();
    let bytes = builder.build_with_years(tile.x, tile.y, &tile.refs, &mut counts, tile.years)?;
    Some(EncodedTile {
        id: tile.id,
        x: tile.x,
        y: tile.y,
        bytes,
        counts,
    })
}

pub(super) struct CompressedTile {
    pub id: u64,
    pub x: u32,
    pub y: u32,
    /// Uncompressed MVT length. Statistics count this, not the gzip size.
    pub raw_len: usize,
    pub gzip: Vec<u8>,
    /// Present when the caller also writes `z/x/y.pbf`.
    pub raw: Option<Vec<u8>>,
    pub counts: LayerCounts,
}

fn encode_compressed(
    builder: &TileBuilder,
    tile: &PendingTile,
    keep_raw: bool,
) -> Option<CompressedTile> {
    let encoded = encode_raw(builder, tile)?;
    let gzip = super::pmtiles::gzip(&encoded.bytes);
    let raw_len = encoded.bytes.len();
    Some(CompressedTile {
        id: encoded.id,
        x: encoded.x,
        y: encoded.y,
        raw_len,
        gzip,
        raw: keep_raw.then_some(encoded.bytes),
        counts: encoded.counts,
    })
}

/// Encode every visited tile. `threads` is the same pool size as polygon
/// generation (0 = all cores). Results stay in visit order, so a later
/// sequential write matches the single-thread archive.
#[cfg(test)]
pub(super) fn encode_tiles(
    builder: &TileBuilder,
    zoom: u8,
    owner: Option<TileOwner>,
    threads: usize,
    years: &rstar::RTree<TileRange<u16>>,
) -> anyhow::Result<Vec<EncodedTile>> {
    let pending = collect_pending(builder.features, zoom, owner, years);
    if pending.is_empty() {
        return Ok(Vec::new());
    }
    let pool = tile_pool(threads)?;
    Ok(pool.install(|| {
        pending
            .par_iter()
            .filter_map(|tile| encode_raw(builder, tile))
            .collect()
    }))
}

/// Encode and gzip tiles in visit order, a few batches ahead of `consume`.
/// Gzip runs on the pool. The next batch is encoded while `consume` writes the current one,
/// and only those batches of tile bytes are retained.
pub(super) fn consume_encoded_tiles(
    builder: &TileBuilder,
    zoom: u8,
    owner: Option<TileOwner>,
    threads: usize,
    years: &rstar::RTree<TileRange<u16>>,
    keep_raw: bool,
    mut consume: impl FnMut(CompressedTile) -> anyhow::Result<()>,
) -> anyhow::Result<LayerCounts> {
    let pending = collect_pending(builder.features, zoom, owner, years);
    if pending.is_empty() {
        return Ok(LayerCounts::default());
    }
    let pool = tile_pool(threads)?;
    let width = pool.current_num_threads().max(1) * 2;
    let mut counts = LayerCounts::default();
    let encode_slice = |tiles: &[PendingTile]| -> Vec<CompressedTile> {
        pool.install(|| {
            tiles
                .par_iter()
                .filter_map(|tile| encode_compressed(builder, tile, keep_raw))
                .collect()
        })
    };
    let tiles: &[PendingTile] = &pending;
    std::thread::scope(|scope| -> anyhow::Result<()> {
        let first = width.min(tiles.len());
        let mut start = first;
        let mut job = scope.spawn(move || encode_slice(&tiles[..first]));
        loop {
            let encoded = job.join().expect("tile encoder thread");
            let next = (start + width).min(tiles.len());
            let next_job = if start < tiles.len() {
                let (range_start, range_end, tiles) = (start, next, tiles);
                Some(scope.spawn(move || encode_slice(&tiles[range_start..range_end])))
            } else {
                None
            };
            for tile in encoded {
                for (total, count) in counts.0.iter_mut().zip(tile.counts.0) {
                    *total += count;
                }
                consume(tile)?;
            }
            match next_job {
                Some(next_job) => {
                    job = next_job;
                    start = next;
                }
                None => break,
            }
        }
        Ok(())
    })?;
    Ok(counts)
}

/// The tiles that have anything in them, in tile ID order.
pub fn index_tiles(features: &Features, zoom: u8) -> Vec<(u64, u32, u32, TileRefs)> {
    let mut out = Vec::new();
    visit_tiles(features, zoom, None, |id, x, y, refs| {
        out.push((id, x, y, refs.clone()));
        Ok::<_, std::convert::Infallible>(())
    })
    .unwrap();
    out
}

/// World metres to tile units, y down
fn quantize(x: f64, y: f64, tile: &Rect, size: f64) -> Point {
    (
        ((x - tile.minx) / size * EXTENT as f64).round() as i32,
        ((tile.maxy - y) / size * EXTENT as f64).round() as i32,
    )
}

/// Liang-Barsky: the part of the segment inside the rectangle, as parameters along the segment
fn clip_segment(a: (f64, f64), b: (f64, f64), r: &Rect) -> Option<(f64, f64)> {
    let (dx, dy) = (b.0 - a.0, b.1 - a.1);
    let (mut t0, mut t1) = (0.0f64, 1.0f64);
    for (p, q) in [
        (-dx, a.0 - r.minx),
        (dx, r.maxx - a.0),
        (-dy, a.1 - r.miny),
        (dy, r.maxy - a.1),
    ] {
        if p == 0.0 {
            if q < 0.0 {
                return None;
            }
        } else {
            let t = q / p;
            if p < 0.0 {
                if t > t1 {
                    return None;
                }
                t0 = t0.max(t);
            } else {
                if t < t0 {
                    return None;
                }
                t1 = t1.min(t);
            }
        }
    }
    Some((t0, t1))
}

/// The pieces of a line inside the rectangle
fn clip_line(points: &[Coord<f64>], r: &Rect) -> Vec<Vec<(f64, f64)>> {
    let mut pieces = Vec::new();
    let mut current: Vec<(f64, f64)> = Vec::new();
    for w in points.windows(2) {
        let (a, b) = ((w[0].x, w[0].y), (w[1].x, w[1].y));
        match clip_segment(a, b, r) {
            None => {
                if current.len() >= 2 {
                    pieces.push(std::mem::take(&mut current));
                } else {
                    current.clear();
                }
            }
            Some((t0, t1)) => {
                let at = |t: f64| (a.0 + (b.0 - a.0) * t, a.1 + (b.1 - a.1) * t);
                if current.is_empty() {
                    current.push(at(t0));
                }
                current.push(at(t1));
                if t1 < 1.0 {
                    pieces.push(std::mem::take(&mut current));
                }
            }
        }
    }
    if current.len() >= 2 {
        pieces.push(current);
    }
    pieces
}

fn dedupe(mut points: Vec<Point>) -> Vec<Point> {
    points.dedup();
    points
}

/// A ring in tile units: no repeated points, at least three, not flat; with the winding the format wants.
fn clean_ring(points: Vec<Point>, exterior: bool) -> Option<Vec<Point>> {
    let mut ring = dedupe(points);
    while ring.len() > 1 && ring.first() == ring.last() {
        ring.pop();
    }
    if ring.len() < 3 {
        return None;
    }
    let area = mvt::ring_area2(&ring);
    if area == 0 {
        return None;
    }
    if (area > 0) != exterior {
        ring.reverse();
    }
    Some(ring)
}

fn polygon_to_mvt(polygon: &Polygon<f64>, tile: &Rect, size: f64) -> Option<mvt::Geometry> {
    let ring = |line: &LineString<f64>| -> Vec<Point> {
        line.coords()
            .map(|c| quantize(c.x, c.y, tile, size))
            .collect()
    };
    let exterior = clean_ring(ring(polygon.exterior()), true)?;
    let mut rings = vec![exterior];
    for hole in polygon.interiors() {
        if let Some(h) = clean_ring(ring(hole), false) {
            rings.push(h);
        }
    }
    Some(mvt::Geometry::Polygon(rings))
}

/// The first and last scan year of the data of each tile, by tile
pub type TileYears = std::collections::HashMap<(u32, u32), (u16, u16)>;

pub(super) fn scan_years_at(
    years: &rstar::RTree<TileRange<u16>>,
    x: u32,
    y: u32,
) -> Option<(u16, u16)> {
    let point = [i64::from(x), i64::from(y)];
    let bounds = TileEnvelope::from_point(point);
    let mut years = years
        .locate_in_envelope_intersecting(&bounds)
        .map(|range| range.data);
    let first = years.next()?;
    Some(years.fold((first, first), |(lo, hi), year| {
        (lo.min(year), hi.max(year))
    }))
}

pub struct TileBuilder<'a> {
    pub features: &'a Features,
    pub zoom: u8,
    /// the first and last scan year of the data of each tile (`mvt::scan_years_layer`), None = not told
    pub years: Option<&'a TileYears>,
}

/// How many features each layer of the encoded tiles got
#[derive(Default, Debug, Clone)]
pub struct LayerCounts(pub [usize; 5]);

impl TileBuilder<'_> {
    /// None when nothing of the features ends up in the tile
    pub fn build(
        &self,
        tx: u32,
        ty: u32,
        refs: &TileRefs,
        counts: &mut LayerCounts,
    ) -> Option<Vec<u8>> {
        let years = self.years.and_then(|years| years.get(&(tx, ty))).copied();
        self.build_with_years(tx, ty, refs, counts, years)
    }

    pub(super) fn build_with_years(
        &self,
        tx: u32,
        ty: u32,
        refs: &TileRefs,
        counts: &mut LayerCounts,
        years: Option<(u16, u16)>,
    ) -> Option<Vec<u8>> {
        let size = tile_size(self.zoom);
        let tile = tile_rect(self.zoom, tx, ty);
        let clip_rect = tile.expand(size * BUFFER_UNITS / EXTENT as f64);

        let mut layers: [Layer; LAYER_NAMES.len()] =
            std::array::from_fn(|i| Layer::new(LAYER_NAMES[i]));

        let lines = |layer: &mut Layer, source: &[LineFeature], ids: &[u32]| {
            for &i in ids {
                let f = &source[i as usize];
                for piece in clip_line(&f.line.0, &clip_rect) {
                    let points = dedupe(
                        piece
                            .iter()
                            .map(|&(x, y)| quantize(x, y, &tile, size))
                            .collect(),
                    );
                    if points.len() >= 2 {
                        layer.add_parts(&mvt::Geometry::Line(points), &f.props);
                    }
                }
            }
        };
        lines(&mut layers[0], &self.features.contour, &refs.contour);
        lines(&mut layers[1], &self.features.formline, &refs.formline);
        lines(&mut layers[2], &self.features.cliff, &refs.cliff);

        let points = |layer: &mut Layer, source: &[PointFeature], ids: &[u32]| {
            for &i in ids {
                let f = &source[i as usize];
                let (x, y) = f.point.x_y();
                if x >= tile.minx && x < tile.maxx && y >= tile.miny && y < tile.maxy {
                    layer.add_parts(&mvt::Geometry::Point(quantize(x, y, &tile, size)), &f.props);
                }
            }
        };
        points(&mut layers[3], &self.features.knoll, &refs.knoll);

        let polygons = |layer: &mut Layer, source: &[PolygonFeature], ids: &[u32]| {
            if ids.is_empty() {
                return;
            }
            let clip_polygon = clip_rect.polygon();
            for &i in ids {
                let f: &PolygonFeature = &source[i as usize];
                let bounds = bounds_of(
                    f.polygon
                        .exterior()
                        .coords()
                        .map(|c: &Coord<f64>| (c.x, c.y)),
                );
                let inside = bounds.is_some_and(|b| clip_rect.contains_rect(&b));
                let mut add_polygon = |polygon: &Polygon<f64>| {
                    if let Some(geometry) = polygon_to_mvt(polygon, &tile, size) {
                        layer.add_parts(&geometry, &f.props);
                    }
                };
                if inside {
                    add_polygon(&f.polygon);
                } else {
                    for part in f.polygon.intersection(&clip_polygon).0 {
                        add_polygon(&part);
                    }
                }
            }
        };
        polygons(&mut layers[4], &self.features.vegetation, &refs.vegetation);

        for (c, l) in counts.0.iter_mut().zip(&layers) {
            *c += l.len();
        }
        if layers.iter().all(|l| l.is_empty()) {
            return None;
        }
        let mut bytes = mvt::encode_tile(&layers);
        if let Some((first, last)) = years
            && let Some(layer) = mvt::scan_years_layer(first, last)
        {
            bytes.extend_from_slice(&layer);
        }
        Some(bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn visits_buffered_candidates_in_hilbert_and_feature_order() {
        let zoom = 6;
        let mut features = Features::default();
        let size = tile_size(zoom);
        let buffer = size * BUFFER_UNITS / EXTENT as f64;
        let mut expected = std::collections::BTreeMap::new();
        for i in 0..37 {
            let tile = tile_rect(zoom, i * 13 % 64, i * 23 % 64);
            let bounds = Rect {
                minx: tile.minx - buffer * 0.5,
                miny: tile.miny - size * 2.5,
                maxx: tile.maxx + size * 3.25,
                maxy: tile.maxy - buffer * 0.5,
            };
            features.vegetation.push(PolygonFeature {
                polygon: bounds.polygon(),
                props: Vec::new(),
            });
            let (xs, ys) = tiles_of(&bounds.expand(buffer), zoom);
            for x in xs {
                for y in ys.clone() {
                    expected
                        .entry((tile_id(zoom, x, y), x, y))
                        .or_insert_with(Vec::new)
                        .push(i);
                }
            }
        }
        for owner in [None, Some("2/1/2".parse::<TileOwner>().unwrap())] {
            let expected: Vec<_> = expected
                .iter()
                .filter(|&(&(_, x, y), _)| owner.is_none_or(|owner| owner.contains(zoom, x, y)))
                .map(|(&coordinates, refs)| (coordinates, refs.clone()))
                .collect();
            let mut actual = Vec::new();
            visit_tiles(&features, zoom, owner, |id, x, y, refs| {
                actual.push(((id, x, y), refs.vegetation.clone()));
                Ok::<_, std::convert::Infallible>(())
            })
            .unwrap();
            assert_eq!(actual, expected);
        }
    }

    #[test]
    fn world_sized_feature_can_stop_after_the_first_tiles() {
        let features = Features {
            vegetation: vec![PolygonFeature {
                polygon: Rect {
                    minx: -MERCATOR_ORIGIN,
                    miny: -MERCATOR_ORIGIN,
                    maxx: MERCATOR_ORIGIN,
                    maxy: MERCATOR_ORIGIN,
                }
                .polygon(),
                props: Vec::new(),
            }],
            ..Features::default()
        };
        let mut seen = 0;
        let result = visit_tiles(&features, 20, None, |id, _, _, refs| {
            assert_eq!(id, tile_id(20, 0, 0) + seen);
            assert_eq!(refs.vegetation, [0]);
            seen += 1;
            if seen == 17 { Err("stop") } else { Ok(()) }
        });
        assert_eq!(result, Err("stop"));
        assert_eq!(seen, 17);
    }

    #[test]
    fn scan_year_ranges_resolve_overlap_and_gaps() {
        let tree = rstar::RTree::bulk_load(vec![
            TileRange::new(1..=3, 5..=6, 2024),
            TileRange::new(2..=4, 6..=7, 2019),
            TileRange::new(3..=4, 6..=6, 2022),
        ]);
        assert_eq!(scan_years_at(&tree, 3, 6), Some((2019, 2024)));
        assert_eq!(scan_years_at(&tree, 4, 6), Some((2019, 2022)));
        assert_eq!(scan_years_at(&tree, 1, 5), Some((2024, 2024)));
        assert_eq!(scan_years_at(&tree, 1, 7), None);
    }

    #[test]
    fn ownership_partitions_parent_and_child_tiles() {
        let west: TileOwner = "13/4096/4096".parse().unwrap();
        let east: TileOwner = "13/4097/4096".parse().unwrap();
        assert!(west.contains(13, 4096, 4096));
        for x in 8192..8196 {
            for y in 8192..8194 {
                assert_eq!(
                    usize::from(west.contains(14, x, y)) + usize::from(east.contains(14, x, y)),
                    1
                );
            }
        }
        assert!(west.validate_zoom(12).is_err());
        assert!(west.validate_zoom(32).is_err());
        assert!(
            "31/2147483647/0"
                .parse::<TileOwner>()
                .unwrap()
                .contains(31, 2147483647, 0)
        );
        for invalid in [
            "32/0/0",
            "13/8192/0",
            "13/0/8192",
            "13/1",
            "13/1/2/3",
            "-1/0/0",
        ] {
            assert!(invalid.parse::<TileOwner>().is_err(), "{invalid}");
        }
    }

    #[test]
    fn index_includes_features_only_inside_the_neighbor_tile_buffer() {
        let z = 14;
        let tile = tile_rect(z, 8192, 8192);
        let buffer = tile_size(z) * BUFFER_UNITS / EXTENT as f64;
        let mut features = Features::default();
        features.vegetation.push(PolygonFeature {
            polygon: Rect {
                minx: tile.maxx + buffer * 0.25,
                maxx: tile.maxx + buffer * 0.5,
                miny: tile.miny + tile_size(z) * 0.4,
                maxy: tile.miny + tile_size(z) * 0.6,
            }
            .polygon(),
            props: vec![],
        });
        let tiles = index_tiles(&features, z);
        let refs = &tiles.iter().find(|t| t.1 == 8192 && t.2 == 8192).unwrap().3;
        let builder = TileBuilder {
            features: &features,
            zoom: z,
            years: None,
        };
        assert!(
            builder
                .build(8192, 8192, refs, &mut LayerCounts::default())
                .is_some()
        );
        assert!(!tiles.iter().any(|t| t.1 == 8191));
    }

    #[test]
    fn clips_a_line_into_the_pieces_inside_the_rectangle() {
        let r = Rect {
            minx: 0.0,
            miny: 0.0,
            maxx: 10.0,
            maxy: 10.0,
        };
        // enters, leaves, comes back
        let line: Vec<Coord<f64>> = [
            (-5.0, 5.0),
            (5.0, 5.0),
            (15.0, 5.0),
            (15.0, 8.0),
            (5.0, 8.0),
        ]
        .map(Coord::from)
        .to_vec();
        let pieces = clip_line(&line, &r);
        assert_eq!(pieces.len(), 2);
        assert_eq!(pieces[0], vec![(0.0, 5.0), (5.0, 5.0), (10.0, 5.0)]);
        assert_eq!(pieces[1], vec![(10.0, 8.0), (5.0, 8.0)]);
        assert!(clip_line(&[(20.0, 20.0).into(), (30.0, 30.0).into()], &r).is_empty());
    }

    #[test]
    fn a_ring_gets_the_winding_of_its_role() {
        let cw = vec![(0, 0), (10, 0), (10, 10), (0, 10)];
        let ccw: Vec<_> = cw.iter().rev().copied().collect();
        assert!(mvt::ring_area2(&clean_ring(ccw.clone(), true).unwrap()) > 0);
        assert!(mvt::ring_area2(&clean_ring(cw.clone(), false).unwrap()) < 0);
        // repeated and closing points go, flat rings go
        assert_eq!(
            clean_ring(vec![(0, 0), (0, 0), (10, 0), (10, 10), (0, 0)], true)
                .unwrap()
                .len(),
            3
        );
        assert!(clean_ring(vec![(0, 0), (5, 0), (10, 0)], true).is_none());
    }

    #[test]
    fn parallel_tile_bytes_match_the_serial_encoding() {
        let zoom = 4;
        let mut features = Features::default();
        for i in 0..8u32 {
            let tile = tile_rect(zoom, i, i % 3);
            let size = tile_size(zoom);
            let bounds = Rect {
                minx: tile.minx + 10.0,
                miny: tile.miny + 10.0,
                maxx: tile.minx + size * 0.4,
                maxy: tile.miny + size * 0.4,
            };
            features.vegetation.push(PolygonFeature {
                polygon: bounds.polygon(),
                props: Vec::new(),
            });
        }
        let builder = TileBuilder {
            features: &features,
            zoom,
            years: None,
        };
        let years = rstar::RTree::new();
        let serial = encode_tiles(&builder, zoom, None, 1, &years).unwrap();
        assert!(serial.len() >= 2);
        for threads in [0, 4] {
            let parallel = encode_tiles(&builder, zoom, None, threads, &years).unwrap();
            assert_eq!(parallel.len(), serial.len());
            for (left, right) in serial.iter().zip(&parallel) {
                assert_eq!(left.id, right.id);
                assert_eq!(left.x, right.x);
                assert_eq!(left.y, right.y);
                assert_eq!(left.bytes, right.bytes);
                assert_eq!(left.counts.0, right.counts.0);
            }
        }
    }

    #[test]
    fn compressed_batches_match_serial_tiles_and_drop_raw_bytes_when_unused() {
        let zoom = 4;
        let mut features = Features::default();
        for i in 0..6u32 {
            let tile = tile_rect(zoom, i, 1);
            let size = tile_size(zoom);
            features.vegetation.push(PolygonFeature {
                polygon: Rect {
                    minx: tile.minx + 10.0,
                    miny: tile.miny + 10.0,
                    maxx: tile.minx + size * 0.4,
                    maxy: tile.miny + size * 0.4,
                }
                .polygon(),
                props: Vec::new(),
            });
        }
        let builder = TileBuilder {
            features: &features,
            zoom,
            years: None,
        };
        let years = rstar::RTree::new();
        let serial = encode_tiles(&builder, zoom, None, 1, &years).unwrap();
        assert!(serial.len() > 2, "the fixture must cross a batch boundary");
        let mut gzip_only = Vec::new();
        consume_encoded_tiles(&builder, zoom, None, 1, &years, false, |tile| {
            assert!(tile.raw.is_none());
            gzip_only.push((tile.id, tile.raw_len, tile.gzip, tile.counts.0));
            Ok(())
        })
        .unwrap();
        assert_eq!(gzip_only.len(), serial.len());
        for (compressed, raw) in gzip_only.iter().zip(&serial) {
            assert_eq!(compressed.0, raw.id);
            assert_eq!(compressed.1, raw.bytes.len());
            assert_eq!(compressed.2, crate::vectortiles::pmtiles::gzip(&raw.bytes));
            assert_eq!(compressed.3, raw.counts.0);
        }
    }

    #[test]
    fn tile_rects_tile_the_world() {
        let z = 3;
        let a = tile_rect(z, 0, 0);
        assert!((a.minx + MERCATOR_ORIGIN).abs() < 1e-6 && (a.maxy - MERCATOR_ORIGIN).abs() < 1e-6);
        let b = tile_rect(z, 1, 0);
        assert!((b.minx - a.maxx).abs() < 1e-6);
    }
}
