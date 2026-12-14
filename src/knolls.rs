use image::{GrayImage, Luma};
use imageproc::drawing::draw_line_segment_mut;
use log::info;
use rustc_hash::{FxHashMap as HashMap, FxHashSet as HashSet};
use std::error::Error;
use std::path::Path;

use crate::config::Config;
use crate::constants::{ELEVATION_SNAP_M, FIXED_POINT_SCALE};
use crate::geometry::{BinaryDxf, Bounds, Classification, Geometry, Point2, Points, Polylines};
use crate::io::bytes::FromToBytes;
use crate::io::fs::FileSystem;
use crate::io::heightmap::HeightMap;
use crate::util::Timing;
use crate::vec2d::Vec2D;

#[derive(Debug, serde::Serialize, serde::Deserialize)]
pub(crate) struct Dotknolls {
    pub dotknolls: Vec<Dotknoll>,
}
#[derive(Debug, serde::Serialize, serde::Deserialize)]
pub(crate) struct Dotknoll {
    pub x: f64,
    pub y: f64,
    pub is_knoll: bool,
}

/// Uniform grid over a list of points, to find the points strictly inside a bounding box without scanning all of them.
struct PointGrid<'a, P, F> {
    points: &'a [P],
    coordinates: F,
    x0: f64,
    y0: f64,
    nx: usize,
    ny: usize,
    cells: Vec<Vec<u32>>,
}

impl<'a, P, F> PointGrid<'a, P, F>
where
    F: Fn(&P) -> (f64, f64),
{
    const CELL: f64 = 100.0;

    fn new(points: &'a [P], coordinates: F) -> Self {
        let (x0, y0, x1, y1) = points.iter().fold(
            (f64::MAX, f64::MAX, f64::MIN, f64::MIN),
            |(x0, y0, x1, y1), point| {
                let (x, y) = coordinates(point);
                (x0.min(x), y0.min(y), x1.max(x), y1.max(y))
            },
        );
        let (nx, ny) = if points.is_empty() {
            (1, 1)
        } else {
            (
                ((x1 - x0) / Self::CELL) as usize + 1,
                ((y1 - y0) / Self::CELL) as usize + 1,
            )
        };
        let mut cells = vec![Vec::new(); nx * ny];
        for (i, point) in points.iter().enumerate() {
            let (x, y) = coordinates(point);
            let cx = ((x - x0) / Self::CELL) as usize;
            let cy = ((y - y0) / Self::CELL) as usize;
            cells[cy * nx + cx].push(i as u32);
        }
        Self {
            points,
            coordinates,
            x0,
            y0,
            nx,
            ny,
            cells,
        }
    }

    /// Indexes of the points with minx < x < maxx and miny < y < maxy, in ascending order (the order of the list).
    fn query(&self, minx: f64, maxx: f64, miny: f64, maxy: f64, out: &mut Vec<u32>) {
        out.clear();
        if self.points.is_empty() {
            return;
        }
        let cell_range = |lo: f64, hi: f64, origin: f64, n: usize| {
            let a = ((lo - origin) / Self::CELL).floor().max(0.0) as usize;
            let b = (((hi - origin) / Self::CELL).floor().max(0.0) as usize).min(n - 1);
            a..=b
        };
        for cy in cell_range(miny, maxy, self.y0, self.ny) {
            for cx in cell_range(minx, maxx, self.x0, self.nx) {
                for &i in &self.cells[cy * self.nx + cx] {
                    let (x, y) = (self.coordinates)(&self.points[i as usize]);
                    if x < maxx && x > minx && y < maxy && y > miny {
                        out.push(i);
                    }
                }
            }
        }
        out.sort_unstable();
    }
}

/// The closest Chebyshev distance to another point, found by expanding an R-tree query box.
fn nearest_pin_distances(points: &[(f64, f64)]) -> Vec<f64> {
    use rstar::{AABB, RTree, primitives::GeomWithData};

    let mut distances = vec![f64::MAX; points.len()];
    let finite: Vec<_> = points
        .iter()
        .copied()
        .enumerate()
        .filter(|(_, (x, y))| x.is_finite() && y.is_finite())
        .collect();
    if finite.len() < 2 {
        return distances;
    }

    let min_x = finite.iter().map(|(_, (x, _))| *x).fold(f64::MAX, f64::min);
    let max_x = finite.iter().map(|(_, (x, _))| *x).fold(f64::MIN, f64::max);
    let min_y = finite.iter().map(|(_, (_, y))| *y).fold(f64::MAX, f64::min);
    let max_y = finite.iter().map(|(_, (_, y))| *y).fold(f64::MIN, f64::max);
    let max_distance = (max_x - min_x).max(max_y - min_y);
    let tree = RTree::bulk_load(
        finite
            .iter()
            .map(|&(index, (x, y))| GeomWithData::new([x, y], index))
            .collect(),
    );

    for &(index, (x, y)) in &finite {
        let mut radius = 1.0;
        loop {
            let envelope = AABB::from_corners([x - radius, y - radius], [x + radius, y + radius]);
            let nearest = tree
                .locate_in_envelope_intersecting(&envelope)
                .filter(|point| point.data != index)
                .map(|point| {
                    let point = point.geom();
                    (point[0] - x).abs().max((point[1] - y).abs())
                })
                .min_by(f64::total_cmp);
            if let Some(distance) = nearest {
                distances[index] = distance;
                break;
            }
            if radius >= max_distance {
                break;
            }
            radius = (radius * 2.0).min(max_distance);
        }
    }
    distances
}

fn pin_cell_was_touched(touched: &HashSet<(usize, usize)>, x: f64, y: f64) -> bool {
    touched.contains(&(x as usize, y as usize))
}

struct ClosedLine<'a> {
    x: &'a [f64],
    y: &'a [f64],
}

impl ClosedLine<'_> {
    fn len(&self) -> usize {
        self.x.len() + 1
    }

    fn point(&self, index: usize) -> (f64, f64) {
        if index == self.x.len() {
            (self.x[0], self.y[0])
        } else {
            (self.x[index], self.y[index])
        }
    }
}

pub fn dotknolls(
    fs: &impl FileSystem,
    config: &Config,
    tmpfolder: &Path,
) -> Result<(), Box<dyn Error>> {
    info!("Identifying dotknolls...");

    let scalefactor = config.scalefactor;

    // Dot knolls use the map origin and cell size. The elevations are not read.
    let layout = HeightMap::read_layout(&mut fs.open(tmpfolder.join("xyz_knolls.hmap"))?)?;

    // in world coordinates
    let xstart = layout.xoffset;
    let ystart = layout.yoffset;

    // in grid coordinates
    let xmax = (layout.width - 1) as f64;
    let ymax = (layout.height - 1) as f64;
    let size = layout.scale;

    let mut im = GrayImage::from_pixel(
        (xmax * size / scalefactor) as u32,
        (ymax * size / scalefactor) as u32,
        Luma([0xff]),
    );

    let data = BinaryDxf::from_reader(&mut fs.open(tmpfolder.join("out2.dxf.bin"))?)?;
    let Some(Geometry::Polylines3(lines)) = data.take_geometry().into_iter().next() else {
        return Err(anyhow::anyhow!("out2.dxf.bin should contain polylines").into());
    };

    for (line, _) in lines.iter() {
        for i in 1..line.len() {
            draw_line_segment_mut(
                &mut im,
                (
                    ((line[i - 1].x - xstart) / scalefactor).floor() as f32,
                    ((line[i - 1].y - ystart) / scalefactor).floor() as f32,
                ),
                (
                    ((line[i].x - xstart) / scalefactor).floor() as f32,
                    ((line[i].y - ystart) / scalefactor).floor() as f32,
                ),
                Luma([0x0]),
            )
        }
    }

    let mut dotknoll_points = Points::new();

    let dotknolls: Dotknolls =
        crate::util::read_object(&mut fs.open(tmpfolder.join("dotknolls.bin"))?)?;

    for dot in dotknolls.dotknolls {
        let Dotknoll { x, y, is_knoll } = dot;

        let mut ok = true;
        let mut i = (x - xstart) / scalefactor - 3.0;
        while i < (x - xstart) / scalefactor + 4.0 && ok {
            if (i as u32) >= im.width() {
                ok = false;
                break;
            }
            let mut j = (y - ystart) / scalefactor - 3.0;
            while j < (y - ystart) / scalefactor + 4.0 && ok {
                if (j as u32) >= im.height() {
                    ok = false;
                    break;
                }
                let pix = im.get_pixel(i as u32, j as u32);
                if pix[0] == 0 {
                    ok = false;
                    break;
                }
                j += 1.0;
            }
            i += 1.0;
        }

        let layer2 = match (ok, is_knoll) {
            (true, true) => Classification::Dotknoll,
            (true, false) => Classification::Udepression,
            (false, true) => Classification::UglyDotknoll,
            (false, false) => Classification::UglyUdepression,
        };

        dotknoll_points.push(Point2::new(x, y), layer2);
    }

    let dxf = BinaryDxf::new(
        Bounds::new(xstart, xmax * size + xstart, ystart, ymax * size + ystart),
        vec![dotknoll_points.into()],
    );

    // write binary
    let mut f = fs.create(tmpfolder.join("dotknolls.dxf.bin"))?;
    dxf.to_writer(&mut f)?;

    if config.output_dxf {
        dxf.to_dxf(&mut fs.create(tmpfolder.join("dotknolls.dxf"))?)?;
    }

    info!("Done");
    Ok(())
}
pub fn knolldetector(
    fs: &impl FileSystem,
    config: &Config,
    tmpfolder: &Path,
) -> anyhow::Result<()> {
    knolldetector_with_heightmap(fs, config, tmpfolder, None)
}

pub(crate) fn knolldetector_with_heightmap(
    fs: &impl FileSystem,
    config: &Config,
    tmpfolder: &Path,
    heightmap: Option<&HeightMap>,
) -> anyhow::Result<()> {
    info!("Detecting knolls...");
    let scalefactor = config.scalefactor;
    let contour_interval = config.contour_interval;

    let halfinterval = contour_interval / 2.0 * scalefactor;

    let contours_ratio = contour_interval / 5.0 * scalefactor;

    let interval = 0.3 * scalefactor;

    let loaded_heightmap;
    let hmap = if let Some(heightmap) = heightmap {
        heightmap
    } else {
        let heightmap_in = tmpfolder.join("xyz_03.hmap");
        loaded_heightmap = HeightMap::from_bytes(&mut fs.open(heightmap_in)?)?;
        &loaded_heightmap
    };

    // in world coordinates
    let xstart = hmap.xoffset;
    let ystart = hmap.yoffset;
    let size = hmap.scale;

    // in grid coordinates
    let (xmin, ymin) = (0, 0);
    let xmax = (hmap.grid.width() - 1) as u64;
    let ymax = (hmap.grid.height() - 1) as u64;

    let mut timing = Timing::start_now("knolldetector");
    timing.start_section("heightmap lookup");
    let height_at = |x: u64, y: u64| {
        if x < hmap.grid.width() as u64 && y < hmap.grid.height() as u64 {
            hmap.grid[(x as usize, y as usize)]
        } else {
            0.0
        }
    };

    let data = BinaryDxf::from_reader(&mut fs.open(tmpfolder.join("contours03.dxf.bin"))?)?;
    let Some(Geometry::Polylines2(lines)) = data.take_geometry().into_iter().next() else {
        anyhow::bail!("contours03.dxf.bin should contain polylines");
    };

    let detected_bounds = Bounds::new(xmin as f64, xmax as f64, ymin as f64, ymax as f64);
    let mut detected_lines = Polylines::<Point2, Classification>::new();

    // Internal type used to index into the hashmaps and vectors.
    // Since using f64 coordinates directly has problems with rounding (and do not impl Eq and
    // Hash), we can use an integer representation of the coordinates to index into the HashMaps.
    // By multiplying by 1000, we can keep a precision of 3 decimal places, which is sufficient for
    // what we need.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    struct Key {
        x: i64,
        y: i64,
    }
    impl Key {
        fn new(x: f64, y: f64) -> Self {
            Key {
                x: (x * FIXED_POINT_SCALE) as i64,
                y: (y * FIXED_POINT_SCALE) as i64,
            }
        }
        /// Just a unique key for the case where we don't have a valid point.
        fn none() -> Self {
            Self {
                x: i64::MAX,
                y: i64::MAX,
            }
        }
    }

    timing.start_section("line ends");
    let mut heads1: HashMap<Key, usize> = HashMap::default();
    let mut heads2: HashMap<Key, usize> = HashMap::default();
    let mut heads = Vec::<Key>::with_capacity(lines.len());
    let mut tails = Vec::<Key>::with_capacity(lines.len());
    let mut el_x = Vec::<Vec<f64>>::with_capacity(lines.len());
    let mut el_y = Vec::<Vec<f64>>::with_capacity(lines.len());
    let (source_points, line_ends, _classes) = lines.into_parts();
    let mut source_points = source_points.into_iter();
    let line_count = line_ends.len();
    let mut line_start = 0;
    for (j, line_end) in line_ends.into_iter().enumerate() {
        // TODO; might need to lower to 200
        let line_len = line_end - line_start;
        if line_len == 0 {
            // Keep the original line index for downstream elevation lookups, but
            // don't try to read endpoints from an empty polyline.
            heads.push(Key::none());
            tails.push(Key::none());
            el_x.push(Vec::new());
            el_y.push(Vec::new());
        } else if line_len < 201 {
            let line = source_points.as_slice();
            let first = line.first().unwrap();
            let last = &line[line_len - 1];

            let head = Key::new(first.x, first.y);
            let tail = Key::new(last.x, last.y);

            heads.push(head);
            tails.push(tail);

            let mut x = Vec::with_capacity(line_len);
            let mut y = Vec::with_capacity(line_len);
            for point in source_points.by_ref().take(line_len) {
                x.push(point.x);
                y.push(point.y);
            }
            el_x.push(x);
            el_y.push(y);

            if *heads1.get(&head).unwrap_or(&0) == 0 {
                heads1.insert(head, j);
            } else {
                heads2.insert(head, j);
            }
            if *heads1.get(&tail).unwrap_or(&0) == 0 {
                heads1.insert(tail, j);
            } else {
                heads2.insert(tail, j);
            }
        } else {
            for _ in 0..line_len {
                source_points.next();
            }
            heads.push(Key::none());
            tails.push(Key::none());
            el_x.push(vec![]);
            el_y.push(vec![]);
        }
        line_start = line_end;
    }

    timing.start_section("join lines");
    for l in 0..line_count {
        let mut to_join = 0;
        if !el_x[l].is_empty() {
            let mut end_loop = false;
            while !end_loop {
                let tmp = *heads1.get(&heads[l]).unwrap_or(&0);
                if tmp != 0 && tmp != l && !el_x[tmp].is_empty() {
                    to_join = tmp;
                } else {
                    let tmp = *heads2.get(&heads[l]).unwrap_or(&0);
                    if tmp != 0 && tmp != l && !el_x[tmp].is_empty() {
                        to_join = tmp;
                    } else {
                        let tmp = *heads2.get(&tails[l]).unwrap_or(&0);
                        if tmp != 0 && tmp != l && !el_x[tmp].is_empty() {
                            to_join = tmp;
                        } else {
                            let tmp = *heads1.get(&tails[l]).unwrap_or(&0);
                            if tmp != 0 && tmp != l && !el_x[tmp].is_empty() {
                                to_join = tmp;
                            } else {
                                end_loop = true;
                            }
                        }
                    }
                }
                if !end_loop {
                    if tails[l] == heads[to_join] {
                        heads2.insert(tails[l], 0);
                        heads1.insert(tails[l], 0);
                        let mut to_append = std::mem::take(&mut el_x[to_join]);
                        el_x[l].append(&mut to_append);
                        let mut to_append = std::mem::take(&mut el_y[to_join]);
                        el_y[l].append(&mut to_append);
                        tails[l] = tails[to_join];
                    } else if tails[l] == tails[to_join] {
                        heads2.insert(tails[l], 0);
                        heads1.insert(tails[l], 0);
                        let mut to_append = std::mem::take(&mut el_x[to_join]);
                        to_append.reverse();
                        el_x[l].append(&mut to_append);
                        let mut to_append = std::mem::take(&mut el_y[to_join]);
                        to_append.reverse();
                        el_y[l].append(&mut to_append);
                        tails[l] = heads[to_join];
                    } else if heads[l] == tails[to_join] {
                        heads2.insert(heads[l], 0);
                        heads1.insert(heads[l], 0);
                        let mut prefix = std::mem::take(&mut el_x[to_join]);
                        prefix.append(&mut el_x[l]);
                        el_x[l] = prefix;
                        let mut prefix = std::mem::take(&mut el_y[to_join]);
                        prefix.append(&mut el_y[l]);
                        el_y[l] = prefix;
                        heads[l] = heads[to_join];
                    } else if heads[l] == heads[to_join] {
                        heads2.insert(heads[l], 0);
                        heads1.insert(heads[l], 0);
                        let mut prefix = std::mem::take(&mut el_x[to_join]);
                        prefix.reverse();
                        prefix.append(&mut el_x[l]);
                        el_x[l] = prefix;
                        let mut prefix = std::mem::take(&mut el_y[to_join]);
                        prefix.reverse();
                        prefix.append(&mut el_y[l]);
                        el_y[l] = prefix;
                        heads[l] = tails[to_join];
                    }
                }
            }
        }
    }

    timing.start_section("elevation per line");
    // elevation of every line that has one, indexed by line id (NaN for the others)
    let mut elevation = vec![f64::NAN; line_count];
    for l in 0..line_count {
        let mut skip = false;
        let el_x_len = el_x[l].len();
        if el_x_len > 0 {
            if el_x_len > 121 {
                skip = true;
                el_x[l].clear();
                el_y[l].clear();
            }
            if el_x_len < 9 {
                let mut p = 0;
                let mut dist = 0.0;
                while p < el_x_len - 1 {
                    dist += ((el_x[l][p] - el_x[l][p + 1]).powi(2)
                        + (el_y[l][p] - el_y[l][p + 1]).powi(2))
                    .sqrt();
                    p += 1;
                }
                if dist < 5.0 || el_x_len < 3 {
                    skip = true;
                    el_x[l].clear();
                    el_y[l].clear();
                }
            }
            if el_x[l].first() != el_x[l].last() || el_y[l].first() != el_y[l].last() {
                skip = true;
                el_x[l].clear();
                el_y[l].clear();
            }
            if !skip
                && el_x_len < 122
                && el_x[l].first() == el_x[l].last()
                && el_y[l].first() == el_y[l].last()
            {
                let ring = ClosedLine {
                    x: &el_x[l],
                    y: &el_y[l],
                };
                let mut mm = ((el_x_len as f64 / 3.0).floor() - 1.0) as i32;
                if mm < 0 {
                    mm = 0;
                }
                let mut m = mm as usize;
                let mut h = 0.0;
                while m < ring.len() {
                    let (xm, ym) = ring.point(m);
                    let xo = (xm - xstart) / size;
                    let yo = (ym - ystart) / size;
                    if xo == xo.floor() {
                        let h1 = height_at(xo.floor() as u64, yo.floor() as u64);
                        let h2 = height_at(xo.floor() as u64, yo.floor() as u64 + 1);
                        h = h1 * (yo.floor() + 1.0 - yo) + h2 * (yo - yo.floor());
                        h = (h / interval + 0.5).floor() * interval;
                        break;
                    } else if m < (el_x_len - 3) && yo == yo.floor() {
                        let h1 = height_at(xo.floor() as u64, yo.floor() as u64);
                        let h2 = height_at(xo.floor() as u64 + 1, yo.floor() as u64);
                        h = h1 * (xo.floor() + 1.0 - xo) + h2 * (xo - xo.floor());
                        h = (h / interval + 0.5).floor() * interval;
                    }
                    m += 1;
                }
                elevation[l] = h;

                let mut mm = ((el_x_len as f64 / 3.0).floor() - 1.0) as i32;
                if mm < 0 {
                    mm = 0;
                }
                let mut m = mm as usize;
                let (mut xa, mut ya) = ring.point(m);
                while m < ring.len() {
                    let (xm, ym) = ring.point(m);
                    let xo = (xm - xstart) / size;
                    let yo = (ym - ystart) / size;
                    if m < ring.len() - 3 && yo == yo.floor() && xo != xo.floor() {
                        xa = xo.floor() * size + xstart;
                        ya = ym.floor();
                        break;
                    }
                    m += 1;
                }
                let h_center = height_at(
                    ((xa - xstart) / size).floor() as u64,
                    ((ya - ystart) / size).floor() as u64,
                );
                let mut hit = 0;
                let xtest = ((xa - xstart) / size).floor() * size + xstart + 0.000000001;
                let ytest = ((ya - ystart) / size).floor() * size + ystart + 0.000000001;

                let mut n = 0;
                let mut y0 = 0.0;
                let mut x0 = 0.0;
                while n < (el_x_len - 1) {
                    let x1 = el_x[l][n];
                    let y1 = el_y[l][n];
                    if n > 0
                        && ((y0 <= ytest && ytest < y1) || (y1 <= ytest && ytest < y0))
                        && (xtest < ((x1 - x0) * (ytest - y0) / (y1 - y0) + x0))
                    {
                        hit += 1;
                    }
                    n += 1;
                    x0 = x1;
                    y0 = y1;
                }

                if (h_center < h) && (hit % 2 == 1) || (h_center > h) && (hit % 2 != 1) {
                    skip = true;
                    el_x[l].clear();
                    el_y[l].clear();
                }
            }
        }
        if skip {
            el_x[l].clear();
            el_y[l].clear();
        }
    }

    timing.start_section("heads");
    struct Head {
        id: u64,
        xtest: f64,
        ytest: f64,
    }
    let mut heads = Vec::<Head>::new();
    for l in 0..line_count {
        if !el_x[l].is_empty() {
            if el_x[l].first() == el_x[l].last() && el_y[l].first() == el_y[l].last() {
                heads.push(Head {
                    id: l as u64,
                    xtest: el_x[l][0],
                    ytest: el_y[l][0],
                });
            } else {
                el_x[l].clear();
                el_y[l].clear();
            }
        }
    }
    struct Top {
        id: u64,
        xtest: f64,
        ytest: f64,
    }
    let mut tops = Vec::<Top>::new();
    struct BoundingBox {
        minx: f64,
        maxx: f64,
        miny: f64,
        maxy: f64,
    }
    timing.start_section("bounding boxes and tops");
    let head_grid = PointGrid::new(&heads, |head: &Head| (head.xtest, head.ytest));
    let mut found = Vec::<u32>::new();
    let mut bb: HashMap<usize, BoundingBox> = HashMap::default();
    for l in 0..line_count {
        let mut skip = false;
        if !el_x[l].is_empty() {
            let ring = ClosedLine {
                x: &el_x[l],
                y: &el_y[l],
            };

            let mut minx = f64::MAX;
            let mut miny = f64::MAX;
            let mut maxx = f64::MIN;
            let mut maxy = f64::MIN;

            for k in 0..ring.len() {
                let (x, y) = ring.point(k);
                if x > maxx {
                    maxx = x
                }
                if x < minx {
                    minx = x
                }
                if y > maxy {
                    maxy = y
                }
                if y < miny {
                    miny = y
                }
            }
            bb.insert(
                l,
                BoundingBox {
                    minx,
                    maxx,
                    miny,
                    maxy,
                },
            );

            head_grid.query(minx, maxx, miny, maxy, &mut found);
            for &hi in found.iter() {
                let &Head { id, xtest, ytest } = &heads[hi as usize];

                if !skip && elevation[id as usize] > elevation[l] && id != (l as u64) {
                    let mut hit = 0;
                    let mut n = 0;
                    let mut x0 = 0.0;
                    let mut y0 = 0.0;
                    while n < ring.len() {
                        let (x1, y1) = ring.point(n);

                        if n > 0
                            && ((y0 <= ytest && ytest < y1) || (y1 <= ytest && ytest < y0))
                            && (xtest < ((x1 - x0) * (ytest - y0) / (y1 - y0) + x0))
                        {
                            hit += 1;
                        }
                        x0 = x1;
                        y0 = y1;
                        n += 1;
                    }
                    if hit % 2 == 1 {
                        skip = true;
                        break;
                    }
                }
            }
            if !skip {
                tops.push(Top {
                    id: l as u64,
                    xtest: el_x[l][0],
                    ytest: el_y[l][0],
                });
            }
        }
    }
    struct Candidate {
        id: u64,
        xtest: f64,
        ytest: f64,
        topid: u64,
    }
    timing.start_section("candidates");
    let top_grid = PointGrid::new(&tops, |top: &Top| (top.xtest, top.ytest));
    let mut canditates = Vec::<Candidate>::new();

    for l in 0..line_count {
        let mut skip = true;
        if !el_x[l].is_empty() {
            let ring = ClosedLine {
                x: &el_x[l],
                y: &el_y[l],
            };

            let &BoundingBox {
                minx,
                maxx,
                miny,
                maxy,
            } = bb.get(&l).unwrap();

            let mut topid = 0;
            top_grid.query(minx, maxx, miny, maxy, &mut found);
            for &ti in found.iter() {
                let &Top { id, xtest, ytest } = &tops[ti as usize];
                let ll = l as u64;

                if elevation[ll as usize] < (elevation[id as usize] - 0.1)
                    && elevation[ll as usize] > (elevation[id as usize] - 4.6)
                    && skip
                {
                    let mut hit = 0;
                    let mut n = 0;

                    let mut x0 = 0.0;
                    let mut y0 = 0.0;
                    while n < ring.len() {
                        let (x1, y1) = ring.point(n);

                        if n > 0
                            && ((y0 <= ytest && ytest < y1) || (y1 <= ytest && ytest < y0))
                            && (xtest < ((x1 - x0) * (ytest - y0) / (y1 - y0) + x0))
                        {
                            hit += 1;
                        }
                        x0 = x1;
                        y0 = y1;

                        n += 1;
                    }
                    if hit % 2 == 1 {
                        skip = false;
                        topid = id;
                        break;
                    }
                }
            }
            if !skip {
                canditates.push(Candidate {
                    id: l as u64,
                    xtest: el_x[l][0],
                    ytest: el_y[l][0],
                    topid,
                });
            } else {
                el_x[l].clear();
                el_y[l].clear();
            }
        }
    }

    timing.start_section("best candidate");
    let mut best: HashMap<u64, u64> = HashMap::default();
    let mut mov: HashMap<u64, f64> = HashMap::default();

    for head in canditates.iter() {
        let &Candidate { id, topid, .. } = head;
        let el = elevation[id as usize];
        let test = (el / halfinterval + 1.0).floor() * halfinterval - el;

        if !best.contains_key(&topid) {
            best.insert(topid, id);
            mov.insert(id, test);
        } else {
            let tid = *best.get(&topid).unwrap();
            if *mov.get(&tid).unwrap() < 1.75 * contours_ratio
                && (elevation[topid as usize] - elevation[tid as usize] - 0.6 * contours_ratio)
                    .abs()
                    < 0.2
            {
                // no action
            } else if *mov.get(&tid).unwrap() > test {
                best.insert(topid, id);
                mov.insert(id, test);
            }
        }
    }
    timing.start_section("filter candidates");
    let mut new_candidates = Vec::<Candidate>::new();
    for head in canditates.iter() {
        let &Candidate {
            id,
            xtest,
            ytest,
            topid,
        } = head;

        if *best.get(&topid).unwrap() == id
            && (el_x[id as usize].len() < 13
                || (elevation[topid as usize] > (elevation[id as usize] + 0.45)
                    || (elevation[id as usize]
                        - 2.5
                            * contours_ratio
                            * (elevation[id as usize] / (2.5 * contours_ratio)).floor())
                        > 0.45))
        {
            new_candidates.push(Candidate {
                id,
                xtest,
                ytest,
                topid,
            });
        } else {
            el_x[id as usize].clear();
            el_y[id as usize].clear();
        }
    }

    let canditates = new_candidates;

    timing.start_section("pins");
    let mut pins = Vec::new();

    for l in 0..line_count {
        let mut skip = false;
        let ll = l as u64;
        let mut ltopid = 0;
        if !el_x[l].is_empty() {
            let mut x = std::mem::take(&mut el_x[l]);
            let tailx = x[0];
            x.push(tailx);

            let mut y = std::mem::take(&mut el_y[l]);
            let taily = y[0];
            y.push(taily);

            let &BoundingBox {
                minx,
                maxx,
                miny,
                maxy,
            } = bb.get(&l).unwrap();

            for head in canditates.iter() {
                let &Candidate {
                    id,
                    xtest,
                    ytest,
                    topid,
                } = head;

                ltopid = topid;
                if id != ll && !skip && xtest < maxx && xtest > minx && ytest < maxy && ytest > miny
                {
                    let mut hit = 0;
                    let mut n = 0;

                    let mut x0 = 0.0;
                    let mut y0 = 0.0;
                    while n < x.len() {
                        let x1 = x[n];
                        let y1 = y[n];

                        if n > 0
                            && ((y0 <= ytest && ytest < y1) || (y1 <= ytest && ytest < y0))
                            && (xtest < ((x1 - x0) * (ytest - y0) / (y1 - y0) + x0))
                        {
                            hit += 1;
                        }
                        x0 = x1;
                        y0 = y1;

                        n += 1;
                    }
                    if hit % 2 == 1 {
                        skip = true;
                    }
                }
            }

            if !skip {
                let line = x
                    .iter()
                    .zip(y.iter())
                    .map(|(x, y)| Point2::new(*x, *y))
                    .collect::<Vec<_>>();
                detected_lines.push(line, Classification::Knoll1010);

                let mut xa = 0.0;
                let mut ya = 0.0;
                for k in 0..x.len() {
                    xa += x[k];
                    ya += y[k];
                }
                let xlen = x.len() as f64;
                xa /= xlen;
                ya /= xlen;

                x.push(x[0]);
                y.push(y[0]);
                pins.push(Pin {
                    xx: xa,
                    yy: ya,
                    ele: elevation[ll as usize],
                    ele2: elevation[ltopid as usize],
                    xlist: x,
                    ylist: y,
                });
            } else {
                el_x[l].clear();
                el_y[l].clear();
            }
        }
    }

    timing.start_section("write results");
    let detected_dxf = BinaryDxf::new(detected_bounds, vec![detected_lines.into()]);
    detected_dxf.to_writer(&mut fs.create(tmpfolder.join("detected.dxf.bin"))?)?;

    if config.output_dxf {
        detected_dxf.to_dxf(&mut fs.create(tmpfolder.join("detected.dxf"))?)?;
    }

    // write pins to file
    let file_pins = fs.create(tmpfolder.join("pins.bin"))?;
    crate::util::write_object(file_pins, &pins)?;

    info!("Done");
    Ok(())
}

/// Struct used to store temporary data about pins on disk
#[derive(serde::Serialize, serde::Deserialize)]
struct Pin {
    xx: f64,
    yy: f64,
    ele: f64,
    ele2: f64,
    xlist: Vec<f64>,
    ylist: Vec<f64>,
}

fn smooth_knoll_grid(grid: &mut Vec2D<f64>) {
    // The 5×5 smoothing window has no interior cells on a smaller grid.
    // Return before subtracting from zero-sized dimensions or reading its
    // five rolling rows.
    if grid.width() < 5 || grid.height() < 5 {
        return;
    }
    let xmax = grid.width() - 1;
    let ymax = grid.height() - 1;
    let mut original_rows: [Vec<f64>; 5] = std::array::from_fn(|row| {
        (0..grid.height())
            .map(|column| grid[(row, column)])
            .collect()
    });

    for i in 2..=(xmax - 2) {
        for j in 2..=(ymax - 2) {
            let mut low = f64::MAX;
            let mut high = f64::MIN;
            let mut val = 0.0;
            let mut count = 0;
            for ii in (i - 2)..=(i + 2) {
                for jj in (j - 2)..=(j + 2) {
                    let tmp = original_rows[ii % 5][jj];
                    if tmp < low {
                        low = tmp;
                    }
                    if tmp > high {
                        high = tmp;
                    }
                    count += 1;
                    val += tmp;
                }
            }
            let steepness = high - low;
            if steepness < 1.25 {
                let tmp = (1.25 - steepness) * (val - low - high) / (count as f64 - 2.0) / 1.25
                    + steepness * original_rows[i % 5][j] / 1.25;
                grid[(i, j)] = tmp;
            }
        }

        if i + 3 <= xmax {
            let replacement = (i - 2) % 5;
            original_rows[replacement].clear();
            original_rows[replacement]
                .extend((0..grid.height()).map(|column| grid[(i + 3, column)]));
        }
    }
}

pub fn xyzknolls(
    fs: &impl FileSystem,
    config: &Config,
    tmpfolder: &Path,
) -> Result<(), Box<dyn Error>> {
    xyzknolls_with_heightmap(fs, config, tmpfolder, None)?;
    Ok(())
}

pub(crate) fn xyzknolls_with_heightmap(
    fs: &impl FileSystem,
    config: &Config,
    tmpfolder: &Path,
    source: Option<HeightMap>,
) -> Result<HeightMap, Box<dyn Error>> {
    info!("Identifying knolls...");
    let scalefactor = config.scalefactor;
    let contour_interval = config.contour_interval;

    let interval = contour_interval / 2.0 * scalefactor;

    let hmap = match source {
        Some(heightmap) => heightmap,
        None => {
            let heightmap_in = tmpfolder.join("xyz_03.hmap");
            HeightMap::from_bytes(&mut fs.open(heightmap_in)?)?
        }
    };

    let xmax = hmap.grid.width().saturating_sub(1);
    let ymax = hmap.grid.height().saturating_sub(1);
    let size = hmap.scale;
    let xstart = hmap.xoffset;
    let ystart = hmap.yoffset;

    let mut xyz2 = hmap;
    smooth_knoll_grid(&mut xyz2.grid);

    // read pins from file if it exists
    let pins_file_in = tmpfolder.join("pins.bin");
    let pins: Vec<Pin> = if fs.exists(&pins_file_in) {
        let pins_file_in = fs.open(pins_file_in)?;
        crate::util::read_object(pins_file_in)?
    } else {
        Vec::new()
    };

    // Compute each pin's nearest grid distance without comparing every pair.
    let pin_points: Vec<_> = pins
        .iter()
        .map(|pin| {
            (
                ((pin.xx - xstart) / size).floor(),
                ((pin.yy - ystart) / size).floor(),
            )
        })
        .collect();
    let dist = nearest_pin_distances(&pin_points);

    for (l, line) in pins.into_iter().enumerate() {
        let Pin {
            xx,
            yy,
            ele,
            ele2,
            xlist: mut x,
            ylist: mut y,
        } = line;

        let elenew = ((ele - 0.09) / interval + 1.0).floor() * interval;
        let mut move1 = elenew - ele + 0.15;
        let mut move2 = move1 * 0.4;
        if move1 > 0.66 * interval {
            move2 = move1 * 0.6;
        }
        if move1 < 0.25 * interval {
            move2 = 0.0;
            move1 += 0.3;
        }
        move1 += 0.5;
        if ele2 + move1 > ((ele - 0.09) / interval + 2.0).floor() * interval {
            move1 -= 0.4;
        }
        if elenew - ele > 1.5 * interval / 2.5 * scalefactor && x.len() > 21 {
            for k in 0..x.len() {
                x[k] = xx + (x[k] - xx) * 0.8;
                y[k] = yy + (y[k] - yy) * 0.8;
            }
        }
        let mut touched: HashSet<(usize, usize)> = HashSet::default();
        let mut minx = u64::MAX;
        let mut miny = u64::MAX;
        let mut maxx = u64::MIN;
        let mut maxy = u64::MIN;
        for k in 0..x.len() {
            x[k] = ((x[k] - xstart) / size + 0.5).floor();
            y[k] = ((y[k] - ystart) / size + 0.5).floor();
            let xk = x[k] as u64;
            let yk = y[k] as u64;
            if xk > maxx {
                maxx = xk;
            }
            if yk > maxy {
                maxy = yk;
            }
            if xk < minx {
                minx = xk;
            }
            if yk < miny {
                miny = yk;
            }
        }

        let xx = ((xx - xstart) / size).floor();
        let yy = ((yy - ystart) / size).floor();

        let mut x0 = 0.0;
        let mut y0 = 0.0;

        for ii in minx as usize..(maxx as usize + 1) {
            for jj in miny as usize..(maxy as usize + 1) {
                let mut hit = 0;
                let xtest = ii as f64;
                let ytest = jj as f64;
                for n in 0..x.len() {
                    let x1 = x[n];
                    let y1 = y[n];
                    if n > 1
                        && ((y0 <= ytest && ytest < y1) || (y1 <= ytest && ytest < y0))
                        && xtest < (x1 - x0) * (ytest - y0) / (y1 - y0) + x0
                    {
                        hit += 1;
                    }
                    x0 = x1;
                    y0 = y1;
                }
                if hit % 2 == 1 {
                    let tmp = xyz2.grid[(ii, jj)] + move1;
                    xyz2.grid[(ii, jj)] = tmp;
                    touched.insert((ii, jj));
                }
            }
        }
        let mut range = dist[l] * 0.8 - 1.0;
        range = range.clamp(1.0, 12.0);

        for iii in 0..((range * 2.0 + 1.0) as usize) {
            for jjj in 0..((range * 2.0 + 1.0) as usize) {
                let ii: f64 = xx - range + iii as f64;
                let jj: f64 = yy - range + jjj as f64;
                if ii > 0.0 && ii < xmax as f64 && jj > 0.0 && jj < ymax as f64 {
                    let cell = (ii as usize, jj as usize);
                    if !pin_cell_was_touched(&touched, ii, jj) {
                        xyz2.grid[cell] +=
                            (range - (xx - ii).abs()) / range * (range - (yy - jj).abs()) / range
                                * move2;
                    }
                }
            }
        }
    }

    // As per https://github.com/karttapullautin/karttapullautin/discussions/154#discussioncomment-11393907
    // If elevation grid point elavion equals with contour interval steps you will get contour topology issues
    // (crossing/touching contours). This was implemented to avoid that. 0.02 (two centimeters) is just a random
    // small number to avoid that issue, insignificant enough to matter, but big buffer enough to hopefully make
    // it not get back to "bad value" for it getting rounded somewhere. Sure, it could be some fraction of
    // contour interval, but in real world 2 cm is insignificant enough.
    for (_, _, h) in xyz2.grid.iter_mut() {
        let tmp = (*h / interval + 0.5).floor() * interval;
        if (tmp - *h).abs() < ELEVATION_SNAP_M {
            if *h - tmp < 0.0 {
                *h = tmp - ELEVATION_SNAP_M;
            } else {
                *h = tmp + ELEVATION_SNAP_M;
            }
        }
    }

    // write the updated heightmap
    let heightmap_out = tmpfolder.join("xyz_knolls.hmap");
    let mut writer = fs.create(heightmap_out)?;
    xyz2.to_bytes(&mut writer)?;

    info!("Done");
    Ok(xyz2)
}

#[cfg(test)]
mod tests {
    use super::{
        ClosedLine, PointGrid, Vec2D, nearest_pin_distances, pin_cell_was_touched,
        smooth_knoll_grid,
    };
    use rustc_hash::FxHashSet;

    fn brute_force_distances(points: &[(f64, f64)]) -> Vec<f64> {
        points
            .iter()
            .enumerate()
            .map(|(i, &(x, y))| {
                points
                    .iter()
                    .enumerate()
                    .filter(|(j, _)| *j != i)
                    .map(|(_, &(px, py))| (px - x).abs().max((py - y).abs()))
                    .fold(f64::MAX, f64::min)
            })
            .collect()
    }

    fn reference_smooth_knoll_grid(grid: &mut Vec2D<f64>) {
        let original = grid.clone();
        let xmax = grid.width() - 1;
        let ymax = grid.height() - 1;
        for i in 2..=(xmax - 2) {
            for j in 2..=(ymax - 2) {
                let mut low = f64::MAX;
                let mut high = f64::MIN;
                let mut val = 0.0;
                let mut count = 0;
                for ii in (i - 2)..=(i + 2) {
                    for jj in (j - 2)..=(j + 2) {
                        let tmp = original[(ii, jj)];
                        if tmp < low {
                            low = tmp;
                        }
                        if tmp > high {
                            high = tmp;
                        }
                        count += 1;
                        val += tmp;
                    }
                }
                let steepness = high - low;
                if steepness < 1.25 {
                    let value =
                        (1.25 - steepness) * (val - low - high) / (count as f64 - 2.0) / 1.25
                            + steepness * original[(i, j)] / 1.25;
                    grid[(i, j)] = value;
                }
            }
        }
    }

    #[test]
    fn knoll_grid_smoothing_matches_the_full_copy_reference() {
        for (width, height) in [(5, 5), (7, 12), (13, 8), (24, 19)] {
            let mut expected = Vec2D::new(width, height, 0.0);
            for (x, y, value) in expected.iter_mut() {
                *value = ((x * 17 + y * 11) % 31) as f64 / 10.0;
            }
            let mut actual = expected.clone();
            reference_smooth_knoll_grid(&mut expected);
            smooth_knoll_grid(&mut actual);
            assert_eq!(actual, expected, "grid dimensions {width}×{height}");
        }
    }

    #[test]
    fn knoll_grid_smoothing_leaves_grids_without_a_full_window_unchanged() {
        for (width, height) in [(0, 0), (1, 4), (4, 1), (4, 4), (4, 8), (8, 4)] {
            let mut grid = Vec2D::new(width, height, 2.5);
            let original = grid.clone();
            smooth_knoll_grid(&mut grid);
            assert_eq!(grid, original, "grid dimensions {width}×{height}");
        }
    }

    #[test]
    fn spatial_nearest_distances_match_pairwise_chebyshev_distances() {
        let points = [
            (0.0, 0.0),
            (3.0, 1.0),
            (20.0, 20.0),
            (20.0, 20.0),
            (-1000.0, 2.0),
        ];
        assert_eq!(
            nearest_pin_distances(&points),
            brute_force_distances(&points)
        );
        assert_eq!(nearest_pin_distances(&[(1.0, 2.0)]), vec![f64::MAX]);
    }

    #[test]
    fn fractional_pin_coordinates_match_their_integer_grid_cell() {
        let touched = FxHashSet::from_iter([(20, 21)]);
        assert!(pin_cell_was_touched(&touched, 20.4, 21.9));
        assert!(!pin_cell_was_touched(&touched, 21.0, 21.9));
    }

    #[test]
    fn closed_line_view_repeats_the_first_point_without_copying() {
        let x = [1.0, 4.0, 3.0];
        let y = [2.0, 5.0, 7.0];
        let line = ClosedLine { x: &x, y: &y };
        assert_eq!(line.len(), 4);
        assert_eq!(line.point(0), (1.0, 2.0));
        assert_eq!(line.point(2), (3.0, 7.0));
        assert_eq!(line.point(3), line.point(0));
    }

    #[test]
    fn point_grid_queries_borrowed_records_in_original_order() {
        struct Point {
            x: f64,
            y: f64,
        }

        let points = [
            Point { x: 20.0, y: 20.0 },
            Point { x: 10.0, y: 10.0 },
            Point { x: 30.0, y: 30.0 },
        ];
        let grid = PointGrid::new(&points, |point: &Point| (point.x, point.y));
        let mut found = Vec::new();

        grid.query(9.0, 31.0, 9.0, 31.0, &mut found);

        assert_eq!(found, vec![0, 1, 2]);
        grid.query(10.0, 30.0, 10.0, 30.0, &mut found);
        assert_eq!(found, vec![0]);
    }
}
