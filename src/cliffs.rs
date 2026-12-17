use image::RgbImage;
use log::info;
use rand::prelude::*;
use std::borrow::Cow;
use std::error::Error;
use std::path::Path;

use crate::config::Config;
use crate::geometry::{BinaryDxf, Bounds, Classification, Point2, Polylines};
use crate::io::fs::FileSystem;
use crate::io::heightmap::HeightMap;
use crate::io::xyz::{XyzInternalReader, XyzRecord, visit_slice_or};
use crate::palette::{BLACK_RGB, WHITE_RGB};
use crate::raster_limits::RasterSize;
use crate::vec2d::Vec2D;

pub fn makecliffs(
    fs: &impl FileSystem,
    config: &Config,
    tmpfolder: &Path,
) -> Result<(), Box<dyn Error>> {
    makecliffs_with_points(fs, config, tmpfolder, None)
}

pub(crate) fn makecliffs_with_points(
    fs: &impl FileSystem,
    config: &Config,
    tmpfolder: &Path,
    points: Option<&[XyzRecord]>,
) -> Result<(), Box<dyn Error>> {
    info!("Identifying cliffs...");

    let &Config {
        c1_limit,
        c2_limit,
        cliff_thin,
        steep_factor,
        flat_place,
        mut no_small_ciffs,
        ..
    } = config;

    if no_small_ciffs == 0.0 {
        no_small_ciffs = 6.0;
    } else {
        no_small_ciffs -= flat_place;
    }

    let heightmap_in = tmpfolder.join("xyz2.hmap");
    let mut reader = fs.open(&heightmap_in)?;
    let layout = HeightMap::read_layout(&mut reader)?;
    if !layout.scale.is_finite() || layout.scale <= 0.0 || layout.width == 0 || layout.height == 0 {
        return Err(anyhow::anyhow!("invalid cliff heightmap layout {layout:?}").into());
    }

    // in world coordinates
    let xstart = layout.xoffset;
    let ystart = layout.yoffset;
    let size = layout.scale;
    let xmax = xstart + size * layout.width as f64;
    let ymax = ystart + size * layout.height as f64;
    let image_size = RasterSize::from_dimensions(xmax - xstart, ymax - ystart)?;
    let xmin = (xstart / 3.0).floor() * 3.0;
    let ymin = (ystart / 3.0).floor() * 3.0;
    let bucket_size = RasterSize::from_dimensions(
        ((xmax - xmin) / 3.0).ceil() + 1.0,
        ((ymax - ymin) / 3.0).ceil() + 1.0,
    )?;
    let image_bytes = image_size.validate(config, "cliff RGB image", 3)?;
    let grid_bytes = RasterSize {
        width: layout.width,
        height: layout.height,
    }
    .validate(
        config,
        "cliff heightmap and steepness",
        (2 * size_of::<f64>()) as u64,
    )?;
    let bucket_bytes = bucket_size.validate(
        config,
        "cliff 3 m buckets",
        size_of::<Vec<(f64, f64, f64)>>() as u64,
    )?;
    let peak_bytes = u128::from(image_bytes) + u128::from(grid_bytes) + u128::from(bucket_bytes);
    if peak_bytes > u128::from(config.raster_max_bytes) || peak_bytes > usize::MAX as u128 {
        return Err(anyhow::anyhow!("cliff rasters exceed the {} byte limit ({peak_bytes} estimated concurrent bytes, RGB image {image_size:?}, heightmap {} x {}, 3 m buckets {bucket_size:?})", config.raster_max_bytes, layout.width, layout.height).into());
    }
    let (img_width, img_height) = (
        u32::try_from(image_size.width)?,
        u32::try_from(image_size.height)?,
    );
    let hmap = HeightMap::read_grid(&mut reader, layout)?;
    drop(reader);

    let mut steepness = Vec2D::try_new(layout.width, layout.height, f64::NAN)?;

    for i in 3..layout.width.saturating_sub(5) {
        for j in 3..layout.height.saturating_sub(5) {
            let mut low: f64 = f64::MAX;
            let mut high: f64 = f64::MIN;
            for ii in i - 3..i + 4 {
                for jj in j - 3..j + 4 {
                    let value = hmap.grid[(ii, jj)];

                    if value < low {
                        low = value;
                    }
                    if value > high {
                        high = value;
                    }
                }
            }
            steepness[(i, j)] = high - low;
        }
    }

    let mut img = RgbImage::from_pixel(img_width, img_height, WHITE_RGB);

    let mut list_alt = Vec2D::try_new(
        bucket_size.width,
        bucket_size.height,
        Vec::<(f64, f64, f64)>::new(),
    )?;

    let xyz_file_in = tmpfolder.join("xyztemp.xyz.bin");

    let mut rng = rand::rng();
    let randdist = rand::distr::Bernoulli::new(cliff_thin)?;

    visit_slice_or(
        points,
        || XyzInternalReader::new(fs.open(&xyz_file_in)?),
        |r| {
            if cliff_thin == 1.0 || rng.sample(randdist) {
                let (x, y, h) = (r.x, r.y, r.z as f64);
                let r3 = r.classification;

                if r3 == 2 {
                    list_alt[(
                        ((x - xmin).floor() / 3.0) as usize,
                        ((y - ymin).floor() / 3.0) as usize,
                    )]
                        .push((x, y, h));
                }
            }
        },
    )?;

    let w = ((xmax - xmin).floor() / 3.0) as usize;
    let h = ((ymax - ymin).floor() / 3.0) as usize;

    let mut f2_lines = Polylines::new();
    let mut f3_lines = Polylines::new();

    // temporary vector to reuse memory allocations
    let mut t = Vec::<(f64, f64, f64)>::new();
    for x in 0..w + 1 {
        for y in 0..h + 1 {
            if !list_alt[(x, y)].is_empty() {
                t.clear();
                if x >= 1 {
                    if y >= 1 {
                        t.extend(&list_alt[(x - 1, y - 1)]);
                    }
                    t.extend(&list_alt[(x - 1, y)]);
                    if y < h {
                        t.extend(&list_alt[(x - 1, y + 1)]);
                    }
                }
                if y >= 1 {
                    t.extend(&list_alt[(x, y - 1)]);
                }
                t.extend(&list_alt[(x, y)]);
                if y < h {
                    t.extend(&list_alt[(x, y + 1)]);
                }
                if x < w {
                    if y >= 1 {
                        t.extend(&list_alt[(x + 1, y - 1)]);
                    }
                    t.extend(&list_alt[(x + 1, y)]);
                    if y < h {
                        t.extend(&list_alt[(x + 1, y + 1)]);
                    }
                }
                // use a Cow to avoid unnecessary allocation in the case when we don't need to modify the list
                let mut d = Cow::Borrowed(&list_alt[(x, y)]);

                if d.len() > 31 {
                    // since we need to modify it, we need to convert it to mutable
                    // this will actually mutate the outer `d`
                    let d = d.to_mut();

                    // if d has too many points, thin it by keeping every b point
                    let b = ((d.len() - 1) as f64 / 30.0) as usize + 1;
                    let mut idx = 0;
                    d.retain(|_| {
                        idx += 1;
                        idx % b == 0
                    });
                }
                if t.len() > 301 {
                    // if t has too many points, thin it by keeping every b point
                    let b = ((t.len() - 1) as f64 / 300.0) as usize + 1;
                    let mut idx = 0;
                    t.retain(|_| {
                        idx += 1;
                        idx % b == 0
                    })
                }
                let mut temp_max: f64 = f64::MIN;
                let mut temp_min: f64 = f64::MAX;
                for rec in t.iter() {
                    let h0 = rec.2;
                    if temp_max < h0 {
                        temp_max = h0;
                    }
                    if temp_min > h0 {
                        temp_min = h0;
                    }
                }
                if temp_max - temp_min < c1_limit * 0.999 {
                    // no cliffs to add, continue
                    continue;
                }

                for &(x0, y0, h0) in d.iter() {
                    let cliff_length = 1.47;
                    let mut steep = steepness[(
                        ((x0 - xstart) / size) as usize,
                        ((y0 - ystart) / size) as usize,
                    )] - flat_place;
                    if steep.is_nan() {
                        steep = -flat_place;
                    }

                    steep = steep.clamp(0.0, 17.0);

                    let bonus =
                        (c2_limit - c1_limit) * (1.0 - (no_small_ciffs - steep) / no_small_ciffs);
                    let limit = c1_limit + bonus;
                    let mut bonus = c2_limit * steep_factor * (steep - no_small_ciffs);
                    if bonus < 0.0 {
                        bonus = 0.0;
                    }
                    let limit2 = c2_limit + bonus;
                    for &(xt, yt, ht) in t.iter() {
                        let temp = h0 - ht;
                        let dist = ((x0 - xt).powi(2) + (y0 - yt).powi(2)).sqrt();
                        if dist > 0.0 {
                            let imgx = ((x0 + xt) / 2.0 - xmin + 0.5) as u32;
                            let imgy = ((y0 + yt) / 2.0 - ymin + 0.5) as u32;
                            if steep < no_small_ciffs
                                && temp > limit
                                && temp > (limit + (dist - limit) * 0.85)
                                && imgx < img.width()
                                && imgy < img.height()
                            {
                                let p = img.get_pixel(imgx, imgy);
                                if p[0] == 255 {
                                    img.put_pixel(imgx, imgy, BLACK_RGB);

                                    f2_lines.push(
                                        vec![
                                            Point2::new(
                                                (x0 + xt) / 2.0 + cliff_length * (y0 - yt) / dist,
                                                (y0 + yt) / 2.0 - cliff_length * (x0 - xt) / dist,
                                            ),
                                            Point2::new(
                                                (x0 + xt) / 2.0 - cliff_length * (y0 - yt) / dist,
                                                (y0 + yt) / 2.0 + cliff_length * (x0 - xt) / dist,
                                            ),
                                        ],
                                        Classification::Cliff2,
                                    );
                                }
                            }

                            if temp > limit2 && temp > (limit2 + (dist - limit2) * 0.85) {
                                f3_lines.push(
                                    vec![
                                        Point2::new(
                                            (x0 + xt) / 2.0 + cliff_length * (y0 - yt) / dist,
                                            (y0 + yt) / 2.0 - cliff_length * (x0 - xt) / dist,
                                        ),
                                        Point2::new(
                                            (x0 + xt) / 2.0 - cliff_length * (y0 - yt) / dist,
                                            (y0 + yt) / 2.0 + cliff_length * (x0 - xt) / dist,
                                        ),
                                    ],
                                    Classification::Cliff3,
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    let f2_dxf = BinaryDxf::new(Bounds::new(xmin, xmax, ymin, ymax), vec![f2_lines.into()]);

    // save binary file
    let mut f2 = fs.create(tmpfolder.join("c2g.dxf.bin"))?;
    f2_dxf.to_writer(&mut f2)?;

    if config.output_dxf {
        f2_dxf.to_dxf(&mut fs.create(tmpfolder.join("c2g.dxf"))?)?;
    }

    drop(f2_dxf);

    let c2_limit = 2.6 * 2.75;

    // if we drop this already here, we can reuse the memory for the second list_alt
    drop(list_alt);

    let mut list_alt = Vec2D::try_new(
        bucket_size.width,
        bucket_size.height,
        Vec::<(f64, f64, f64)>::new(),
    )?;

    for (x, y, h) in hmap.iter() {
        if cliff_thin == 1.0 || rng.sample(randdist) {
            list_alt[(
                ((x - xmin).floor() / 3.0) as usize,
                ((y - ymin).floor() / 3.0) as usize,
            )]
                .push((x, y, h));
        }
    }

    // temporary vector to reuse memory allocations
    let mut t = Vec::<(f64, f64, f64)>::new();
    for x in 0..w + 1 {
        for y in 0..h + 1 {
            let d = &list_alt[(x, y)];
            if !d.is_empty() {
                t.clear();
                if x >= 1 {
                    if y >= 1 {
                        t.extend(&list_alt[(x - 1, y - 1)]);
                    }
                    t.extend(&list_alt[(x - 1, y)]);
                    if y < h {
                        t.extend(&list_alt[(x - 1, y + 1)]);
                    }
                }
                if y >= 1 {
                    t.extend(&list_alt[(x, y - 1)]);
                }
                t.extend(&list_alt[(x, y)]);
                if y < h {
                    t.extend(&list_alt[(x, y + 1)]);
                }
                if x < w {
                    if y >= 1 {
                        t.extend(&list_alt[(x + 1, y - 1)]);
                    }
                    t.extend(&list_alt[(x + 1, y)]);
                    if y < h {
                        t.extend(&list_alt[(x + 1, y + 1)]);
                    }
                }

                for &(x0, y0, h0) in d.iter() {
                    let cliff_length = 1.47;
                    let limit = c2_limit;
                    for &(xt, yt, ht) in t.iter() {
                        let temp = h0 - ht;
                        let dist = ((x0 - xt).powi(2) + (y0 - yt).powi(2)).sqrt();
                        if dist > 0.0 && temp > limit && temp > (limit + (dist - limit) * 0.85) {
                            f3_lines.push(
                                vec![
                                    Point2::new(
                                        (x0 + xt) / 2.0 + cliff_length * (y0 - yt) / dist,
                                        (y0 + yt) / 2.0 - cliff_length * (x0 - xt) / dist,
                                    ),
                                    Point2::new(
                                        (x0 + xt) / 2.0 - cliff_length * (y0 - yt) / dist,
                                        (y0 + yt) / 2.0 + cliff_length * (x0 - xt) / dist,
                                    ),
                                ],
                                Classification::Cliff4,
                            );
                        }
                    }
                }
            }
        }
    }

    let f3_dxf = BinaryDxf::new(Bounds::new(xmin, xmax, ymin, ymax), vec![f3_lines.into()]);

    // save binary file
    let mut f3 = fs.create(tmpfolder.join("c3g.dxf.bin"))?;
    f3_dxf.to_writer(&mut f3)?;

    if config.output_dxf {
        f3_dxf.to_dxf(&mut fs.create(tmpfolder.join("c3g.dxf"))?)?;
    }

    img.write_to(
        &mut fs.create(tmpfolder.join("c2.png"))?,
        image::ImageFormat::Png,
    )?;

    info!("Done");
    Ok(())
}
