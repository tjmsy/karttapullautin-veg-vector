use crate::palette::{BLACK_RGB, TRANSPARENT_BLACK_RGBA, WHITE_RGB, WHITE_RGBA};
use image::{DynamicImage, RgbImage, RgbaImage};
use imageproc::drawing::draw_filled_rect_mut;
use imageproc::filter::median_filter;
use imageproc::rect::Rect;
use log::info;
use std::{error::Error, path::Path};

use crate::io::xyz::{XyzInternalReader, XyzRecord, visit_slice_or};
use crate::io::{fs::FileSystem, heightmap::HeightMap};

pub fn blocks(fs: &impl FileSystem, tmpfolder: &Path) -> Result<(), Box<dyn Error>> {
    blocks_with_points(fs, tmpfolder, None)
}

pub(crate) fn blocks_with_points(
    fs: &impl FileSystem,
    tmpfolder: &Path,
    points: Option<&[XyzRecord]>,
) -> Result<(), Box<dyn Error>> {
    info!("Identifying blocks...");

    let heightmap_in = tmpfolder.join("xyz2.hmap");
    let hmap = HeightMap::from_file(fs, heightmap_in)?;

    let xstartxyz = hmap.xoffset;
    let ystartxyz = hmap.yoffset;
    let size = hmap.scale;

    let xmax = hmap.grid.width() - 1;
    let ymax = hmap.grid.height() - 1;

    let mut img = RgbImage::from_pixel(xmax as u32 * 2, ymax as u32 * 2, WHITE_RGB);
    let mut img2 = RgbaImage::from_pixel(xmax as u32 * 2, ymax as u32 * 2, TRANSPARENT_BLACK_RGBA);

    let black = BLACK_RGB;
    let white = WHITE_RGBA;

    let xyz_file_in = tmpfolder.join("xyztemp.xyz.bin");
    visit_slice_or(
        points,
        || XyzInternalReader::new(fs.open(&xyz_file_in)?),
        |r| {
            let (x, y, h) = (r.x, r.y, r.z as f64);
            let r3 = r.classification;
            let r4 = r.number_of_returns;
            let r5 = r.return_number;

            let xx = ((x - xstartxyz) / size).floor() as u64;
            let yy = ((y - ystartxyz) / size).floor() as u64;
            let ground = match (usize::try_from(xx), usize::try_from(yy)) {
                (Ok(xx), Ok(yy)) if xx < hmap.grid.width() && yy < hmap.grid.height() => {
                    hmap.grid[(xx, yy)]
                }
                _ => 0.0,
            };
            if r3 != 2 && r3 != 9 && r4 == 1 && r5 == 1 && h - ground > 2.0 {
                draw_filled_rect_mut(
                    &mut img,
                    Rect::at(
                        (x - xstartxyz - 1.0) as i32,
                        (ystartxyz + 2.0 * ymax as f64 - y - 1.0) as i32,
                    )
                    .of_size(3, 3),
                    black,
                );
            } else {
                draw_filled_rect_mut(
                    &mut img2,
                    Rect::at(
                        (x - xstartxyz - 1.0) as i32,
                        (ystartxyz + 2.0 * ymax as f64 - y - 1.0) as i32,
                    )
                    .of_size(3, 3),
                    white,
                );
            }
        },
    )?;

    img2.write_to(
        &mut fs.create(tmpfolder.join("blocks2.png"))?,
        image::ImageFormat::Png,
    )?;

    let mut img = DynamicImage::ImageRgb8(img);

    image::imageops::overlay(&mut img, &DynamicImage::ImageRgba8(img2), 0, 0);

    let filter_size = 2;
    img = image::DynamicImage::ImageRgb8(median_filter(&img.to_rgb8(), filter_size, filter_size));

    img.write_to(
        &mut fs.create(tmpfolder.join("blocks.png"))?,
        image::ImageFormat::Png,
    )?;
    info!("Done");
    Ok(())
}
