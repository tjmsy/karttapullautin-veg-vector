use std::path::Path;

use crate::geometry::{BinaryDxf, Bounds, Geometry, Points, Polylines};
use crate::io::fs::FileSystem;

fn bounds_from_coordinates(coordinates: impl Iterator<Item = (f64, f64)>) -> Option<Bounds> {
    let mut bounds: Option<Bounds> = None;
    for (x, y) in coordinates {
        if let Some(bounds) = &mut bounds {
            bounds.xmin = bounds.xmin.min(x);
            bounds.xmax = bounds.xmax.max(x);
            bounds.ymin = bounds.ymin.min(y);
            bounds.ymax = bounds.ymax.max(y);
        } else {
            bounds = Some(Bounds::new(x, x, y, y));
        }
    }
    bounds
}

fn bounds_from_polylines<P, C>(
    lines: &Polylines<P, C>,
    xy_fn: impl Fn(&P) -> (f64, f64),
) -> Option<Bounds> {
    bounds_from_coordinates(lines.iter().flat_map(|(line, _)| line.iter().map(&xy_fn)))
}

/// Crop the lines that fall outside the bounds by cutting existing lines.
#[allow(clippy::too_many_arguments)]
pub fn polylinebindxfcrop(
    fs: &impl FileSystem,
    input: &Path,
    output: &Path,
    output_dxf: bool,
    minx: f64,
    miny: f64,
    maxx: f64,
    maxy: f64,
) -> anyhow::Result<()> {
    log::debug!("Cropping polylines in binary DXF file: {input:?} to {output:?}");

    // read input file
    let input = BinaryDxf::from_reader(&mut fs.open(input)?)?;
    let bounds = input.bounds().clone();

    let geometry = input
        .take_geometry()
        .into_iter()
        .next()
        .ok_or_else(|| anyhow::anyhow!("input file should contain 2D or 3D lines"))?;
    let (output_lines, bounds) = match geometry {
        Geometry::Polylines2(polylines) => {
            let lines = crop_lines(polylines, minx, miny, maxx, maxy, |p| (p.x, p.y));
            let bounds = bounds_from_polylines(&lines, |p| (p.x, p.y)).unwrap_or(bounds);
            (lines.into(), bounds)
        }
        Geometry::Polylines3(polylines) => {
            let lines = crop_lines(polylines, minx, miny, maxx, maxy, |p| (p.x, p.y));
            let bounds = bounds_from_polylines(&lines, |p| (p.x, p.y)).unwrap_or(bounds);
            (lines.into(), bounds)
        }
        _ => anyhow::bail!("input file should contain 2D or 3D lines"),
    };

    let out = BinaryDxf::new(bounds, vec![output_lines]);
    out.to_writer(&mut fs.create(output)?)?;

    if output_dxf {
        // remove the .bin extension for the DXF output
        out.to_dxf(&mut fs.create(output.with_extension(""))?)?;
    }

    Ok(())
}

/// Generic inner logic to work with any point type and Classification. Only need to provide an
/// extractor function that will get the x & y components (which is what we are cropping)
fn crop_lines<P: Clone, C: Copy>(
    input_lines: Polylines<P, C>,
    minx: f64,
    miny: f64,
    maxx: f64,
    maxy: f64,
    xy_fn: impl Fn(&P) -> (f64, f64),
) -> Polylines<P, C> {
    let mut output_lines = Polylines::<_, _>::new();

    let (input_points, line_ends, classifications) = input_lines.into_parts();
    let mut input_points = input_points.into_iter();
    let mut line_start = 0;
    for (line_end, c) in line_ends.into_iter().zip(classifications) {
        let line_capacity = line_end - line_start;
        let mut pre = None;
        let mut prex = 0.0;
        let mut prey = 0.0;
        let mut pointcount = 0;
        let mut poly = None;
        for point in input_points.by_ref().take(line_capacity) {
            let (valx, valy) = xy_fn(&point);
            if valx >= minx && valx <= maxx && valy >= miny && valy <= maxy {
                let poly = poly.get_or_insert_with(|| Vec::with_capacity(line_capacity));
                if let Some(pre) = pre.take()
                    && pointcount == 0
                    && (prex < minx || prey < miny)
                {
                    poly.push(pre);
                    pointcount += 1;
                }
                poly.push(point);
                pointcount += 1;
                pre = None;
            } else if pointcount > 1 {
                if valx < minx || valy < miny {
                    poly.as_mut().unwrap().push(point.clone());
                }

                output_lines.push(poly.take().unwrap(), c);
                pointcount = 0;
                pre = Some(point);
            } else {
                pre = Some(point);
            }
            prex = valx;
            prey = valy;
        }
        if pointcount > 1 {
            output_lines.push(poly.take().unwrap(), c);
        }
        line_start = line_end;
    }
    output_lines
}

/// Removes points that fall outside the provided bounds and writes the remaining points to the
/// output file.
#[allow(clippy::too_many_arguments)]
pub fn pointbindxfcrop(
    fs: &impl FileSystem,
    input: &Path,
    output: &Path,
    output_dxf: bool,
    minx: f64,
    miny: f64,
    maxx: f64,
    maxy: f64,
) -> anyhow::Result<()> {
    log::debug!("Cropping points in binary DXF file: {input:?} to {output:?}");
    // read input file
    let input = BinaryDxf::from_reader(&mut fs.open(input)?)?;

    let original_bounds = input.bounds().clone();
    let Some(Geometry::Points(points)) = input.take_geometry().into_iter().next() else {
        anyhow::bail!("input file should contain points");
    };

    // filter all the points
    let mut output_points = Points::with_capacity(points.len());
    for (p, c) in points.into_iter() {
        if p.x >= minx && p.x <= maxx && p.y >= miny && p.y <= maxy {
            output_points.push(p, c);
        }
    }

    let bounds = bounds_from_coordinates(output_points.iter().map(|(point, _)| (point.x, point.y)))
        .unwrap_or(original_bounds);
    let out = BinaryDxf::new(bounds, vec![output_points.into()]);
    out.to_writer(&mut fs.create(output)?)?;

    if output_dxf {
        // remove the .bin extension for the DXF output
        out.to_dxf(&mut fs.create(output.with_extension(""))?)?;
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{
        bounds_from_coordinates, bounds_from_polylines, crop_lines, pointbindxfcrop,
        polylinebindxfcrop,
    };
    use crate::geometry::{BinaryDxf, Bounds, Classification, Geometry, Point2, Points, Polylines};
    use crate::io::fs::{FileSystem, memory::MemoryFileSystem};
    use std::path::Path;

    fn write_input(fs: &MemoryFileSystem, geometry: Geometry) {
        let input = BinaryDxf::new(Bounds::new(0.0, 100.0, 0.0, 100.0), vec![geometry]);
        input
            .to_writer(&mut fs.create("input.bin").unwrap())
            .unwrap();
    }

    fn write_input_without_geometry(fs: &MemoryFileSystem) {
        let input = BinaryDxf::new(Bounds::new(0.0, 100.0, 0.0, 100.0), Vec::new());
        input
            .to_writer(&mut fs.create("input.bin").unwrap())
            .unwrap();
    }

    fn read_output_bounds(fs: &MemoryFileSystem) -> Bounds {
        BinaryDxf::from_reader(&mut fs.open("output.bin").unwrap())
            .unwrap()
            .bounds()
            .clone()
    }

    #[test]
    fn bounds_from_coordinates_tracks_actual_extents_and_empty_input() {
        let bounds =
            bounds_from_coordinates([(4.0, -2.0), (-3.0, 8.0), (1.0, 5.0)].into_iter()).unwrap();

        assert_eq!(bounds.xmin, -3.0);
        assert_eq!(bounds.xmax, 4.0);
        assert_eq!(bounds.ymin, -2.0);
        assert_eq!(bounds.ymax, 8.0);
        assert!(bounds_from_coordinates(std::iter::empty()).is_none());
    }

    #[test]
    fn bounds_from_polylines_ignores_empty_lines() {
        let mut lines = Polylines::<Point2, u8>::new();
        lines.push(Vec::new(), 0);
        lines.push(
            vec![Point2 { x: 4.0, y: 9.0 }, Point2 { x: -2.0, y: 3.0 }],
            1,
        );

        let bounds = bounds_from_polylines(&lines, |point| (point.x, point.y)).unwrap();

        assert_eq!(bounds.xmin, -2.0);
        assert_eq!(bounds.xmax, 4.0);
        assert_eq!(bounds.ymin, 3.0);
        assert_eq!(bounds.ymax, 9.0);
    }

    #[test]
    fn crop_lines_preserves_fragments_across_repeated_bounds_crossings() {
        let points = [
            Point2::new(-1.0, -1.0),
            Point2::new(1.0, 1.0),
            Point2::new(2.0, 2.0),
            Point2::new(12.0, 12.0),
            Point2::new(-2.0, 4.0),
            Point2::new(3.0, 3.0),
            Point2::new(4.0, 4.0),
        ];
        let mut input = Polylines::new();
        input.push(points.to_vec(), Classification::Contour);

        let output = crop_lines(input, 0.0, 0.0, 10.0, 10.0, |point| (point.x, point.y));
        let lines: Vec<_> = output.iter().map(|(line, _)| line.to_vec()).collect();

        assert_eq!(
            lines,
            vec![
                vec![
                    Point2::new(-1.0, -1.0),
                    Point2::new(1.0, 1.0),
                    Point2::new(2.0, 2.0),
                ],
                vec![
                    Point2::new(-2.0, 4.0),
                    Point2::new(3.0, 3.0),
                    Point2::new(4.0, 4.0)
                ],
            ]
        );
    }

    #[test]
    fn crop_lines_discards_nonintersecting_lines_without_output_buffers() {
        let mut input = Polylines::new();
        input.push(
            vec![Point2::new(20.0, 20.0), Point2::new(30.0, 30.0)],
            Classification::Contour,
        );

        let output = crop_lines(input, 0.0, 0.0, 10.0, 10.0, |point| (point.x, point.y));

        assert_eq!(output.len(), 0);
    }

    #[test]
    fn polyline_crop_writes_bounds_of_cropped_geometry() {
        let fs = MemoryFileSystem::new();
        let mut lines = Polylines::new();
        lines.push(
            vec![Point2::new(11.0, 12.0), Point2::new(18.0, 19.0)],
            Classification::Contour,
        );
        write_input(&fs, lines.into());

        polylinebindxfcrop(
            &fs,
            Path::new("input.bin"),
            Path::new("output.bin"),
            false,
            10.0,
            10.0,
            20.0,
            20.0,
        )
        .unwrap();

        let bounds = read_output_bounds(&fs);
        assert_eq!(bounds.xmin, 11.0);
        assert_eq!(bounds.xmax, 18.0);
        assert_eq!(bounds.ymin, 12.0);
        assert_eq!(bounds.ymax, 19.0);
    }

    #[test]
    fn point_crop_writes_bounds_of_retained_points() {
        let fs = MemoryFileSystem::new();
        let mut points = Points::new();
        points.push(Point2::new(11.0, 12.0), Classification::Contour);
        points.push(Point2::new(18.0, 19.0), Classification::Contour);
        points.push(Point2::new(30.0, 40.0), Classification::Contour);
        write_input(&fs, points.into());

        pointbindxfcrop(
            &fs,
            Path::new("input.bin"),
            Path::new("output.bin"),
            false,
            10.0,
            10.0,
            20.0,
            20.0,
        )
        .unwrap();

        let bounds = read_output_bounds(&fs);
        assert_eq!(bounds.xmin, 11.0);
        assert_eq!(bounds.xmax, 18.0);
        assert_eq!(bounds.ymin, 12.0);
        assert_eq!(bounds.ymax, 19.0);
    }

    #[test]
    fn crop_commands_return_an_error_when_input_has_no_geometry() {
        let fs = MemoryFileSystem::new();
        write_input_without_geometry(&fs);

        let polyline_error = polylinebindxfcrop(
            &fs,
            Path::new("input.bin"),
            Path::new("lines.bin"),
            false,
            0.0,
            0.0,
            1.0,
            1.0,
        )
        .unwrap_err();
        assert!(polyline_error.to_string().contains("should contain"));

        let point_error = pointbindxfcrop(
            &fs,
            Path::new("input.bin"),
            Path::new("points.bin"),
            false,
            0.0,
            0.0,
            1.0,
            1.0,
        )
        .unwrap_err();
        assert!(point_error.to_string().contains("should contain points"));
    }
}
