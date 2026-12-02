use std::io::{Read, Write};

use tiny_skia::{PathBuilder, Transform};

use crate::io::fs::FileSystem;

pub struct Canvas<'a> {
    pixmap: Option<tiny_skia::Pixmap>,
    width: u32,
    height: u32,
    ppaint: tiny_skia::Paint<'a>,
    stroke: tiny_skia::Stroke,
}

#[derive(Clone, Copy)]
pub struct Color {
    pub r: u8,
    pub g: u8,
    pub b: u8,
}

impl From<image::Rgba<u8>> for Color {
    fn from(c: image::Rgba<u8>) -> Self {
        Self::new(c[0], c[1], c[2])
    }
}

impl Color {
    pub fn new(r: u8, g: u8, b: u8) -> Self {
        Self { r, g, b }
    }
}

impl Canvas<'_> {
    pub fn new(width: u32, height: u32) -> Self {
        // Most shapefile layers are unused for a given map. Defer their large
        // backing allocation until the first draw or save operation.
        Self::with_dimensions(width, height)
    }

    fn from_pixmap(pixmap: tiny_skia::Pixmap) -> Self {
        let (width, height) = (pixmap.width(), pixmap.height());
        let mut canvas = Self::with_dimensions(width, height);
        canvas.pixmap = Some(pixmap);
        canvas
    }

    fn with_dimensions(width: u32, height: u32) -> Self {
        let mut ppaint = tiny_skia::Paint::default();
        ppaint.set_color(tiny_skia::Color::BLACK);
        ppaint.anti_alias = false;

        let stroke = tiny_skia::Stroke {
            width: 1.0,
            ..Default::default()
        };

        Canvas {
            pixmap: None,
            width,
            height,
            ppaint,
            stroke,
        }
    }

    fn pixmap_mut(&mut self) -> &mut tiny_skia::Pixmap {
        let (width, height) = (self.width, self.height);
        self.pixmap
            .get_or_insert_with(|| tiny_skia::Pixmap::new(width, height).unwrap())
    }

    #[inline]
    pub fn set_line_width(&mut self, width: f32) {
        self.stroke.width = width;
    }

    #[inline]
    pub fn set_color(&mut self, rgb: Color) {
        self.ppaint
            .set_color(tiny_skia::Color::from_rgba8(rgb.r, rgb.g, rgb.b, 255));
    }

    #[inline]
    pub fn set_transparent_color(&mut self) {
        self.ppaint.blend_mode = tiny_skia::BlendMode::SourceIn;
        self.ppaint
            .set_color(tiny_skia::Color::from_rgba8(0, 0, 0, 0));
    }

    #[inline]
    pub fn set_stroke_cap_round(&mut self) {
        self.stroke.line_cap = tiny_skia::LineCap::Round;
    }

    #[inline]
    pub fn unset_stroke_cap(&mut self) {
        self.stroke.line_cap = tiny_skia::LineCap::Butt;
    }

    #[inline]
    pub fn set_dash(&mut self, interval_on: f32, interval_off: f32) {
        self.stroke.dash = tiny_skia::StrokeDash::new(vec![interval_on, interval_off], 0.0);
    }

    #[inline]
    pub fn unset_dash(&mut self) {
        self.stroke.dash = None;
    }

    #[inline]
    pub fn draw_polyline(&mut self, pts: &[(f32, f32)]) {
        let Some(&(first_x, first_y)) = pts.first() else {
            return;
        };
        let mut pb = PathBuilder::new();

        pb.move_to(first_x, first_y);
        for pt in pts.iter() {
            pb.line_to(pt.0, pt.1);
        }
        let path = pb.finish().unwrap();

        self.pixmap_mut();
        self.pixmap.as_mut().unwrap().stroke_path(
            &path,
            &self.ppaint,
            &self.stroke,
            Transform::identity(),
            None,
        );
    }

    #[inline]
    pub fn draw_closed_polyline(&mut self, pts: &[(f32, f32)]) {
        let Some(&(first_x, first_y)) = pts.first() else {
            return;
        };
        let mut pb = PathBuilder::new();
        pb.move_to(first_x, first_y);
        for pt in pts.iter() {
            pb.line_to(pt.0, pt.1);
        }
        let path = pb.finish().unwrap();

        self.pixmap_mut();
        self.pixmap.as_mut().unwrap().stroke_path(
            &path,
            &self.ppaint,
            &self.stroke,
            Transform::identity(),
            None,
        );
    }

    #[inline]
    pub fn draw_filled_polygon(&mut self, apts: &[Vec<(f32, f32)>]) {
        let mut pb = PathBuilder::new();
        for pts in apts {
            let Some(&(first_x, first_y)) = pts.first() else {
                continue;
            };
            pb.move_to(first_x, first_y);
            for pt in pts.iter() {
                pb.line_to(pt.0, pt.1);
            }
        }
        let Some(path) = pb.finish() else {
            return;
        };

        self.stroke.width = 1.0;

        self.pixmap_mut();
        self.pixmap.as_mut().unwrap().fill_path(
            &path,
            &self.ppaint,
            tiny_skia::FillRule::Winding,
            Transform::identity(),
            None,
        );

        self.pixmap_mut();
        self.pixmap.as_mut().unwrap().stroke_path(
            &path,
            &self.ppaint,
            &self.stroke,
            Transform::identity(),
            None,
        );
    }

    #[inline]
    pub fn save_as(
        &mut self,
        fs: &impl FileSystem,
        filename: &std::path::Path,
    ) -> anyhow::Result<()> {
        let data = self.pixmap_mut().encode_png()?;

        let mut file = fs.create(filename)?;
        file.write_all(&data)?;
        Ok(())
    }

    #[inline]
    pub fn load_from(fs: &impl FileSystem, filename: &std::path::Path) -> anyhow::Result<Self> {
        let file_size = fs.file_size(filename)?;
        let mut file = fs.open(filename)?;
        let mut buff = Vec::with_capacity(file_size as usize);
        file.read_to_end(&mut buff)?;
        let pixmap = tiny_skia::Pixmap::decode_png(&buff)?;
        Ok(Canvas::from_pixmap(pixmap))
    }

    #[inline]
    pub fn overlay(&mut self, other_canvas: &mut Canvas, x: f32, y: f32) {
        let Some(source) = other_canvas.pixmap.as_ref() else {
            return;
        };
        self.pixmap_mut();
        self.pixmap.as_mut().unwrap().draw_pixmap(
            x as i32,
            y as i32,
            source.as_ref(),
            &tiny_skia::PixmapPaint::default(),
            tiny_skia::Transform::identity(),
            None,
        );
    }
}
