//! This mod contains structs for storing and loading different types of geometry, like Polylines
//! and a list of Points.
//!
//! These types also have helpers for exporting them to DXF format.

/// A 2D point
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Point2 {
    /// The x coordinate of this point.
    pub x: f64,
    /// The y coordinate of this point.
    pub y: f64,
}

impl Point2 {
    /// Create a new point from the given coordinates.
    pub fn new(x: f64, y: f64) -> Self {
        Self { x, y }
    }
}

/// A 3D point (eg. 2D + height)
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Point3 {
    /// The x coordinate of this point.
    pub x: f64,
    /// The y coordinate of this point.
    pub y: f64,
    /// The z coordinate of this point (height).
    pub z: f64,
}

impl Point3 {
    /// Create a new point from the given coordinates.
    pub fn new(x: f64, y: f64, z: f64) -> Self {
        Self { x, y, z }
    }
}

/// A collection of points with associated classification. This classification is also used to put
/// the DXF objects into separate layers.
#[derive(Debug, Clone, Default, serde::Serialize, serde::Deserialize)]
pub struct Points {
    points: Vec<Point2>,
    classification: Vec<Classification>,
}

impl Points {
    pub fn new() -> Self {
        Self {
            points: Vec::new(),
            classification: Vec::new(),
        }
    }

    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            points: Vec::with_capacity(capacity),
            classification: Vec::with_capacity(capacity),
        }
    }

    #[allow(clippy::len_without_is_empty)]
    pub fn len(&self) -> usize {
        self.points.len()
    }

    /// Add a point to this collection.
    pub fn push(&mut self, point: Point2, class: Classification) {
        self.points.push(point);
        self.classification.push(class);
    }

    /// Iterate over the points in this collection.
    pub fn iter(&self) -> impl Iterator<Item = (&Point2, &Classification)> {
        self.points.iter().zip(self.classification.iter())
    }
}

impl IntoIterator for Points {
    type Item = (Point2, Classification);

    type IntoIter = std::iter::Zip<std::vec::IntoIter<Point2>, std::vec::IntoIter<Classification>>;

    fn into_iter(self) -> Self::IntoIter {
        self.points.into_iter().zip(self.classification)
    }
}

/// A collection of line vertices stored contiguously, with the end of each line.
/// Its serialized representation remains a list of point lists for BinaryDxf compatibility.
#[derive(Debug, Clone)]
struct FlatLineList<P> {
    points: Vec<P>,
    ends: Vec<usize>,
}

impl<P> Default for FlatLineList<P> {
    fn default() -> Self {
        Self {
            points: Vec::new(),
            ends: Vec::new(),
        }
    }
}

impl<P> FlatLineList<P> {
    fn with_capacity(lines: usize) -> Self {
        Self {
            points: Vec::new(),
            ends: Vec::with_capacity(lines),
        }
    }

    fn push(&mut self, mut line: Vec<P>) {
        self.points.append(&mut line);
        self.ends.push(self.points.len());
    }

    fn pop(&mut self) {
        self.ends.pop();
        self.points.truncate(self.ends.last().copied().unwrap_or(0));
    }

    fn iter(&self) -> impl Iterator<Item = &[P]> {
        self.ends.iter().enumerate().map(|(index, &end)| {
            let start = index
                .checked_sub(1)
                .map_or(0, |previous| self.ends[previous]);
            &self.points[start..end]
        })
    }

    fn len(&self) -> usize {
        self.ends.len()
    }
}

impl<P: serde::Serialize> serde::Serialize for FlatLineList<P> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeSeq;

        let mut lines = serializer.serialize_seq(Some(self.ends.len()))?;
        let mut start = 0;
        for &end in &self.ends {
            lines.serialize_element(&self.points[start..end])?;
            start = end;
        }
        lines.end()
    }
}

struct FlatLineSeed<'a, P> {
    points: &'a mut Vec<P>,
}

impl<'de, P: serde::Deserialize<'de>> serde::de::DeserializeSeed<'de> for FlatLineSeed<'_, P> {
    type Value = ();

    fn deserialize<D: serde::Deserializer<'de>>(self, deserializer: D) -> Result<(), D::Error> {
        struct LineVisitor<'a, P>(&'a mut Vec<P>);

        impl<'de, P: serde::Deserialize<'de>> serde::de::Visitor<'de> for LineVisitor<'_, P> {
            type Value = ();

            fn expecting(&self, formatter: &mut std::fmt::Formatter) -> std::fmt::Result {
                formatter.write_str("a sequence of line vertices")
            }

            fn visit_seq<A: serde::de::SeqAccess<'de>>(self, mut seq: A) -> Result<(), A::Error> {
                while let Some(point) = seq.next_element()? {
                    self.0.push(point);
                }
                Ok(())
            }
        }

        deserializer.deserialize_seq(LineVisitor(self.points))
    }
}

impl<'de, P: serde::Deserialize<'de>> serde::Deserialize<'de> for FlatLineList<P> {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct LinesVisitor<P>(std::marker::PhantomData<P>);

        impl<'de, P: serde::Deserialize<'de>> serde::de::Visitor<'de> for LinesVisitor<P> {
            type Value = FlatLineList<P>;

            fn expecting(&self, formatter: &mut std::fmt::Formatter) -> std::fmt::Result {
                formatter.write_str("a sequence of polylines")
            }

            fn visit_seq<A: serde::de::SeqAccess<'de>>(
                self,
                mut seq: A,
            ) -> Result<Self::Value, A::Error> {
                let mut lines = FlatLineList::default();
                while seq
                    .next_element_seed(FlatLineSeed {
                        points: &mut lines.points,
                    })?
                    .is_some()
                {
                    lines.ends.push(lines.points.len());
                }
                Ok(lines)
            }
        }

        deserializer.deserialize_seq(LinesVisitor(std::marker::PhantomData))
    }
}

/// A collection of polylines with associated classification.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct Polylines<P, C> {
    polylines: FlatLineList<P>,
    classification: Vec<C>,
}

impl<P, C> Polylines<P, C> {
    pub fn new() -> Self {
        Self {
            polylines: FlatLineList::default(),
            classification: Vec::new(),
        }
    }

    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            polylines: FlatLineList::with_capacity(capacity),
            classification: Vec::with_capacity(capacity),
        }
    }

    pub fn push(&mut self, polyline: Vec<P>, class: C) {
        self.polylines.push(polyline);
        self.classification.push(class);
    }

    pub fn pop(&mut self) {
        self.polylines.pop();
        self.classification.pop();
    }

    pub fn iter(&self) -> impl Iterator<Item = (&[P], &C)> {
        self.polylines.iter().zip(self.classification.iter())
    }

    #[allow(clippy::len_without_is_empty)]
    pub fn len(&self) -> usize {
        self.polylines.len()
    }

    /// Consume this collection into its contiguous points, line end offsets, and classifications.
    pub fn into_parts(self) -> (Vec<P>, Vec<usize>, Vec<C>) {
        (
            self.polylines.points,
            self.polylines.ends,
            self.classification,
        )
    }

    /// Keep matching lines while compacting their vertices in place.
    pub fn retain_lines(mut self, mut keep: impl FnMut(&C) -> bool) -> Self {
        let old_ends = std::mem::take(&mut self.polylines.ends);
        let line_count = old_ends.len().min(self.classification.len());
        let old_ends = &old_ends[..line_count];
        self.classification.truncate(line_count);
        self.polylines
            .points
            .truncate(old_ends.last().copied().unwrap_or(0));
        let mut keep_lines = Vec::with_capacity(old_ends.len());
        let mut output_ends = Vec::new();
        let mut output_classes = Vec::new();
        let mut line_start = 0;

        for (line_end, class) in old_ends.iter().copied().zip(self.classification) {
            let line_len = line_end - line_start;
            let retain = keep(&class);
            keep_lines.push(retain);
            if retain {
                output_ends.push(output_ends.last().copied().unwrap_or(0) + line_len);
                output_classes.push(class);
            }
            line_start = line_end;
        }

        let mut point_index = 0;
        let mut line_index = 0;
        self.polylines.points.retain(|_| {
            while point_index >= old_ends[line_index] {
                line_index += 1;
            }
            let retain = keep_lines[line_index];
            point_index += 1;
            retain
        });

        Self {
            polylines: FlatLineList {
                points: self.polylines.points,
                ends: output_ends,
            },
            classification: output_classes,
        }
    }
}

impl<P, C> Default for Polylines<P, C> {
    fn default() -> Self {
        Self::new()
    }
}

impl<P, C> IntoIterator for Polylines<P, C> {
    type Item = (Vec<P>, C);

    type IntoIter = PolylinesIntoIter<P, C>;

    fn into_iter(self) -> Self::IntoIter {
        PolylinesIntoIter {
            points: self.polylines.points.into_iter(),
            ends: self.polylines.ends.into_iter(),
            classification: self.classification.into_iter(),
            start: 0,
        }
    }
}

pub struct PolylinesIntoIter<P, C> {
    points: std::vec::IntoIter<P>,
    ends: std::vec::IntoIter<usize>,
    classification: std::vec::IntoIter<C>,
    start: usize,
}

impl<P, C> Iterator for PolylinesIntoIter<P, C> {
    type Item = (Vec<P>, C);

    fn next(&mut self) -> Option<Self::Item> {
        let end = self.ends.next()?;
        let mut line = Vec::with_capacity(end - self.start);
        line.extend(self.points.by_ref().take(end - self.start));
        self.start = end;
        Some((line, self.classification.next()?))
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let remaining = self.ends.len().min(self.classification.len());
        (remaining, Some(remaining))
    }
}

impl<P, C> ExactSizeIterator for PolylinesIntoIter<P, C> {}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub enum Geometry {
    Points(Points),

    /// Polylines2 is used for 2D polylines with a classification.
    Polylines2(Polylines<Point2, Classification>),

    /// Polylines3 is used for 2D polylines with a height (z coordinate).
    Polylines3(Polylines<Point3, (Classification, f64)>), // Classification + height
}

impl From<Points> for Geometry {
    fn from(points: Points) -> Self {
        Geometry::Points(points)
    }
}
impl From<Polylines<Point2, Classification>> for Geometry {
    fn from(polylines: Polylines<Point2, Classification>) -> Self {
        Geometry::Polylines2(polylines)
    }
}
impl From<Polylines<Point3, (Classification, f64)>> for Geometry {
    fn from(polylines: Polylines<Point3, (Classification, f64)>) -> Self {
        Geometry::Polylines3(polylines)
    }
}

/// The version of the BinaryDxf file format. If any content of the [`BinaryDxf`] struct changes,
/// including any sub-fields (basically anything in this mod) we need to increase this version.
const BINARY_DXF_VERSION: usize = 1;

#[derive(Debug, serde::Serialize, serde::Deserialize)]
pub struct BinaryDxf {
    /// the version of the program that created this file, used to detect stale temp files
    version: String,
    bounds: Bounds,
    data: Vec<Geometry>,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct Bounds {
    pub xmin: f64,
    pub xmax: f64,
    pub ymin: f64,
    pub ymax: f64,
}

impl Bounds {
    pub fn new(xmin: f64, xmax: f64, ymin: f64, ymax: f64) -> Self {
        Self {
            xmin,
            xmax,
            ymin,
            ymax,
        }
    }
}

impl BinaryDxf {
    pub fn new(bounds: Bounds, data: Vec<Geometry>) -> Self {
        Self {
            version: BINARY_DXF_VERSION.to_string(),
            bounds,
            data,
        }
    }

    pub fn bounds(&self) -> &Bounds {
        &self.bounds
    }

    /// Get the points in this geometry, or [`None`] if does not contain [`Polylines`] data.
    pub fn take_geometry(self) -> Vec<Geometry> {
        self.data
    }

    /// Serialize this object to a writer.
    pub fn to_writer<W: std::io::Write>(&self, writer: &mut W) -> anyhow::Result<()> {
        crate::util::write_object(writer, self)
    }
    /// Read this object from a reader. Returns an error if the version does not match.
    pub fn from_reader<R: std::io::Read>(reader: &mut R) -> anyhow::Result<Self> {
        let object: Self = crate::util::read_object(reader)?;

        // Prevously we were using the crate version, which is a string starting
        // with 2.X.X, but now we use a simple integer version. Version 1 supports all those
        // "2.X.X" versions as well.
        if (object.version == BINARY_DXF_VERSION.to_string())
            || (BINARY_DXF_VERSION == 1 && object.version.starts_with("2."))
        {
            Ok(object)
        } else {
            anyhow::bail!(
                "This DXF.BIN file version is not supported by this executable. Please re-run this command with an executable that supports this version (dxf.bin file version: {})",
                object.version,
            );
        }
    }

    /// Write this geometry to a DXF file.
    pub fn to_dxf<W: std::io::Write>(&self, writer: &mut W) -> anyhow::Result<()> {
        write!(
            writer,
            "  0\r\nSECTION\r\n  2\r\nHEADER\r\n  9\r\n$EXTMIN\r\n 10\r\n{}\r\n 20\r\n{}\r\n  9\r\n$EXTMAX\r\n 10\r\n{}\r\n 20\r\n{}\r\n  0\r\nENDSEC\r\n  0\r\nSECTION\r\n  2\r\nENTITIES\r\n  0\r\n",
            self.bounds.xmin, self.bounds.ymin, self.bounds.xmax, self.bounds.ymax
        )?;

        for geom in &self.data {
            match geom {
                Geometry::Points(points) => {
                    for (point, class) in points.points.iter().zip(&points.classification) {
                        let layer = class.to_layer();

                        write!(
                            writer,
                            "POINT\r\n  8\r\n{layer}\r\n 10\r\n{}\r\n 20\r\n{}\r\n 50\r\n0\r\n  0\r\n",
                            point.x, point.y
                        )?;
                    }
                }
                Geometry::Polylines2(polylines) => {
                    for (polyline, class) in polylines.iter() {
                        let layer = class.to_layer();
                        write!(writer, "POLYLINE\r\n 66\r\n1\r\n  8\r\n{layer}\r\n  0\r\n")?;

                        for p in polyline {
                            write!(
                                writer,
                                "VERTEX\r\n  8\r\n{layer}\r\n 10\r\n{}\r\n 20\r\n{}\r\n  0\r\n",
                                p.x, p.y,
                            )?;
                        }
                        write!(writer, "SEQEND\r\n  0\r\n")?;
                    }
                }
                Geometry::Polylines3(polylines) => {
                    for (polyline, (class, height)) in polylines.iter() {
                        let layer = class.to_layer();

                        write!(
                            writer,
                            "POLYLINE\r\n 66\r\n1\r\n  8\r\n{layer}\r\n 38\r\n{height}\r\n  0\r\n"
                        )?;

                        for p in polyline {
                            write!(
                                writer,
                                "VERTEX\r\n  8\r\n{}\r\n 10\r\n{}\r\n 20\r\n{}\r\n 30\r\n{}\r\n  0\r\n",
                                layer, p.x, p.y, height
                            )?;
                        }
                        write!(writer, "SEQEND\r\n  0\r\n")?;
                    }
                }
            }
        }

        writer.write_all("ENDSEC\r\n  0\r\nEOF\r\n".as_bytes())?;
        Ok(())
    }
}

/// Classification used for contour generation
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum Classification {
    /// Used in first contour generation step
    ContourSimple,

    /// Used in second contour generation step (smoothjoin)
    Contour,
    ContourIndex,
    ContourIntermed,
    ContourIndexIntermed,

    Depression,
    DepressionIndex,
    DepressionIntermed,
    DepressionIndexIntermed,

    /// Use for formlines (generated in render)
    Formline,
    FormlineDepression,

    /// Used in dotknoll detections
    Dotknoll,
    Udepression,
    UglyDotknoll,
    UglyUdepression,

    /// Comes from knolldetector
    Knoll1010,

    /// Used for cliff generations
    Cliff2,
    Cliff3,
    Cliff4,

    /// The tick drawn inside a depression contour so it reads as a depression rather
    /// than a knoll. ISOM 2017-2 makes it part of symbol 101 ("a depression has to have
    /// at least one slope line"), not a symbol of its own, so it carries contour weight
    /// and maps to 101 downstream. Generated in merge, alongside the ring it belongs to.
    SlopeLine,
    SmallDepression,
}

impl Classification {
    /// Get the layer name for this classification.
    pub fn to_layer(&self) -> &str {
        match self {
            Self::ContourSimple => "cont",

            Self::Contour => "contour",
            Self::ContourIndex => "contour_index",
            Self::ContourIntermed => "contour_intermed",
            Self::ContourIndexIntermed => "contour_index_intermed",

            Self::Depression => "depression",
            Self::DepressionIndex => "depression_index",
            Self::DepressionIntermed => "depression_intermed",
            Self::DepressionIndexIntermed => "depression_index_intermed",

            Self::Formline => "formline",
            Self::FormlineDepression => "formline_depression",

            Self::Dotknoll => "dotknoll",
            Self::Udepression => "udepression",
            Self::UglyDotknoll => "uglydotknoll",
            Self::UglyUdepression => "uglyudepression",

            Self::Knoll1010 => "1010",

            Self::Cliff2 => "cliff2",
            Self::Cliff3 => "cliff3",
            Self::Cliff4 => "cliff4",

            Self::SlopeLine => "slope_line",
            Self::SmallDepression => "small_depression",
        }
    }

    pub fn is_contour(&self) -> bool {
        matches!(
            self,
            Self::Contour | Self::ContourIndex | Self::ContourIntermed | Self::ContourIndexIntermed
        )
    }

    pub fn is_depression(&self) -> bool {
        matches!(
            self,
            Self::Depression
                | Self::DepressionIndex
                | Self::DepressionIntermed
                | Self::DepressionIndexIntermed
        )
    }

    pub fn is_index(&self) -> bool {
        matches!(
            self,
            Self::ContourIndex
                | Self::ContourIndexIntermed
                | Self::DepressionIndex
                | Self::DepressionIndexIntermed
        )
    }

    pub fn is_intermed(&self) -> bool {
        matches!(
            self,
            Self::ContourIntermed
                | Self::ContourIndexIntermed
                | Self::DepressionIntermed
                | Self::DepressionIndexIntermed
        )
    }
}

#[cfg(test)]
mod tests {
    use super::{Point2, Polylines};

    #[test]
    fn test_classification_size_is_single_byte() {
        assert_eq!(
            std::mem::size_of::<super::Classification>(),
            1,
            "Classification should be a single byte"
        );
    }

    #[test]
    fn flat_polylines_preserve_the_binary_dxf_wire_layout() {
        #[derive(serde::Serialize)]
        struct LegacyPolylines {
            polylines: Vec<Vec<Point2>>,
            classification: Vec<u8>,
        }

        let source = vec![
            Vec::new(),
            vec![Point2::new(1.0, 2.0), Point2::new(3.0, 4.0)],
            Vec::new(),
        ];
        let classes = vec![7, 8, 9];
        let legacy = LegacyPolylines {
            polylines: source.clone(),
            classification: classes.clone(),
        };
        let mut flat = Polylines::with_capacity(source.len());
        for (line, class) in source.into_iter().zip(classes) {
            flat.push(line, class);
        }

        let mut old_bytes = Vec::new();
        crate::util::write_object(&mut old_bytes, &legacy).unwrap();
        let mut new_bytes = Vec::new();
        crate::util::write_object(&mut new_bytes, &flat).unwrap();
        assert_eq!(new_bytes, old_bytes);

        let restored: Polylines<Point2, u8> =
            crate::util::read_object(std::io::Cursor::new(old_bytes)).unwrap();
        let lines: Vec<_> = restored
            .iter()
            .map(|(line, class)| (line.len(), *class))
            .collect();
        assert_eq!(lines, [(0, 7), (2, 8), (0, 9)]);
    }

    #[test]
    fn popping_a_flat_polyline_removes_only_its_vertices_and_class() {
        let mut lines = Polylines::new();
        lines.push(vec![Point2::new(1.0, 2.0)], 7);
        lines.push(vec![Point2::new(3.0, 4.0), Point2::new(5.0, 6.0)], 8);
        lines.pop();

        assert_eq!(
            lines
                .iter()
                .map(|(line, class)| (line.len(), *class))
                .collect::<Vec<_>>(),
            [(1, 7)]
        );
    }

    #[test]
    fn retaining_flat_polylines_keeps_empty_lines_and_compacts_points() {
        let mut lines = Polylines::new();
        lines.push(Vec::<Point2>::new(), 7);
        lines.push(vec![Point2::new(1.0, 2.0)], 8);
        lines.push(Vec::<Point2>::new(), 9);
        lines.push(vec![Point2::new(3.0, 4.0)], 10);

        let retained = lines.retain_lines(|class| *class != 8);
        assert_eq!(
            retained
                .iter()
                .map(|(line, class)| (line.len(), *class))
                .collect::<Vec<_>>(),
            [(0, 7), (0, 9), (1, 10)]
        );
        assert_eq!(retained.polylines.points, [Point2::new(3.0, 4.0)]);
    }
}
