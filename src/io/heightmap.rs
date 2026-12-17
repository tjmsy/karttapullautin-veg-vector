use std::borrow::Cow;
use std::path::Path;

use crate::vec2d::Vec2D;

use super::{bytes::FromToBytes, fs::FileSystem};

/// Nudge an elevation off an exact contour interval.
///
/// A grid point that lands on a contour can make neighboring contours cross or touch.
/// `tolerance` is how far, in metres, the value moves off that interval.
pub(crate) fn snap_off_contour(elevation: f64, interval: f64, tolerance: f64) -> f64 {
    let level = (elevation / interval + 0.5).floor() * interval;
    if (elevation - level).abs() < tolerance {
        if elevation - level < 0.0 {
            level - tolerance
        } else {
            level + tolerance
        }
    } else {
        elevation
    }
}

/// Origin, scale and size of a heightmap, without its elevation grid.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HeightMapLayout {
    pub xoffset: f64,
    pub yoffset: f64,
    pub scale: f64,
    pub width: usize,
    pub height: usize,
}

/// Simple container of a rectangular heightmap
#[derive(Debug, Clone, PartialEq)]
pub struct HeightMap {
    /// Offset to add to the x-component to get the cell coordinate.
    pub xoffset: f64,
    /// Offset to add to the y-component to get the cell coordinate.
    pub yoffset: f64,
    /// Scale to apply to get the cell coordinate.
    pub scale: f64,

    /// The actual grid data
    pub grid: Vec2D<f64>,
}

impl HeightMap {
    pub fn minx(&self) -> f64 {
        self.xoffset
    }
    pub fn miny(&self) -> f64 {
        self.yoffset
    }
    /// Get the maximum x-coordinate of the heightmap. This is the coordinate farthest away from zero (eg. the right side of the grid),
    /// which actually does not lie in a cell in the grid, but rather at the edge of the last cell.
    pub fn maxx(&self) -> f64 {
        self.xoffset + self.scale * self.grid.width() as f64
    }

    /// Get the maximum y-coordinate of the heightmap. This is the coordinate farthest away from zero (eg. the top side of the grid),
    /// which actually does not lie in a cell in the grid, but rather at the edge of the last cell.
    pub fn maxy(&self) -> f64 {
        self.yoffset + self.scale * self.grid.height() as f64
    }

    /// Use the grid the caller already holds, or read `path` when it does not.
    pub fn supplied_or_file<'a>(
        supplied: Option<&'a Self>,
        fs: &impl FileSystem,
        path: impl AsRef<Path>,
    ) -> std::io::Result<Cow<'a, Self>> {
        match supplied {
            Some(heightmap) => Ok(Cow::Borrowed(heightmap)),
            None => Ok(Cow::Owned(Self::from_file(fs, path)?)),
        }
    }

    /// Elevation of the cell that contains a world coordinate.
    ///
    /// The index is truncated, which is how a point is matched to the cell it falls in.
    pub fn cell_elevation(&self, x: f64, y: f64) -> f64 {
        let (column, row) = self.cell_index(x, y);
        self.grid[(column, row)]
    }

    /// Bilinear elevation at a world coordinate.
    ///
    /// Past the last column or row, the missing neighbor repeats the edge elevation.
    pub fn interpolate(&self, x: f64, y: f64) -> f64 {
        let (column, row) = self.cell_index(x, y);
        let a = self.grid[(column, row)];
        let (b, c, d) = if column < self.grid.width() - 1 && row < self.grid.height() - 1 {
            (
                self.grid[(column + 1, row)],
                self.grid[(column, row + 1)],
                self.grid[(column + 1, row + 1)],
            )
        } else if column < self.grid.width() - 1 {
            (self.grid[(column + 1, row)], a, a)
        } else if row < self.grid.height() - 1 {
            (a, self.grid[(column, row + 1)], a)
        } else {
            (a, a, a)
        };
        let dist_x = (x - self.xoffset) / self.scale - column as f64;
        let dist_y = (y - self.yoffset) / self.scale - row as f64;
        let ab = a * (1.0 - dist_x) + b * dist_x;
        let cd = c * (1.0 - dist_x) + d * dist_x;
        ab * (1.0 - dist_y) + cd * dist_y
    }

    fn cell_index(&self, x: f64, y: f64) -> (usize, usize) {
        (
            ((x - self.xoffset) / self.scale) as usize,
            ((y - self.yoffset) / self.scale) as usize,
        )
    }

    pub fn iter(&self) -> impl Iterator<Item = (f64, f64, f64)> + '_ {
        self.grid.iter().map(|(x, y, v)| {
            (
                self.xoffset + self.scale * x as f64,
                self.yoffset + self.scale * y as f64,
                v,
            )
        })
    }
}

impl HeightMap {
    /// Read the origin, scale and dimensions, leaving the elevation grid unread.
    pub fn read_layout<R: std::io::Read>(reader: &mut R) -> std::io::Result<HeightMapLayout> {
        Ok(HeightMapLayout {
            xoffset: f64::from_bytes(reader)?,
            yoffset: f64::from_bytes(reader)?,
            scale: f64::from_bytes(reader)?,
            width: usize::from_bytes(reader)?,
            height: usize::from_bytes(reader)?,
        })
    }

    /// Read elevations after the layout has already been read and checked.
    pub(crate) fn read_grid<R: std::io::Read>(
        reader: &mut R,
        layout: HeightMapLayout,
    ) -> std::io::Result<Self> {
        Ok(Self {
            xoffset: layout.xoffset,
            yoffset: layout.yoffset,
            scale: layout.scale,
            grid: Vec2D::from_counted_bytes(reader, layout.width, layout.height)?,
        })
    }

    /// Helper for easily reading a HeightMap from a file
    pub fn from_file<P: AsRef<std::path::Path>>(
        fs: &impl FileSystem,
        path: P,
    ) -> std::io::Result<Self> {
        let mut reader = fs.open(path)?;
        Self::from_bytes(&mut reader)
    }

    /// Helper for easily writing a HeightMap to a file
    pub fn to_file<P: AsRef<std::path::Path>>(
        &self,
        fs: &impl FileSystem,
        path: P,
    ) -> std::io::Result<()> {
        let mut file = fs.create(path)?;
        self.to_bytes(&mut file)
    }
}

impl FromToBytes for HeightMap {
    fn from_bytes<R: std::io::Read>(reader: &mut R) -> std::io::Result<Self> {
        let layout = Self::read_layout(reader)?;
        Self::read_grid(reader, layout)
    }

    fn to_bytes<W: std::io::Write>(&self, writer: &mut W) -> std::io::Result<()> {
        self.xoffset.to_bytes(writer)?;
        self.yoffset.to_bytes(writer)?;
        self.scale.to_bytes(writer)?;
        self.grid.to_bytes(writer)
    }
}

#[cfg(test)]
mod test {
    use super::*;

    #[test]
    fn interpolation_follows_the_cell_and_extends_the_edge() {
        let mut grid = Vec2D::new(2, 2, 0.0);
        grid[(0, 0)] = 0.0;
        grid[(1, 0)] = 10.0;
        grid[(0, 1)] = 20.0;
        grid[(1, 1)] = 30.0;
        let heightmap = HeightMap {
            xoffset: 100.0,
            yoffset: 200.0,
            scale: 2.0,
            grid,
        };
        assert_eq!(heightmap.cell_elevation(100.0, 200.0), 0.0);
        assert_eq!(heightmap.interpolate(101.0, 201.0), 15.0);
        assert_eq!(heightmap.interpolate(103.0, 200.0), 10.0);
    }

    #[test]
    fn snap_moves_an_exact_contour_and_leaves_other_elevations() {
        assert_eq!(
            super::snap_off_contour(2.0, 1.0, 0.02).to_bits(),
            (2.0_f64 + 0.02).to_bits()
        );
        assert_eq!(
            super::snap_off_contour(1.99, 1.0, 0.02).to_bits(),
            (2.0_f64 - 0.02).to_bits()
        );
        assert_eq!(
            super::snap_off_contour(2.5, 1.0, 0.02).to_bits(),
            2.5f64.to_bits()
        );
    }

    #[test]
    fn test_bytes() {
        let mut data = Vec2D::new(2, 2, 0.0);
        data[(0, 0)] = 1.0;
        data[(1, 0)] = 2.0;
        data[(0, 1)] = 3.0;
        data[(1, 1)] = 4.0;

        let heightmap = super::HeightMap {
            xoffset: 3.0,
            yoffset: -5.0,
            scale: 1.5,
            grid: data,
        };

        let mut bytes = Vec::new();
        heightmap.to_bytes(&mut bytes).unwrap();
        let layout = super::HeightMap::read_layout(&mut bytes.as_slice()).unwrap();
        assert_eq!(layout.xoffset, heightmap.xoffset);
        assert_eq!(layout.yoffset, heightmap.yoffset);
        assert_eq!(layout.scale, heightmap.scale);
        assert_eq!(layout.width, heightmap.grid.width());
        assert_eq!(layout.height, heightmap.grid.height());
        let heightmap2 = super::HeightMap::from_bytes(&mut bytes.as_slice()).unwrap();

        assert_eq!(heightmap, heightmap2);
    }
}
