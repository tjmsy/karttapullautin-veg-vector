use crate::io::bytes::FromToBytes;

/// Vector for storing 2-dimensional grid-like data in a contigous memory block, removes one layer of indirection.
#[derive(Debug, Clone, PartialEq)]
pub struct Vec2D<T> {
    data: Box<[T]>, // the size is fixed, so we can use a Box slice instead of Vec
    w: usize,
    h: usize,
}

impl<T> Vec2D<T> {
    pub fn new(w: usize, h: usize, default: T) -> Vec2D<T>
    where
        T: Clone,
    {
        Self::try_new(w, h, default).expect("could not allocate Vec2D")
    }

    pub fn try_new(w: usize, h: usize, default: T) -> std::io::Result<Vec2D<T>>
    where
        T: Clone,
    {
        let len = w.checked_mul(h).ok_or_else(|| {
            std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "Vec2D dimensions overflow",
            )
        })?;
        let mut data = Vec::new();
        data.try_reserve_exact(len).map_err(std::io::Error::other)?;
        data.resize(len, default);
        Ok(Vec2D {
            data: data.into(),
            w,
            h,
        })
    }

    pub fn width(&self) -> usize {
        self.w
    }
    pub fn height(&self) -> usize {
        self.h
    }

    pub fn iter_mut(&mut self) -> impl Iterator<Item = (usize, usize, &mut T)> + '_ {
        let h = self.h;
        self.data.iter_mut().enumerate().map(move |(i, v)| {
            let x = i / h;
            let y = i % h;
            (x, y, v)
        })
    }
}

impl<T: Copy> Vec2D<T> {
    pub fn iter(&self) -> impl Iterator<Item = (usize, usize, T)> + '_ {
        self.data.iter().enumerate().map(move |(i, v)| {
            let x = i / self.h;
            let y = i % self.h;
            (x, y, *v)
        })
    }
}

impl Vec2D<f64> {
    pub fn is_any_nan(&self) -> bool {
        self.data.iter().any(|x| x.is_nan())
    }
}

impl<T> std::ops::Index<(usize, usize)> for Vec2D<T> {
    type Output = T;

    /// Index is (x,y)
    fn index(&self, index: (usize, usize)) -> &T {
        if index.0 >= self.w || index.1 >= self.h {
            panic!(
                "index out of bounds: the len is ({}, {}) but the index is ({}, {})",
                self.w, self.h, index.0, index.1
            );
        }
        // SAFETY: the index is checked to be within bounds
        unsafe { self.data.get_unchecked(index.0 * self.h + index.1) }
    }
}

impl<T> std::ops::IndexMut<(usize, usize)> for Vec2D<T> {
    /// Index is (x,y)
    fn index_mut(&mut self, index: (usize, usize)) -> &mut T {
        if index.0 >= self.w || index.1 >= self.h {
            panic!(
                "index out of bounds: the len is ({}, {}) but the index is ({}, {})",
                self.w, self.h, index.0, index.1
            );
        }
        // SAFETY: the index is checked to be within bounds
        unsafe { self.data.get_unchecked_mut(index.0 * self.h + index.1) }
    }
}

impl<T: FromToBytes> Vec2D<T> {
    /// Read a grid whose width and height were already consumed from `reader`.
    pub(crate) fn from_counted_bytes<R: std::io::Read>(
        reader: &mut R,
        w: usize,
        h: usize,
    ) -> std::io::Result<Self> {
        let len = w.checked_mul(h).ok_or_else(|| {
            std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "Vec2D dimensions overflow the platform size",
            )
        })?;
        Ok(Vec2D {
            data: T::read_vec(reader, len)?.into(),
            w,
            h,
        })
    }
}

/// Implement the FromToBytes trait for Vec2D<T> where T implements FromToBytes.
impl<T: FromToBytes> FromToBytes for Vec2D<T> {
    fn from_bytes<R: std::io::Read>(reader: &mut R) -> std::io::Result<Self> {
        let w = usize::from_bytes(reader)?;
        let h = usize::from_bytes(reader)?;
        Self::from_counted_bytes(reader, w, h)
    }

    fn to_bytes<W: std::io::Write>(&self, writer: &mut W) -> std::io::Result<()> {
        self.w.to_bytes(writer)?;
        self.h.to_bytes(writer)?;
        T::write_slice(&self.data, writer)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_new() {
        let vec2d: Vec2D<i32> = Vec2D::new(3, 2, 0);
        assert_eq!(vec2d.w, 3);
        assert_eq!(vec2d.h, 2);
        assert_eq!(vec2d.data, vec![0; 6].into());
    }

    #[test]
    fn deserialization_rejects_dimensions_whose_product_overflows() {
        let mut bytes = Vec::new();
        usize::MAX.to_bytes(&mut bytes).unwrap();
        2usize.to_bytes(&mut bytes).unwrap();
        let error = Vec2D::<f64>::from_bytes(&mut bytes.as_slice()).unwrap_err();
        assert_eq!(error.kind(), std::io::ErrorKind::InvalidData);
    }

    #[test]
    fn constructor_rejects_dimensions_whose_product_overflows() {
        assert!(std::panic::catch_unwind(|| Vec2D::<u8>::new(usize::MAX, 2, 0)).is_err());
        assert!(Vec2D::<u8>::try_new(usize::MAX, 2, 0).is_err());
    }

    #[test]
    fn test_index() {
        let vec2d: Vec2D<i32> = Vec2D::new(3, 2, 1);
        assert_eq!(vec2d[(0, 0)], 1);
        assert_eq!(vec2d[(2, 1)], 1);
    }

    #[test]
    fn test_index_skewed_0() {
        let vec2d: Vec2D<i32> = Vec2D::new(10, 2, 1);
        assert_eq!(vec2d[(9, 0)], 1);
        assert_eq!(vec2d[(9, 1)], 1);
    }

    #[test]
    fn test_index_skewed_1() {
        let vec2d: Vec2D<i32> = Vec2D::new(3, 10, 1);
        assert_eq!(vec2d[(0, 9)], 1);
        assert_eq!(vec2d[(2, 9)], 1);
    }

    #[test]
    #[should_panic(expected = "index out of bounds: the len is (3, 2) but the index is (3, 0)")]
    fn test_index_out_of_bounds_0() {
        let vec2d: Vec2D<i32> = Vec2D::new(3, 2, 1);
        let _ = vec2d[(3, 0)];
    }
    #[test]
    #[should_panic(expected = "index out of bounds: the len is (3, 2) but the index is (0, 2)")]
    fn test_index_out_of_bounds_1() {
        let vec2d: Vec2D<i32> = Vec2D::new(3, 2, 1);
        let _ = vec2d[(0, 2)];
    }

    #[test]
    fn test_index_mut() {
        let mut vec2d: Vec2D<i32> = Vec2D::new(3, 2, 1);
        vec2d[(1, 1)] = 5;
        assert_eq!(vec2d[(1, 1)], 5);
    }

    #[test]
    fn test_index_mut_skewed_0() {
        let mut vec2d: Vec2D<i32> = Vec2D::new(10, 2, 1);
        vec2d[(9, 1)] = 5;
        assert_eq!(vec2d[(9, 1)], 5);
    }

    #[test]
    fn test_index_mut_skewed_1() {
        let mut vec2d: Vec2D<i32> = Vec2D::new(3, 10, 1);
        vec2d[(2, 9)] = 5;
        assert_eq!(vec2d[(2, 9)], 5);
    }

    #[test]
    #[should_panic(expected = "index out of bounds: the len is (3, 2) but the index is (3, 0)")]
    fn test_index_mut_out_of_bounds_0() {
        let mut vec2d: Vec2D<i32> = Vec2D::new(3, 2, 1);
        vec2d[(3, 0)] = 5;
    }

    #[test]
    #[should_panic(expected = "index out of bounds: the len is (3, 2) but the index is (0, 2)")]
    fn test_index_mut_out_of_bounds_1() {
        let mut vec2d: Vec2D<i32> = Vec2D::new(3, 2, 1);
        vec2d[(0, 2)] = 5;
    }
}
