/// Trait defining how to read and write a value from a byte stream.
pub trait FromToBytes: Sized {
    /// Read a value from a byte stream.
    fn from_bytes<R: std::io::Read>(reader: &mut R) -> std::io::Result<Self>;

    /// Write a value to a byte stream.
    fn to_bytes<W: std::io::Write>(&self, writer: &mut W) -> std::io::Result<()>;

    /// Read `len` values. Types with a packed native representation override this.
    fn read_vec<R: std::io::Read>(reader: &mut R, len: usize) -> std::io::Result<Vec<Self>> {
        let mut data = Vec::new();
        data.try_reserve_exact(len).map_err(std::io::Error::other)?;
        for _ in 0..len {
            data.push(Self::from_bytes(reader)?);
        }
        Ok(data)
    }

    /// Write a packed sequence of values.
    fn write_slice<W: std::io::Write>(values: &[Self], writer: &mut W) -> std::io::Result<()> {
        for value in values {
            value.to_bytes(writer)?;
        }
        Ok(())
    }
}

impl FromToBytes for f64 {
    fn from_bytes<R: std::io::Read>(reader: &mut R) -> std::io::Result<Self> {
        let mut buff = [0; 8];
        reader.read_exact(&mut buff)?;
        Ok(f64::from_ne_bytes(buff))
    }

    fn to_bytes<W: std::io::Write>(&self, writer: &mut W) -> std::io::Result<()> {
        writer.write_all(&self.to_ne_bytes())
    }

    fn read_vec<R: std::io::Read>(reader: &mut R, len: usize) -> std::io::Result<Vec<Self>> {
        let mut data = Vec::new();
        data.try_reserve_exact(len).map_err(std::io::Error::other)?;
        data.resize(len, 0.0);
        reader.read_exact(bytemuck::cast_slice_mut(&mut data))?;
        Ok(data)
    }

    fn write_slice<W: std::io::Write>(values: &[Self], writer: &mut W) -> std::io::Result<()> {
        writer.write_all(bytemuck::cast_slice(values))
    }
}

impl FromToBytes for usize {
    fn from_bytes<R: std::io::Read>(reader: &mut R) -> std::io::Result<Self> {
        let mut buff = [0; usize::BITS as usize / 8];
        reader.read_exact(&mut buff)?;
        Ok(usize::from_ne_bytes(buff))
    }
    fn to_bytes<W: std::io::Write>(&self, writer: &mut W) -> std::io::Result<()> {
        writer.write_all(&self.to_ne_bytes())
    }
}

impl FromToBytes for u64 {
    fn from_bytes<R: std::io::Read>(reader: &mut R) -> std::io::Result<Self> {
        let mut buff = [0; 8];
        reader.read_exact(&mut buff)?;
        Ok(u64::from_ne_bytes(buff))
    }
    fn to_bytes<W: std::io::Write>(&self, writer: &mut W) -> std::io::Result<()> {
        writer.write_all(&self.to_ne_bytes())
    }
}

#[cfg(test)]
mod test {
    use super::*;

    #[test]
    fn test_u64() {
        let mut buff = Vec::new();
        42u64.to_bytes(&mut buff).unwrap();
        assert_eq!(u64::from_bytes(&mut buff.as_slice()).unwrap(), 42);
    }

    #[test]
    fn test_f64() {
        let mut buff = Vec::new();
        42.0f64.to_bytes(&mut buff).unwrap();
        assert_eq!(f64::from_bytes(&mut buff.as_slice()).unwrap(), 42.0);
    }

    #[test]
    fn f64_slices_match_reading_one_value_at_a_time() {
        let values = [0.0, -3.5, f64::NAN, 1.25e-8, f64::MIN, f64::MAX];
        let mut packed = Vec::new();
        f64::write_slice(&values, &mut packed).unwrap();
        let mut one_by_one = Vec::new();
        for value in values {
            value.to_bytes(&mut one_by_one).unwrap();
        }
        assert_eq!(packed, one_by_one);
        let restored = f64::read_vec(&mut packed.as_slice(), values.len()).unwrap();
        for (actual, expected) in restored.iter().zip(values) {
            assert_eq!(actual.to_bits(), expected.to_bits());
        }
    }

    #[test]
    fn test_usize() {
        let mut buff = Vec::new();
        42usize.to_bytes(&mut buff).unwrap();
        assert_eq!(usize::from_bytes(&mut buff.as_slice()).unwrap(), 42);
    }
}
