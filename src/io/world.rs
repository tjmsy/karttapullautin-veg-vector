use std::io::Write;
use std::path::Path;

use super::fs::FileSystem;

const WORLD_FILE_VALUES: &str = "world file must contain six finite values";

/// Six world-file coefficients: pixel size, rotation, and the top-left corner.
pub fn parse_world_file(text: &str) -> Result<[f64; 6], &'static str> {
    let mut values = [0.0; 6];
    let mut count = 0;
    for token in text.split_whitespace() {
        if count == 6 {
            return Err(WORLD_FILE_VALUES);
        }
        let value = token.parse::<f64>().map_err(|_| WORLD_FILE_VALUES)?;
        if !value.is_finite() {
            return Err(WORLD_FILE_VALUES);
        }
        values[count] = value;
        count += 1;
    }
    if count != 6 {
        return Err(WORLD_FILE_VALUES);
    }
    Ok(values)
}

/// Origin of a 1 m, north-up world file. Vegetation rasters and `water.txt` share this corner.
pub fn one_metre_origin(values: [f64; 6]) -> Result<(f64, f64), &'static str> {
    if values[1] != 0.0 || values[2] != 0.0 {
        return Err("rotated pixels are not supported");
    }
    if values[0] != 1.0 || values[3] != -1.0 {
        return Err("pixels must be 1 m, north up");
    }
    Ok((values[4], values[5]))
}

/// Writes a 1 m north-up world file. The pixel size stays the literal `1.0`: formatting `1.0f64` prints `1`.
pub fn write_metre_world_file(
    fs: &impl FileSystem,
    path: impl AsRef<Path>,
    origin_x: f64,
    origin_y: f64,
) -> std::io::Result<()> {
    let mut writer = fs.create(path.as_ref())?;
    write!(
        writer,
        "1.0\r\n0.0\r\n0.0\r\n-1.0\r\n{origin_x}\r\n{origin_y}\r\n"
    )?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::io::fs::memory::MemoryFileSystem;

    #[test]
    fn metre_world_file_keeps_the_literal_pixel_size() {
        let fs = MemoryFileSystem::new();
        write_metre_world_file(&fs, "vegetation.pgw", 10.5, 20.0).unwrap();
        let text = fs.read_to_string("vegetation.pgw").unwrap();
        assert_eq!(text, "1.0\r\n0.0\r\n0.0\r\n-1.0\r\n10.5\r\n20\r\n");
        assert_eq!(
            one_metre_origin(parse_world_file(&text).unwrap()).unwrap(),
            (10.5, 20.0)
        );
    }

    #[test]
    fn world_file_rejects_short_rotated_and_non_finite_values() {
        assert!(parse_world_file("1 0 0 -1 10").is_err());
        assert!(parse_world_file("1 0 0 -1 10 20 extra").is_err());
        assert!(parse_world_file("1 0 0 -1 NaN 20").is_err());
        let values = parse_world_file("1 0.1 0 -1 10 20").unwrap();
        assert!(one_metre_origin(values).is_err());
        let values = parse_world_file("2 0 0 -2 10 20").unwrap();
        assert!(one_metre_origin(values).is_err());
    }
}
