use anyhow::{Context, Result, ensure};

use crate::config::Config;

#[derive(Clone, Copy, Debug)]
pub(crate) struct RasterSize {
    pub width: usize,
    pub height: usize,
}

impl RasterSize {
    pub fn from_dimensions(width: f64, height: f64) -> Result<Self> {
        ensure!(
            width.is_finite()
                && height.is_finite()
                && width >= 0.0
                && height >= 0.0
                && width < usize::MAX as f64
                && height < usize::MAX as f64,
            "unsupported raster dimensions {width} x {height}"
        );
        Ok(Self {
            width: width as usize,
            height: height as usize,
        })
    }

    pub fn estimate(self, bytes_per_cell: u64) -> Result<(u64, u64)> {
        let cells = (self.width as u64)
            .checked_mul(self.height as u64)
            .with_context(|| {
                format!(
                    "raster cell count overflow ({} x {})",
                    self.width, self.height
                )
            })?;
        let bytes = cells.checked_mul(bytes_per_cell).with_context(|| {
            format!("raster byte count overflow ({} x {}, {cells} cells, {bytes_per_cell} bytes per cell)", self.width, self.height)
        })?;
        Ok((cells, bytes))
    }

    pub fn validate(self, config: &Config, stage: &str, bytes_per_cell: u64) -> Result<u64> {
        let (cells, bytes) = self
            .estimate(bytes_per_cell)
            .with_context(|| format!("{stage} size estimate"))?;
        ensure!(
            self.width <= config.raster_max_dimension
                && self.height <= config.raster_max_dimension
                && bytes <= config.raster_max_bytes
                && usize::try_from(bytes).is_ok(),
            "{stage} raster {} x {} ({cells} cells, {bytes} estimated bytes) exceeds limits of {} per axis and {} bytes",
            self.width,
            self.height,
            config.raster_max_dimension,
            config.raster_max_bytes
        );
        Ok(bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::RasterSize;

    #[test]
    fn estimates_reject_overflow_and_non_finite_dimensions() {
        assert!(
            RasterSize {
                width: usize::MAX,
                height: usize::MAX
            }
            .estimate(12)
            .is_err()
        );
        assert!(RasterSize::from_dimensions(f64::INFINITY, 1.0).is_err());
        assert!(RasterSize::from_dimensions(1.0, -1.0).is_err());
    }
}
