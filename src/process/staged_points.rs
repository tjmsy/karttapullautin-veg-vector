use std::io::{self, Seek, Write};
use std::path::Path;
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering::Relaxed},
};

use crate::io::xyz::{PointRecords, XyzInternalWriter, XyzRecord};

pub(super) struct PointBudget {
    limit: usize,
    used: AtomicUsize,
    peak: AtomicUsize,
}

#[derive(Debug, PartialEq, Eq)]
pub(super) enum SpillReason {
    Budget {
        requested: usize,
        used: usize,
        limit: usize,
    },
    Allocation {
        requested: usize,
    },
}

impl SpillReason {
    pub(super) fn log(&self, input: &Path) {
        match *self {
            Self::Budget {
                requested,
                used,
                limit,
            } => log::warn!(
                "[point handoff] spilling input={} reason=budget_exhausted requested_bytes={requested} used_bytes={used} limit_bytes={limit}",
                input.display()
            ),
            Self::Allocation { requested } => log::warn!(
                "[point handoff] spilling input={} reason=allocation_failed requested_bytes={requested}",
                input.display()
            ),
        }
    }
}

impl PointBudget {
    pub(super) fn new(limit: usize) -> Self {
        Self {
            limit,
            used: AtomicUsize::new(0),
            peak: AtomicUsize::new(0),
        }
    }

    fn claim(&self, bytes: usize) -> Result<(), SpillReason> {
        let previous = self
            .used
            .fetch_update(Relaxed, Relaxed, |used| {
                used.checked_add(bytes).filter(|total| *total <= self.limit)
            })
            .map_err(|used| SpillReason::Budget {
                requested: bytes,
                used,
                limit: self.limit,
            })?;
        let reserved = previous + bytes;
        if reserved > self.peak.load(Relaxed) {
            self.peak.fetch_max(reserved, Relaxed);
        }
        Ok(())
    }

    pub(super) fn peak_reserved_bytes(&self) -> usize {
        self.peak.load(Relaxed)
    }
}

pub(super) struct StagedPoints {
    chunks: Vec<Vec<XyzRecord>>,
    budget: Arc<PointBudget>,
    charged: usize,
}

impl StagedPoints {
    fn new(budget: Arc<PointBudget>) -> Self {
        Self {
            chunks: Vec::new(),
            budget,
            charged: 0,
        }
    }

    pub(super) fn records(&self) -> PointRecords<'_> {
        PointRecords::Chunks(&self.chunks)
    }

    fn append(&mut self, records: &[XyzRecord]) -> Result<(), SpillReason> {
        if records.is_empty() {
            return Ok(());
        }
        let bytes = std::mem::size_of_val(records);
        // Keep chunks separate so growing a cloud never copies previous records.
        self.budget.claim(bytes)?;
        let mut chunk = Vec::<XyzRecord>::new();
        if chunk.try_reserve_exact(records.len()).is_err() {
            self.budget.used.fetch_sub(bytes, Relaxed);
            return Err(SpillReason::Allocation { requested: bytes });
        }
        let actual = chunk.capacity() * size_of::<XyzRecord>();
        if actual > bytes
            && let Err(reason) = self.budget.claim(actual - bytes)
        {
            drop(chunk);
            self.budget.used.fetch_sub(bytes, Relaxed);
            return Err(reason);
        }
        self.charged += actual;
        chunk.extend_from_slice(records);
        self.chunks.push(chunk);
        Ok(())
    }
}

impl Drop for StagedPoints {
    fn drop(&mut self) {
        drop(std::mem::take(&mut self.chunks));
        self.budget.used.fetch_sub(self.charged, Relaxed);
    }
}

pub(super) enum PointStage<W: Write + Seek> {
    Memory(StagedPoints),
    File(XyzInternalWriter<W>),
}

impl<W: Write + Seek> PointStage<W> {
    pub(super) fn new(
        budget: Option<&Arc<PointBudget>>,
        open: impl FnOnce() -> io::Result<W>,
    ) -> io::Result<Self> {
        match budget {
            Some(budget) => Ok(Self::Memory(StagedPoints::new(budget.clone()))),
            None => Ok(Self::File(XyzInternalWriter::new(open()?))),
        }
    }

    pub(super) fn append(
        &mut self,
        records: &[XyzRecord],
        input: &Path,
        open: impl FnOnce() -> io::Result<W>,
    ) -> io::Result<()> {
        match self {
            Self::File(writer) => writer.write_records(records),
            Self::Memory(points) => {
                if let Err(reason) = points.append(records) {
                    // Report the cause even if opening or writing the file fails.
                    reason.log(input);
                    let mut writer = XyzInternalWriter::new(open()?);
                    for chunk in &points.chunks {
                        writer.write_records(chunk)?;
                    }
                    writer.write_records(records)?;
                    *self = Self::File(writer);
                }
                Ok(())
            }
        }
    }

    pub(super) fn finish(self) -> io::Result<Option<StagedPoints>> {
        match self {
            Self::Memory(points) if !points.chunks.is_empty() => Ok(Some(points)),
            Self::Memory(_) => Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "staged cloud is empty",
            )),
            Self::File(mut writer) => {
                writer.finish()?;
                Ok(None)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::io::xyz::XyzInternalReader;
    use std::io::Cursor;

    #[test]
    fn a_cloud_keeps_its_budget_after_handoff_and_spilling_preserves_order() {
        let bytes = size_of::<XyzRecord>();
        let budget = Arc::new(PointBudget::new(6 * bytes));
        let open = || Ok(Cursor::new(Vec::new()));
        let input = Path::new("test.las");
        let points: Vec<_> = (0..7)
            .map(|i| XyzRecord {
                x: i as f64,
                ..Default::default()
            })
            .collect();
        let mut first = PointStage::new(Some(&budget), open).unwrap();
        first.append(&points[..3], input, open).unwrap();
        let cloud = first.finish().unwrap().unwrap();
        assert!(cloud.records().iter().eq(points[..3].iter()));
        assert_eq!(budget.used.load(Relaxed), 3 * bytes);

        let mut second = PointStage::new(Some(&budget), open).unwrap();
        second.append(&points[3..5], input, open).unwrap();
        let PointStage::Memory(staged) = &mut second else {
            panic!("second cloud should still be in memory");
        };
        assert_eq!(
            staged.append(&points[5..]),
            Err(SpillReason::Budget {
                requested: 2 * bytes,
                used: 5 * bytes,
                limit: 6 * bytes,
            })
        );
        second.append(&points[5..], input, open).unwrap();
        assert_eq!(budget.used.load(Relaxed), 3 * bytes);
        second.append(&[], input, open).unwrap();
        let PointStage::File(mut writer) = second else {
            panic!("second cloud exceeded the available budget");
        };
        let data = writer.finish().unwrap().into_inner();
        let mut reader = XyzInternalReader::new(Cursor::new(data)).unwrap();
        assert_eq!(reader.next_chunk().unwrap(), Some(&points[3..]));
        assert!(reader.next_chunk().unwrap().is_none());
        drop(cloud);
        assert_eq!(budget.used.load(Relaxed), 0);
        assert_eq!(budget.peak_reserved_bytes(), 5 * bytes);
    }
}
