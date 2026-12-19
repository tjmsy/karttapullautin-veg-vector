use crate::io::bytes::FromToBytes;
use std::cell::Cell;
use std::io::{Read, Seek, Write};
use std::time::Duration;

use log::debug;
use web_time::Instant;

/// The magic number that identifies a valid XYZ binary file.
const XYZ_MAGIC: &[u8] = b"XYZB";

#[derive(Clone, Copy, Default)]
pub(crate) struct XyzReadStats {
    pub(crate) bytes: u64,
    pub(crate) elapsed: Duration,
}

thread_local! {
    static XYZ_READ_STATS: Cell<Option<XyzReadStats>> = const { Cell::new(None) };
}

/// Count XYZ record reads on this thread, including any scans of a file that
/// was too large to retain. The previous state is restored even on unwind.
pub(crate) fn profile_xyz_reads<T>(run: impl FnOnce() -> T) -> (T, XyzReadStats) {
    struct Restore(Option<XyzReadStats>);
    impl Drop for Restore {
        fn drop(&mut self) {
            XYZ_READ_STATS.set(self.0);
        }
    }

    let _restore = Restore(XYZ_READ_STATS.replace(Some(XyzReadStats::default())));
    let result = run();
    (result, XYZ_READ_STATS.get().unwrap_or_default())
}

/// A single record of an observed laser data point needed by the algorithms.
#[derive(Debug, Clone, Copy, Default, PartialEq, bytemuck::NoUninit, bytemuck::AnyBitPattern)]
#[repr(C)]
pub struct XyzRecord {
    pub x: f64,
    pub y: f64,
    pub z: f32,
    pub classification: u8,
    pub number_of_returns: u8,
    pub return_number: u8,
    // padding bytes to make the struct exactly 24 bytes long
    pub _padding: u8,
}

#[derive(Clone, Copy)]
pub(crate) enum PointRecords<'a> {
    Slice(&'a [XyzRecord]),
    Chunks(&'a [Vec<XyzRecord>]),
}

impl<'a> PointRecords<'a> {
    pub(crate) fn len(self) -> usize {
        match self {
            Self::Slice(points) => points.len(),
            Self::Chunks(chunks) => chunks.iter().map(Vec::len).sum(),
        }
    }

    pub(crate) fn slices(self) -> impl Iterator<Item = &'a [XyzRecord]> {
        let (slice, chunks) = match self {
            Self::Slice(points) => (Some(points), &[][..]),
            Self::Chunks(chunks) => (None, chunks),
        };
        slice.into_iter().chain(chunks.iter().map(Vec::as_slice))
    }

    pub(crate) fn iter(self) -> impl Iterator<Item = &'a XyzRecord> {
        self.slices().flatten()
    }
}

pub struct XyzInternalWriter<W: Write + Seek> {
    inner: Option<W>,
    records_written: u64,
    // for stats
    start: Option<Instant>,
}

impl<W: Write + Seek> XyzInternalWriter<W> {
    pub fn new(inner: W) -> Self {
        Self {
            inner: Some(inner),
            records_written: 0,
            start: None,
        }
    }

    pub fn write_records(&mut self, records: &[XyzRecord]) -> std::io::Result<()> {
        let inner = self
            .inner
            .as_mut()
            .ok_or_else(|| std::io::Error::other("writer has already been finished"))?;

        if records.is_empty() {
            return Ok(()); // nothing to write
        }

        // write the header (format + length) on the first write
        if self.records_written == 0 {
            self.start = Some(Instant::now());

            inner.write_all(XYZ_MAGIC)?;
            // Write the temporary number of records as all FF
            u64::MAX.to_bytes(inner)?;
        }

        let bytes: &[u8] = bytemuck::cast_slice(records);
        inner.write_all(bytes)?;

        self.records_written += records.len() as u64;
        Ok(())
    }

    pub fn finish(&mut self) -> std::io::Result<W> {
        let mut inner = self
            .inner
            .take()
            .ok_or_else(|| std::io::Error::other("writer has already been finished"))?;

        if self.records_written == 0 {
            inner.seek(std::io::SeekFrom::Start(0))?;
            inner.write_all(XYZ_MAGIC)?;
        } else {
            inner.seek(std::io::SeekFrom::Start(XYZ_MAGIC.len() as u64))?;
        }
        self.records_written.to_bytes(&mut inner)?;
        inner.flush()?;

        // log statistics about the written records
        if let Some(start) = self.start
            && self.records_written > 0
        {
            let elapsed = start.elapsed();
            debug!(
                "Wrote {} records in {:.2?} ({:.2?}/record, {:.3}M records/s, {:.2}MB/s)",
                self.records_written,
                elapsed,
                    elapsed.div_f64(self.records_written as f64),
                    self.records_written as f64 / (1_000_000.0 * elapsed.as_secs_f64()),
                self.records_written as f64 * size_of::<XyzRecord>() as f64
                    / (1024.0 * 1024.0 * elapsed.as_secs_f64()),
            );
        }
        Ok(inner)
    }
}

impl<W: Write + Seek> Drop for XyzInternalWriter<W> {
    fn drop(&mut self) {
        if self.inner.is_some() {
            // Explicit finish reports errors to the caller. Drop must remain
            // safe during unwinding or after a failed disk write.
            if let Err(error) = self.finish() {
                log::warn!("failed to finish XYZ writer during drop: {error}");
            }
        }
    }
}

/// One megabyte of records per read. The buffer lives on the heap so a larger
/// chunk does not sit on the stack.
const READ_CHUNK_RECORDS: usize = (1024 * 1024) / size_of::<XyzRecord>();

pub struct XyzInternalReader<R: Read> {
    inner: R,
    n_records: u64,
    records_read: u64,
    // for stats
    start: Option<Instant>,
    buffer: Vec<XyzRecord>,
    profile_reads: bool,
}

impl<R: Read> XyzInternalReader<R> {
    pub fn new(mut inner: R) -> std::io::Result<Self> {
        // read and check the magic number
        let mut buff = [0; XYZ_MAGIC.len()];
        inner.read_exact(&mut buff)?;
        if buff != XYZ_MAGIC {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "invalid magic number",
            ));
        }

        // read the number of records, defined by the first u64
        let n_records = u64::from_bytes(&mut inner)?;
        Ok(Self {
            inner,
            n_records,
            records_read: 0,
            start: None,
            buffer: Vec::with_capacity(READ_CHUNK_RECORDS),
            profile_reads: XYZ_READ_STATS.get().is_some(),
        })
    }

    pub fn record_count(&self) -> u64 {
        self.n_records
    }

    pub fn next_chunk(&mut self) -> std::io::Result<Option<&[XyzRecord]>> {
        if self.records_read >= self.n_records {
            if let Some(start) = self.start.take() {
                let elapsed = start.elapsed();
                debug!(
                    "Read {} records in {:.2?} ({:.2?}/record, {:.3}M records/s, {:.2}MB/s)",
                    self.records_read,
                    elapsed,
                    elapsed.div_f64(self.records_read as f64),
                    self.records_read as f64 / (1_000_000.0 * elapsed.as_secs_f64()),
                    self.records_read as f64 * size_of::<XyzRecord>() as f64
                        / (1024.0 * 1024.0 * elapsed.as_secs_f64()),
                );
            }

            return Ok(None);
        }

        if self.records_read == 0 {
            self.start = Some(Instant::now());
        }

        // read as many as we can fit in the buffer
        let records_left = self.n_records - self.records_read;
        let records_to_read = (READ_CHUNK_RECORDS as u64).min(records_left) as usize;
        if self.buffer.len() < records_to_read {
            self.buffer.resize(records_to_read, XyzRecord::default());
        }

        // treat buffer as mutable slice of bytes
        let records_buffer = &mut self.buffer[..records_to_read];
        let buffer: &mut [u8] = bytemuck::cast_slice_mut(records_buffer);
        if self.profile_reads {
            let started = Instant::now();
            self.inner.read_exact(buffer)?;
            if let Some(mut stats) = XYZ_READ_STATS.get() {
                stats.bytes += buffer.len() as u64;
                stats.elapsed += started.elapsed();
                XYZ_READ_STATS.set(Some(stats));
            }
        } else {
            self.inner.read_exact(buffer)?;
        }
        self.records_read += records_to_read as u64;

        // return reference to it
        Ok(Some(records_buffer))
    }
}

/// Visit `stored` when the caller already has the points. Otherwise open a reader.
pub fn visit_slice_or<R: Read>(
    stored: Option<&[XyzRecord]>,
    open_reader: impl FnOnce() -> std::io::Result<XyzInternalReader<R>>,
    mut visit: impl FnMut(&XyzRecord),
) -> std::io::Result<()> {
    if let Some(points) = stored {
        points.iter().for_each(visit);
        return Ok(());
    }
    let mut reader = open_reader()?;
    while let Some(chunk) = reader.next_chunk()? {
        chunk.iter().for_each(&mut visit);
    }
    Ok(())
}

#[cfg(test)]
mod test {
    use std::io::{self, Cursor, Seek, SeekFrom, Write};

    use crate::io::xyz::XyzRecord;

    use super::*;

    #[test]
    fn empty_cloud_has_a_valid_header() {
        let mut writer = XyzInternalWriter::new(Cursor::new(Vec::new()));
        let mut cursor = writer.finish().unwrap();
        cursor.set_position(0);
        let mut reader = XyzInternalReader::new(cursor).unwrap();
        assert_eq!(reader.record_count(), 0);
        assert!(reader.next_chunk().unwrap().is_none());
    }

    struct FailedWrites(Cursor<Vec<u8>>);

    impl Write for FailedWrites {
        fn write(&mut self, _bytes: &[u8]) -> io::Result<usize> {
            Err(io::Error::other("simulated disk failure"))
        }

        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    impl Seek for FailedWrites {
        fn seek(&mut self, position: SeekFrom) -> io::Result<u64> {
            self.0.seek(position)
        }
    }

    struct FailedFlush(Cursor<Vec<u8>>);

    impl Write for FailedFlush {
        fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
            self.0.write(bytes)
        }

        fn flush(&mut self) -> io::Result<()> {
            Err(io::Error::other("simulated flush failure"))
        }
    }

    impl Seek for FailedFlush {
        fn seek(&mut self, position: SeekFrom) -> io::Result<u64> {
            self.0.seek(position)
        }
    }

    #[test]
    fn finishing_reports_flush_failures() {
        let mut writer = XyzInternalWriter::new(FailedFlush(Cursor::new(Vec::new())));
        writer.write_records(&[XyzRecord::default()]).unwrap();
        assert_eq!(
            writer.finish().err().unwrap().to_string(),
            "simulated flush failure"
        );
    }

    #[test]
    fn failed_writes_do_not_panic_when_the_writer_is_dropped() {
        let mut writer = XyzInternalWriter::new(FailedWrites(Cursor::new(Vec::new())));
        assert!(writer.write_records(&[XyzRecord::default()]).is_err());
        drop(writer);

        let mut writer = XyzInternalWriter::new(FailedWrites(Cursor::new(Vec::new())));
        assert!(writer.write_records(&[XyzRecord::default()]).is_err());
        assert!(writer.finish().is_err());
    }

    #[test]
    fn test_writer_reader_many() {
        let cursor = Cursor::new(Vec::new());
        let mut writer = XyzInternalWriter::new(cursor);

        let record = XyzRecord {
            x: 1.0,
            y: 2.0,
            z: 3.0,
            classification: 4,
            number_of_returns: 5,
            return_number: 6,
            _padding: 0,
        };

        writer.write_records(&[record]).unwrap();
        writer.write_records(&[record]).unwrap();
        writer.write_records(&[record]).unwrap();

        // now read the records
        let data = writer.finish().unwrap().into_inner();
        let cursor = Cursor::new(data);
        let mut reader = super::XyzInternalReader::new(cursor).unwrap();
        let chunk = reader.next_chunk().unwrap().unwrap();

        assert_eq!(chunk.len(), 3);
        assert_eq!(chunk[0], record);
        assert_eq!(chunk[1], record);
        assert_eq!(chunk[2], record);
        assert_eq!(reader.next_chunk().unwrap(), None);
    }

    #[test]
    fn reader_returns_a_partial_tail_after_a_full_chunk() {
        let count = READ_CHUNK_RECORDS + 3;
        let cursor = Cursor::new(Vec::new());
        let mut writer = XyzInternalWriter::new(cursor);
        let records: Vec<XyzRecord> = (0..count)
            .map(|index| XyzRecord {
                x: index as f64,
                ..Default::default()
            })
            .collect();
        writer.write_records(&records).unwrap();
        let data = writer.finish().unwrap().into_inner();
        let mut reader = XyzInternalReader::new(Cursor::new(data)).unwrap();
        let mut seen = 0usize;
        let mut chunks = 0usize;
        while let Some(chunk) = reader.next_chunk().unwrap() {
            chunks += 1;
            for record in chunk {
                assert_eq!(record.x, seen as f64);
                seen += 1;
            }
        }
        assert_eq!(seen, count);
        assert_eq!(chunks, 2);
    }

    #[test]
    fn visit_uses_the_stored_slice_without_opening_a_reader() {
        let stored = [XyzRecord {
            x: 4.0,
            ..Default::default()
        }];
        let mut seen = 0.0;
        visit_slice_or(
            Some(&stored),
            || -> std::io::Result<XyzInternalReader<Cursor<Vec<u8>>>> {
                panic!("stored points should not open the file");
            },
            |record| seen = record.x,
        )
        .unwrap();
        assert_eq!(seen, 4.0);
    }
}
