//! PMTiles v3 writer (https://github.com/protomaps/PMTiles/blob/main/spec/v3/spec.md): gzip-compressed MVT tiles, clustered.
//!
//! Tile data is streamed to a temporary file next to the output, so a large archive does not have to fit in memory; `finish` builds the
//! directories (root, and leaf directories when the root would not fit in the first 16 kB) and writes the final file.

use flate2::Compression;
use flate2::write::GzEncoder;
use std::fs::{self, File, OpenOptions};
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

const HEADER_LEN: usize = 127;
/// the header and the root directory must fit in the first 16 kB
const ROOT_BUDGET: usize = 16_384 - HEADER_LEN;

/// Hilbert-curve tile id of a tile (spec: "Tile IDs")
pub fn tile_id(z: u8, x: u32, y: u32) -> u64 {
    let mut acc = 0u64;
    for t_z in 0..z {
        acc += 1u64 << (2 * t_z as u64);
    }
    let n = 1i64 << z;
    // i64 like the reference implementation: the rotation can go negative and the masks use two's complement
    let (mut tx, mut ty) = (x as i64, y as i64);
    let mut d = 0u64;
    let mut s = n / 2;
    while s > 0 {
        let rx = (tx & s) > 0;
        let ry = (ty & s) > 0;
        d += (s * s) as u64 * ((3 * rx as u64) ^ ry as u64);
        if !ry {
            if rx {
                tx = s - 1 - tx;
                ty = s - 1 - ty;
            }
            std::mem::swap(&mut tx, &mut ty);
        }
        s /= 2;
    }
    acc + d
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Entry {
    pub tile_id: u64,
    pub offset: u64,
    pub length: u64,
    /// 0 = the entry points to a leaf directory
    pub run_length: u64,
}

fn write_varint(buf: &mut Vec<u8>, mut v: u64) {
    while v >= 0x80 {
        buf.push((v as u8 & 0x7F) | 0x80);
        v >>= 7;
    }
    buf.push(v as u8);
}

pub fn serialize_directory(entries: &[Entry]) -> Vec<u8> {
    let mut buf = Vec::new();
    write_varint(&mut buf, entries.len() as u64);
    let mut last = 0;
    for e in entries {
        write_varint(&mut buf, e.tile_id - last);
        last = e.tile_id;
    }
    for e in entries {
        write_varint(&mut buf, e.run_length);
    }
    for e in entries {
        write_varint(&mut buf, e.length);
    }
    for (i, e) in entries.iter().enumerate() {
        if i > 0 && e.offset == entries[i - 1].offset + entries[i - 1].length {
            write_varint(&mut buf, 0);
        } else {
            write_varint(&mut buf, e.offset + 1);
        }
    }
    buf
}

pub fn gzip(data: &[u8]) -> Vec<u8> {
    let mut encoder = GzEncoder::new(Vec::new(), Compression::best());
    encoder.write_all(data).expect("write to a Vec");
    encoder.finish().expect("finish a Vec")
}

pub struct Header {
    pub min_zoom: u8,
    pub max_zoom: u8,
    /// degrees
    pub min_lon: f64,
    pub min_lat: f64,
    pub max_lon: f64,
    pub max_lat: f64,
    pub center_zoom: u8,
    pub center_lon: f64,
    pub center_lat: f64,
}

/// Root directory (gzip) and leaf directories (gzip, concatenated) for the entries
fn build_directories(entries: &[Entry], root_budget: usize) -> (Vec<u8>, Vec<u8>) {
    let root = gzip(&serialize_directory(entries));
    if root.len() <= root_budget {
        return (root, Vec::new());
    }
    let mut leaf_size = 4096usize;
    loop {
        let mut root_entries = Vec::new();
        let mut leaves = Vec::new();
        for chunk in entries.chunks(leaf_size) {
            let leaf = gzip(&serialize_directory(chunk));
            root_entries.push(Entry {
                tile_id: chunk[0].tile_id,
                offset: leaves.len() as u64,
                length: leaf.len() as u64,
                run_length: 0,
            });
            leaves.extend_from_slice(&leaf);
        }
        let root = gzip(&serialize_directory(&root_entries));
        if root.len() <= root_budget {
            return (root, leaves);
        }
        leaf_size = (leaf_size as f64 * 1.2) as usize;
    }
}

pub struct PmtilesWriter {
    path: PathBuf,
    tiles: BufWriter<File>,
    tiles_path: PendingFile,
    entries: Vec<Entry>,
    offset: u64,
    last_id: Option<u64>,
}

/// A private file beside its destination. Drop cleans up incomplete writes.
pub(super) struct PendingFile(Option<PathBuf>);

impl PendingFile {
    pub fn create(destination: &Path, kind: &str) -> std::io::Result<(File, Self)> {
        let name = destination.file_name().ok_or_else(|| {
            std::io::Error::new(std::io::ErrorKind::InvalidInput, "missing output file name")
        })?;
        loop {
            let mut temporary = name.to_os_string();
            temporary.push(format!(".{kind}.{:016x}.partial", rand::random::<u64>()));
            let path = destination.with_file_name(temporary);
            match OpenOptions::new().write(true).create_new(true).open(&path) {
                Ok(file) => return Ok((file, Self(Some(path)))),
                Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(error) => return Err(error),
            }
        }
    }

    fn path(&self) -> &Path {
        self.0.as_deref().expect("unpublished temporary file")
    }

    pub fn publish(mut self, destination: &Path) -> std::io::Result<()> {
        fs::rename(self.path(), destination)?;
        self.0 = None;
        Ok(())
    }
}

impl Drop for PendingFile {
    fn drop(&mut self) {
        if let Some(path) = &self.0 {
            let _ = fs::remove_file(path);
        }
    }
}

impl PmtilesWriter {
    pub fn create(path: &Path) -> std::io::Result<Self> {
        let (tiles, tiles_path) = PendingFile::create(path, "tiles")?;
        Ok(Self {
            path: path.to_path_buf(),
            tiles: BufWriter::new(tiles),
            tiles_path,
            entries: Vec::new(),
            offset: 0,
            last_id: None,
        })
    }

    /// Tiles must come in increasing tile id order (the archive is clustered). `data` is the MVT bytes, not compressed.
    pub fn write_tile(&mut self, tile_id: u64, data: &[u8]) -> std::io::Result<()> {
        self.write_compressed_tile(tile_id, &gzip(data))
    }

    /// Same as [`write_tile`](Self::write_tile) when `compressed` is already `gzip(data)`.
    pub fn write_compressed_tile(
        &mut self,
        tile_id: u64,
        compressed: &[u8],
    ) -> std::io::Result<()> {
        if self.last_id.is_some_and(|last| tile_id <= last) {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "tile ids must increase",
            ));
        }
        self.last_id = Some(tile_id);
        self.tiles.write_all(compressed)?;
        self.entries.push(Entry {
            tile_id,
            offset: self.offset,
            length: compressed.len() as u64,
            run_length: 1,
        });
        self.offset += compressed.len() as u64;
        Ok(())
    }

    pub fn tile_count(&self) -> usize {
        self.entries.len()
    }

    /// Writes the archive. `metadata_json` is the JSON metadata (it is compressed here).
    pub fn finish(self, header: &Header, metadata_json: &str) -> std::io::Result<()> {
        self.finish_with_budget(header, metadata_json, ROOT_BUDGET)
    }

    fn finish_with_budget(
        mut self,
        header: &Header,
        metadata_json: &str,
        root_budget: usize,
    ) -> std::io::Result<()> {
        self.tiles.flush()?;
        drop(self.tiles);

        let (root, leaves) = build_directories(&self.entries, root_budget);
        let metadata = gzip(metadata_json.as_bytes());

        let root_offset = HEADER_LEN as u64;
        let metadata_offset = root_offset + root.len() as u64;
        let leaves_offset = metadata_offset + metadata.len() as u64;
        let tiles_offset = leaves_offset + leaves.len() as u64;
        let tiles_len = self.offset;
        let count = self.entries.len() as u64;

        let mut h = Vec::with_capacity(HEADER_LEN);
        h.extend_from_slice(b"PMTiles");
        h.push(3);
        for v in [
            root_offset,
            root.len() as u64,
            metadata_offset,
            metadata.len() as u64,
            leaves_offset,
            leaves.len() as u64,
            tiles_offset,
            tiles_len,
            count, // addressed tiles
            count, // tile entries
            count, // tile contents
        ] {
            h.extend_from_slice(&v.to_le_bytes());
        }
        h.push(1); // clustered
        h.push(2); // internal compression: gzip
        h.push(2); // tile compression: gzip
        h.push(1); // tile type: MVT
        h.push(header.min_zoom);
        h.push(header.max_zoom);
        for degrees in [
            header.min_lon,
            header.min_lat,
            header.max_lon,
            header.max_lat,
        ] {
            h.extend_from_slice(&((degrees * 1e7).round() as i32).to_le_bytes());
        }
        h.push(header.center_zoom);
        h.extend_from_slice(&((header.center_lon * 1e7).round() as i32).to_le_bytes());
        h.extend_from_slice(&((header.center_lat * 1e7).round() as i32).to_le_bytes());
        debug_assert_eq!(h.len(), HEADER_LEN);

        let (file, pending) = PendingFile::create(&self.path, "archive")?;
        {
            let mut out = BufWriter::new(file);
            out.write_all(&h)?;
            out.write_all(&root)?;
            out.write_all(&metadata)?;
            out.write_all(&leaves)?;
            let mut tiles = File::open(self.tiles_path.path())?;
            if std::io::copy(&mut tiles, &mut out)? != tiles_len {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    "PMTiles spool length changed while writing",
                ));
            }
            out.flush()?;
            out.get_ref().sync_all()?;
        }
        pending.publish(&self.path)
    }
}

/// Reads one tile back without loading the full archive into memory.
pub fn read_tile(path: &Path, tile: u64) -> std::io::Result<Option<Vec<u8>>> {
    TileReader::open(path)?.read_tile(tile)
}

/// Reuses the root and most recently visited leaf when reading multiple tiles.
struct TileReader {
    file: File,
    archive_len: u64,
    root: Vec<Entry>,
    leaves_offset: u64,
    leaves_length: u64,
    tiles_offset: u64,
    tiles_length: u64,
    leaf: Option<(u64, u64, Vec<Entry>)>,
}

impl TileReader {
    fn open(path: &Path) -> std::io::Result<Self> {
        let mut file = File::open(path)?;
        let archive_len = file.metadata()?.len();
        let mut header = [0; HEADER_LEN];
        file.read_exact(&mut header)?;
        if &header[..7] != b"PMTiles" || header[7] != 3 {
            return Err(invalid_archive("expected a PMTiles v3 archive"));
        }
        let u64_at =
            |offset: usize| u64::from_le_bytes(header[offset..offset + 8].try_into().unwrap());
        let (root_offset, root_length) = (u64_at(8), u64_at(16));
        let (leaves_offset, leaves_length) = (u64_at(40), u64_at(48));
        let (tiles_offset, tiles_length) = (u64_at(56), u64_at(64));
        let root = read_gzip_region(
            &mut file,
            root_offset,
            root_length,
            0,
            archive_len,
            root_length,
        )?;
        let root = deserialize_directory(&root)?;
        Ok(Self {
            file,
            archive_len,
            root,
            leaves_offset,
            leaves_length,
            tiles_offset,
            tiles_length,
            leaf: None,
        })
    }

    fn read_tile(&mut self, tile: u64) -> std::io::Result<Option<Vec<u8>>> {
        let Self {
            file,
            archive_len,
            root,
            leaves_offset,
            leaves_length,
            tiles_offset,
            tiles_length,
            leaf,
        } = self;
        let mut in_leaf = false;
        let mut visited = Vec::new();
        loop {
            let dir = if in_leaf {
                &leaf.as_ref().unwrap().2
            } else {
                &*root
            };
            let i = dir.partition_point(|entry| entry.tile_id <= tile);
            let Some(i) = i.checked_sub(1) else {
                return Ok(None);
            };
            let e = dir[i].clone();
            if e.run_length > 0 {
                let run_end = e
                    .tile_id
                    .checked_add(e.run_length)
                    .ok_or_else(|| invalid_archive("PMTiles tile run overflows its id"))?;
                if tile >= run_end {
                    return Ok(None);
                }
                let data = read_gzip_region(
                    file,
                    *tiles_offset,
                    *tiles_length,
                    e.offset,
                    *archive_len,
                    e.length,
                )?;
                return Ok(Some(data));
            }
            let location = (e.offset, e.length);
            if visited.contains(&location) {
                return Err(invalid_archive("cyclic PMTiles directory reference"));
            }
            visited.push(location);
            if !matches!(leaf.as_ref(), Some((offset, length, _)) if *offset == e.offset && *length == e.length)
            {
                let bytes = read_gzip_region(
                    file,
                    *leaves_offset,
                    *leaves_length,
                    e.offset,
                    *archive_len,
                    e.length,
                )?;
                *leaf = Some((e.offset, e.length, deserialize_directory(&bytes)?));
            }
            in_leaf = true;
        }
    }
}

fn invalid_archive(message: &str) -> std::io::Error {
    std::io::Error::new(std::io::ErrorKind::InvalidData, message)
}

fn read_gzip_region(
    file: &mut File,
    section_offset: u64,
    section_length: u64,
    relative_offset: u64,
    archive_length: u64,
    compressed_length: u64,
) -> std::io::Result<Vec<u8>> {
    let relative_end = relative_offset
        .checked_add(compressed_length)
        .ok_or_else(|| invalid_archive("PMTiles section offset overflow"))?;
    if relative_end > section_length {
        return Err(invalid_archive(
            "PMTiles section extends beyond its declared length",
        ));
    }
    let offset = section_offset
        .checked_add(relative_offset)
        .ok_or_else(|| invalid_archive("PMTiles file offset overflow"))?;
    let end = section_offset
        .checked_add(relative_end)
        .ok_or_else(|| invalid_archive("PMTiles file offset overflow"))?;
    if end > archive_length {
        return Err(invalid_archive(
            "PMTiles section extends beyond the archive",
        ));
    }
    file.seek(SeekFrom::Start(offset))?;
    let mut decoded = Vec::new();
    let bounded_reader = (&mut *file).take(compressed_length);
    flate2::read::GzDecoder::new(bounded_reader).read_to_end(&mut decoded)?;
    Ok(decoded)
}

fn deserialize_directory(buf: &[u8]) -> std::io::Result<Vec<Entry>> {
    fn varint(buf: &[u8], pos: &mut usize) -> std::io::Result<u64> {
        let mut value = 0u64;
        for index in 0..10 {
            let byte = *buf
                .get(*pos)
                .ok_or_else(|| invalid_archive("truncated PMTiles directory varint"))?;
            *pos += 1;
            if index == 9 && byte > 1 {
                return Err(invalid_archive("PMTiles directory varint overflows u64"));
            }
            value |= u64::from(byte & 0x7f) << (index * 7);
            if byte & 0x80 == 0 {
                return Ok(value);
            }
        }
        Err(invalid_archive("PMTiles directory varint is too long"))
    }

    let mut pos = 0;
    let count = usize::try_from(varint(buf, &mut pos)?)
        .map_err(|_| invalid_archive("PMTiles directory has too many entries"))?;
    if count > (buf.len() - pos) / 4 {
        return Err(invalid_archive("truncated PMTiles directory entries"));
    }
    let mut entries = Vec::new();
    entries
        .try_reserve_exact(count)
        .map_err(|_| invalid_archive("PMTiles directory allocation failed"))?;
    let mut last_tile_id = 0u64;
    for _ in 0..count {
        last_tile_id = last_tile_id
            .checked_add(varint(buf, &mut pos)?)
            .ok_or_else(|| invalid_archive("PMTiles tile id overflows u64"))?;
        entries.push(Entry {
            tile_id: last_tile_id,
            offset: 0,
            length: 0,
            run_length: 0,
        });
    }
    for entry in &mut entries {
        entry.run_length = varint(buf, &mut pos)?;
    }
    for entry in &mut entries {
        entry.length = varint(buf, &mut pos)?;
    }
    for index in 0..count {
        let encoded_offset = varint(buf, &mut pos)?;
        entries[index].offset = if encoded_offset == 0 && index > 0 {
            entries[index - 1]
                .offset
                .checked_add(entries[index - 1].length)
                .ok_or_else(|| invalid_archive("PMTiles directory offset overflows u64"))?
        } else {
            encoded_offset
                .checked_sub(1)
                .ok_or_else(|| invalid_archive("invalid PMTiles directory offset"))?
        };
    }
    Ok(entries)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reader_rejects_cyclic_directory_references() {
        let (length, bytes) = (1..256u64)
            .find_map(|length| {
                let entry = Entry {
                    tile_id: 0,
                    offset: 0,
                    length,
                    run_length: 0,
                };
                let bytes = gzip(&serialize_directory(&[entry]));
                (bytes.len() as u64 == length).then_some((length, bytes))
            })
            .expect("a directory length that references itself");
        let path =
            std::env::temp_dir().join(format!("pmtiles_cycle_{:016x}", rand::random::<u64>()));
        fs::write(&path, bytes).unwrap();
        let mut reader = TileReader {
            file: File::open(&path).unwrap(),
            archive_len: length,
            root: vec![Entry {
                tile_id: 0,
                offset: 0,
                length,
                run_length: 0,
            }],
            leaves_offset: 0,
            leaves_length: length,
            tiles_offset: 0,
            tiles_length: 0,
            leaf: None,
        };
        assert_eq!(
            reader.read_tile(0).unwrap_err().kind(),
            std::io::ErrorKind::InvalidData
        );
        drop(reader);
        fs::remove_file(path).unwrap();
    }

    fn test_header() -> Header {
        Header {
            min_zoom: 14,
            max_zoom: 14,
            min_lon: 23.6,
            min_lat: 61.3,
            max_lon: 23.8,
            max_lat: 61.5,
            center_zoom: 14,
            center_lon: 23.7,
            center_lat: 61.4,
        }
    }

    #[test]
    fn read_tile_rejects_sections_beyond_the_archive() {
        let path = std::env::temp_dir().join(format!(
            "pmtiles_invalid_bounds_{:016x}.pmtiles",
            rand::random::<u64>()
        ));
        let mut header = [0; HEADER_LEN];
        header[..7].copy_from_slice(b"PMTiles");
        header[7] = 3;
        header[8..16].copy_from_slice(&(HEADER_LEN as u64).to_le_bytes());
        header[16..24].copy_from_slice(&1u64.to_le_bytes());
        fs::write(&path, header).unwrap();

        assert_eq!(
            read_tile(&path, 0).unwrap_err().kind(),
            std::io::ErrorKind::InvalidData
        );
        fs::remove_file(path).unwrap();
    }

    #[test]
    fn directory_decoder_rejects_truncated_and_overflowing_varints() {
        assert!(deserialize_directory(&[0x80]).is_err());
        assert!(deserialize_directory(&[1, 0, 0, 0]).is_err());

        let mut overflowing = vec![0x80; 9];
        overflowing.push(2);
        assert!(deserialize_directory(&overflowing).is_err());
    }

    #[test]
    fn writer_returns_an_error_for_duplicate_or_out_of_order_tiles() {
        let dir =
            std::env::temp_dir().join(format!("pmtiles_tile_order_{:016x}", rand::random::<u64>()));
        fs::create_dir(&dir).unwrap();
        let path = dir.join("map.pmtiles");
        let mut writer = PmtilesWriter::create(&path).unwrap();
        writer.write_tile(10, b"first").unwrap();

        assert_eq!(
            writer.write_tile(10, b"duplicate").unwrap_err().kind(),
            std::io::ErrorKind::InvalidInput
        );
        assert_eq!(
            writer.write_tile(9, b"out of order").unwrap_err().kind(),
            std::io::ErrorKind::InvalidInput
        );

        writer.write_tile(11, b"second").unwrap();
        writer.finish(&test_header(), "{}").unwrap();
        assert_eq!(read_tile(&path, 10).unwrap().unwrap(), b"first");
        assert_eq!(read_tile(&path, 11).unwrap().unwrap(), b"second");
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn archive_replacement_preserves_existing_archive_until_success() {
        let dir =
            std::env::temp_dir().join(format!("pmtiles_publish_{:016x}", rand::random::<u64>()));
        fs::create_dir(&dir).unwrap();
        let path = dir.join("map.pmtiles");
        let id = tile_id(14, 9000, 4000);
        let header = test_header();
        let mut old = PmtilesWriter::create(&path).unwrap();
        old.write_tile(id, b"original").unwrap();
        old.finish(&header, "{}").unwrap();
        let original = fs::read(&path).unwrap();

        let mut next = PmtilesWriter::create(&path).unwrap();
        let mut interrupted = PmtilesWriter::create(&path).unwrap();
        next.write_tile(id, b"replacement").unwrap();
        interrupted.write_tile(id, b"other build").unwrap();
        assert_eq!(fs::read(&path).unwrap(), original);
        drop(interrupted);
        assert_eq!(fs::read_dir(&dir).unwrap().count(), 2);

        let mut incomplete = PmtilesWriter::create(&path).unwrap();
        incomplete.write_tile(id, b"incomplete").unwrap();
        incomplete.offset += 1;
        assert_eq!(
            incomplete.finish(&header, "{}").unwrap_err().kind(),
            std::io::ErrorKind::InvalidData,
        );
        assert_eq!(fs::read(&path).unwrap(), original);
        assert_eq!(fs::read_dir(&dir).unwrap().count(), 2);

        next.finish(&header, "{}").unwrap();
        assert_eq!(read_tile(&path, id).unwrap().unwrap(), b"replacement");
        assert_eq!(fs::read_dir(&dir).unwrap().count(), 1);
        fs::remove_file(&path).unwrap();
        fs::remove_dir(&dir).unwrap();
    }

    #[test]
    fn tile_ids_match_the_reference_implementation() {
        // values of the Python pmtiles library (pmtiles.tile.zxy_to_tileid)
        for (z, x, y, id) in [
            (0, 0, 0, 0),
            (1, 0, 0, 1),
            (1, 0, 1, 2),
            (1, 1, 1, 3),
            (1, 1, 0, 4),
            (2, 0, 0, 5),
            (14, 9271, 4627, 319380357),
            (14, 9267, 4623, 319380303),
            (14, 9275, 4631, 319380421),
            (14, 0, 0, 89478485),
            (14, 16383, 16383, 268435455),
            (8, 100, 200, 50117),
            (20, 500000, 300000, 527794063359),
        ] {
            assert_eq!(tile_id(z, x, y), id, "z{z} x{x} y{y}");
        }
    }

    #[test]
    fn writes_and_reads_back_with_and_without_leaf_directories() {
        // A smaller root budget exercises the same leaf construction path.
        check_archive_round_trip(5_000, 100);
    }

    #[test]
    #[ignore = "large archive stress test; run with --ignored"]
    fn large_archive_round_trip_with_production_budget() {
        check_archive_round_trip(150_000, ROOT_BUDGET);
    }

    fn check_archive_round_trip(large_count: u32, root_budget: usize) {
        let dir = std::env::temp_dir().join(format!("pmtiles_test_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let header = test_header();
        for (name, n) in [("small", 50u32), ("large", large_count)] {
            let path = dir.join(format!("{name}.pmtiles"));
            let mut w = PmtilesWriter::create(&path).unwrap();
            let mut ids: Vec<(u64, u32)> = (0..n)
                .map(|i| (tile_id(14, 9000 + i % 200, 4000 + i / 200), i))
                .collect();
            ids.sort();
            for (id, i) in &ids {
                w.write_tile(
                    *id,
                    format!(
                        "tile {i} {}",
                        "x".repeat(((*i as u64 * 2_654_435_761) % 997) as usize)
                    )
                    .as_bytes(),
                )
                .unwrap();
            }
            let budget = if name == "small" {
                ROOT_BUDGET
            } else {
                root_budget
            };
            w.finish_with_budget(&header, "{\"name\":\"test\"}", budget)
                .unwrap();
            let bytes = std::fs::read(&path).unwrap();
            assert_eq!(&bytes[..7], b"PMTiles");
            assert_eq!(bytes[7], 3);
            let leaves_len = u64::from_le_bytes(bytes[48..56].try_into().unwrap());
            assert_eq!(leaves_len > 0, name == "large", "{name}: leaf directories");
            let mut reader = TileReader::open(&path).unwrap();
            for (id, i) in ids.iter().step_by(97) {
                let data = reader.read_tile(*id).unwrap().expect("tile present");
                assert_eq!(
                    data,
                    format!(
                        "tile {i} {}",
                        "x".repeat(((*i as u64 * 2_654_435_761) % 997) as usize)
                    )
                    .as_bytes()
                );
            }
            assert_eq!(reader.read_tile(tile_id(14, 1, 1)).unwrap(), None);
            drop(reader);
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
