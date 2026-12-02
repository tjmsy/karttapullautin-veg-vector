use sha2::{Digest, Sha256};
use std::fs::{self, File, OpenOptions};
use std::io::{self, BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};

fn digest_hex(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut output = String::with_capacity(bytes.len() * 2);
    for &byte in bytes {
        output.push(char::from(HEX[(byte >> 4) as usize]));
        output.push(char::from(HEX[(byte & 0x0f) as usize]));
    }
    output
}

fn strip_digest(row: usize, data: &[u8]) -> [u8; 32] {
    let mut hash = Sha256::new();
    hash.update((row as u64).to_le_bytes());
    hash.update(data);
    hash.finalize().into()
}

pub(super) struct StripCache {
    directory: PathBuf,
    reused: usize,
    written: usize,
}

impl StripCache {
    pub fn prepared(
        &self,
        water: &[(i64, i64)],
        water_kernel: usize,
        open_kernel: usize,
    ) -> io::Result<Self> {
        let mut key = Sha256::new();
        key.update(b"pullauta prepared vegetation strips v1");
        key.update((water_kernel as u64).to_le_bytes());
        key.update((open_kernel as u64).to_le_bytes());
        for &(x, y) in water {
            key.update(x.to_le_bytes());
            key.update(y.to_le_bytes());
        }
        let name = digest_hex(&key.finalize());
        let directory = self.directory.join("prepared").join(name);
        fs::create_dir_all(&directory)?;
        Ok(Self {
            directory,
            reused: 0,
            written: 0,
        })
    }

    pub fn open(root: &Path, folders: &[PathBuf], options: [usize; 3]) -> io::Result<Self> {
        let mut key = Sha256::new();
        key.update(b"pullauta coarse raster strips max-class v2");
        for value in options {
            key.update((value as u64).to_le_bytes());
        }
        // Fixed-length digests preserve file and sheet boundaries as well as
        // the order used when overlapping sheets are composited.
        for folder in folders {
            let temp = super::raster::temp_of(folder);
            for name in ["vegetation.pgw", "vegetation.png"] {
                let mut file = BufReader::new(File::open(temp.join(name))?);
                let mut hash = Sha256::new();
                loop {
                    let bytes = file.fill_buf()?;
                    if bytes.is_empty() {
                        break;
                    }
                    hash.update(bytes);
                    let len = bytes.len();
                    file.consume(len);
                }
                key.update(hash.finalize());
            }
        }
        let name = digest_hex(&key.finalize());
        let directory = root.join(name);
        fs::create_dir_all(&directory)?;
        Ok(Self {
            directory,
            reused: 0,
            written: 0,
        })
    }

    pub fn read(&mut self, row: usize, data: &mut [u8]) -> io::Result<bool> {
        let path = self.directory.join(format!("{row}.bin"));
        let mut file = match File::open(path) {
            Ok(file) => file,
            Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(false),
            Err(error) => return Err(error),
        };
        if file.metadata()?.len() != data.len() as u64 + 32 {
            return Ok(false);
        }
        let mut digest = [0; 32];
        file.read_exact(&mut digest)?;
        file.read_exact(data)?;
        if digest != strip_digest(row, data) {
            return Ok(false);
        }
        self.reused += 1;
        Ok(true)
    }

    pub fn write(&mut self, row: usize, data: &[u8]) -> io::Result<()> {
        let path = self.directory.join(format!("{row}.bin"));
        let pending = self
            .directory
            .join(format!("{row}-{:016x}.partial", rand::random::<u64>()));
        let mut file = OpenOptions::new()
            .create_new(true)
            .write(true)
            .open(&pending)?;
        let result = (|| {
            file.write_all(&strip_digest(row, data))?;
            file.write_all(data)?;
            file.sync_all()
        })();
        drop(file);
        if let Err(error) = result.and_then(|()| fs::rename(&pending, path)) {
            let _ = fs::remove_file(&pending);
            return Err(error);
        }
        self.written += 1;
        Ok(())
    }

    pub fn log_summary(&self, stage: &str) {
        log::info!(
            "vegetation {stage} cache: reused {} strips, wrote {}",
            self.reused,
            self.written
        );
    }
}

#[cfg(test)]
mod tests {
    use super::digest_hex;

    #[test]
    fn digest_hex_uses_lowercase_without_leading_zero_loss() {
        assert_eq!(digest_hex(&[0x00, 0x0f, 0x10, 0xff]), "000f10ff");
    }
}
