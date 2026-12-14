use super::FileSystem;
use rayon::prelude::*;
use rustc_hash::FxHashMap as HashMap;

use core::str;
use std::io::{self, BufRead, Seek, Write};
use std::path::{Component, Path, PathBuf};
use std::sync::{Arc, RwLock};

/// An in-memory implementation of [`FileSystem`] for use whenever there is no access to a local
/// file system (such as on WASM), or to speed up the processing when there is a lot of RAM available.
///
/// This object is thread-safe and can be shared between threads. Uses [`Arc`] internally so it is
/// cheap to clone.
///
/// Every path lives in one virtual root. A leading slash and a Windows drive or UNC prefix are
/// discarded, so `C:\data\tile.laz` and `data\tile.laz` are the same file. A `..` that would climb
/// above that root is an error.
#[derive(Debug, Clone)]
pub struct MemoryFileSystem {
    root: Arc<RwLock<Root>>,
}

impl Default for MemoryFileSystem {
    fn default() -> Self {
        Self::new()
    }
}

impl MemoryFileSystem {
    /// Create a new empty memory file system.
    pub fn new() -> Self {
        Self {
            root: Arc::new(RwLock::new(Root(Directory::default()))),
        }
    }

    /// Load the contents of a file on the local file system into the memory file system.
    ///
    /// Parent directories of `to_internal` are created when they are missing.
    pub fn load_from_disk(
        &self,
        from_disk: impl AsRef<Path>,
        to_internal: impl AsRef<Path>,
    ) -> io::Result<()> {
        let to_internal = to_internal.as_ref();
        if let Some(parent) = to_internal.parent() {
            self.create_dir_all(parent)?;
        }
        let mut reader = std::fs::File::open(from_disk)?;
        let mut writer = self.create_writer(to_internal)?;
        if let Ok(metadata) = reader.metadata()
            && let Ok(len) = usize::try_from(metadata.len())
        {
            // One allocation for the whole file. Growing the buffer by doubling would copy the
            // bytes already read and briefly hold both the old and the new allocation.
            writer.reserve_exact(len)?;
        }
        io::copy(&mut reader, &mut writer)?;
        Ok(())
    }

    /// Write a file, or a directory tree, from the memory file system to the local file system.
    ///
    /// Parent directories of `to_external` are created when they are missing. Files in a directory
    /// tree are written concurrently after those directories exist.
    pub fn save_to_disk(
        &self,
        from_internal: impl AsRef<Path>,
        to_external: impl AsRef<Path>,
    ) -> io::Result<()> {
        let from_internal = from_internal.as_ref();
        let to_external = to_external.as_ref();
        if !self.is_dir(from_internal) {
            return self.save_file(from_internal, to_external);
        }

        let mut directories = vec![(from_internal.to_path_buf(), to_external.to_path_buf())];
        let mut files = Vec::new();
        let mut next = 0;
        while next < directories.len() {
            let source = directories[next].0.clone();
            let destination = directories[next].1.clone();
            next += 1;
            std::fs::create_dir_all(&destination)?;
            for child in self.list(&source)? {
                let name = child.file_name().ok_or_else(|| {
                    io::Error::new(io::ErrorKind::InvalidInput, "path has no file name")
                })?;
                let child_destination = destination.join(name);
                if self.is_dir(&child) {
                    directories.push((child, child_destination));
                } else {
                    files.push((child, child_destination));
                }
            }
        }

        files
            .into_par_iter()
            .try_for_each(|(source, destination)| self.save_file(&source, &destination))
    }

    fn save_file(&self, from_internal: &Path, to_external: &Path) -> io::Result<()> {
        let bytes = self.read_bytes(from_internal)?;
        if let Some(parent) = to_external.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        // The bytes are already one contiguous buffer, so write them in one call.
        std::fs::write(to_external, bytes.as_ref())
    }

    fn is_dir(&self, path: &Path) -> bool {
        let root = self.root.read().expect("root lock poisoned");
        root.get_directory(path).is_ok()
    }

    /// Clone the shared bytes and drop the tree lock before the caller reads them.
    fn read_bytes(&self, path: &Path) -> io::Result<FileData> {
        let root = self.root.read().expect("root lock poisoned");
        let parent = file_parent(path)?;
        let dir = root.get_directory(parent)?;
        let name = file_name(path)?;
        let file = dir
            .files
            .get(&name)
            .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, "file not found"))?;
        Ok(file.data.read().expect("file data lock poisoned").clone())
    }

    /// Same as [`FileSystem::create`], but the concrete writer can reserve its buffer.
    fn create_writer(&self, path: &Path) -> io::Result<WritableFile> {
        let mut root = self.root.write().expect("root lock poisoned");

        let parent = file_parent(path)?;
        let dir = root.get_directory_mut(parent)?;
        let name = file_name(path)?;

        if dir.subdirs.contains_key(&name) {
            return Err(io::Error::new(
                io::ErrorKind::IsADirectory,
                "path is a directory",
            ));
        }

        // Publish an empty file immediately, matching File::create's truncate. Readers that
        // already cloned the previous bytes keep that snapshot. The writer publishes its buffer
        // into this new Arc when it is dropped, so a second create() cannot be clobbered by an
        // older writer finishing later.
        let data_link = Arc::new(RwLock::new(FileData::new()));
        let writer = WritableFile {
            data: io::Cursor::new(Vec::new()),
            data_link: data_link.clone(),
        };
        dir.files.insert(name, FileEntry { data: data_link });
        Ok(writer)
    }
}

/// Represents the root of the file system.
#[derive(Debug)]
struct Root(Directory);

impl Root {
    /// Traverse the file system to find the directory at the given path.
    fn get_directory(&self, path: impl AsRef<Path>) -> Result<&Directory, io::Error> {
        let path = path.as_ref();
        let mut dir: &Directory = &self.0;
        for name in &self.resolve_path(path)? {
            dir = match dir.subdirs.get(name) {
                Some(subdir) => subdir,
                None => {
                    return Err(io::Error::new(
                        io::ErrorKind::NotFound,
                        "directory not found",
                    ));
                }
            };
        }
        Ok(dir)
    }

    /// Traverse the file system to find the mutable directory at the given path.
    fn get_directory_mut(&mut self, path: impl AsRef<Path>) -> Result<&mut Directory, io::Error> {
        let path = path.as_ref();
        let parts = self.resolve_path(path)?;
        let mut dir: &mut Directory = &mut self.0;
        for name in &parts {
            dir = match dir.subdirs.get_mut(name) {
                Some(subdir) => subdir,
                None => {
                    return Err(io::Error::new(
                        io::ErrorKind::NotFound,
                        "directory not found",
                    ));
                }
            };
        }
        Ok(dir)
    }

    /// Resolve a path to the directory names under the single virtual root.
    ///
    /// `.` is ignored. `..` pops one component and is an error above the root. A leading slash
    /// ([`Component::RootDir`]) or a Windows prefix ([`Component::Prefix`]) restarts at the root,
    /// so absolute and drive-qualified paths share the same tree as their relative tail.
    fn resolve_path(&self, path: &Path) -> Result<Vec<String>, io::Error> {
        let mut part: Vec<String> = Vec::new();
        for component in path.components() {
            match component {
                Component::Normal(component) => {
                    part.push(component.to_string_lossy().into_owned());
                }
                Component::ParentDir => {
                    if part.pop().is_none() {
                        return Err(io::Error::new(
                            io::ErrorKind::NotFound,
                            "root has no parent directory",
                        ));
                    }
                }
                Component::CurDir => {}
                Component::RootDir | Component::Prefix(_) => {
                    part.clear();
                }
            }
        }
        Ok(part)
    }
}

fn canonical_file_path(root: &Root, path: &Path) -> Result<Vec<String>, io::Error> {
    let mut parts = root.resolve_path(file_parent(path)?)?;
    parts.push(file_name(path)?);
    Ok(parts)
}

#[derive(Debug, Default)]
struct Directory {
    subdirs: HashMap<String, Directory>,
    files: HashMap<String, FileEntry>,
}

/// Get the parent directory of a file or directory path.
fn file_parent(path: &Path) -> Result<&Path, io::Error> {
    path.parent()
        .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, "parent directory not found"))
}

fn file_name(path: &Path) -> Result<String, io::Error> {
    path.file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "path has no file name"))
}

#[derive(Debug)]
struct FileEntry {
    /// data is stored as an Arc to allow for multiple readers.
    /// Wrapped in an [`RwLock`] to allow for swapping the value when the Writer is dropped / finished.
    data: Arc<RwLock<FileData>>,
}

impl FileEntry {
    /// Create a new empty file entry.
    fn new() -> Self {
        Self {
            data: Arc::new(RwLock::new(FileData::new())),
        }
    }
}
impl std::fmt::Debug for FileData {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let len = self.0.len();
        f.debug_struct("FileData").field("len", &len).finish()
    }
}

/// A file that is currently being written too. Has a link back to the [`FileData`] so it can
/// swap it whenever the writer is dropped.
struct WritableFile {
    /// The data beeing written to the file
    data: io::Cursor<Vec<u8>>,
    /// links back to the file entry so we can swap the data when the writer is dropped
    data_link: Arc<RwLock<FileData>>,
}

impl WritableFile {
    /// Reserve space for `additional` more bytes so later writes do not reallocate.
    fn reserve_exact(&mut self, additional: usize) -> io::Result<()> {
        self.data
            .get_mut()
            .try_reserve_exact(additional)
            .map_err(|error| io::Error::new(io::ErrorKind::OutOfMemory, error))
    }
}

impl Write for WritableFile {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.data.write(buf)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.data.flush()
    }
}

impl Seek for WritableFile {
    fn seek(&mut self, pos: io::SeekFrom) -> io::Result<u64> {
        self.data.seek(pos)
    }
}

impl Drop for WritableFile {
    // Publish the finished buffer. Shrink it first, outside the lock: a buffer that grew by
    // doubling can retain almost as much unused capacity as it has bytes, for as long as the
    // file stays in the filesystem.
    fn drop(&mut self) {
        let data = core::mem::replace(&mut self.data, io::Cursor::new(Vec::new()));
        let mut bytes = data.into_inner();
        bytes.shrink_to_fit();
        let mut data_link = self.data_link.write().expect("file data lock poisoned");
        *data_link = FileData(Arc::new(bytes));
    }
}

/// Holds the data of a file. Cheap to clone because the data is behind an [`Arc`].
#[derive(Clone)]
struct FileData(Arc<Vec<u8>>);

impl FileData {
    fn new() -> Self {
        Self(Arc::new(Vec::new()))
    }
}

/// this allows us to treat [`FileData`] as a slice of bytes, which is useful for the [`Read`] trait
impl AsRef<[u8]> for FileData {
    fn as_ref(&self) -> &[u8] {
        &self.0
    }
}

impl FileSystem for MemoryFileSystem {
    fn create_dir_all(&self, path: impl AsRef<Path>) -> Result<(), io::Error> {
        let mut root = self.root.write().expect("root lock poisoned");
        let path = path.as_ref();

        // make sure all directories in the path exist
        let parts = root.resolve_path(path)?;
        let mut dir: &mut Directory = &mut root.0;
        for name in parts {
            if dir.files.contains_key(&name) {
                return Err(io::Error::new(
                    io::ErrorKind::AlreadyExists,
                    "a file exists with this name",
                ));
            }
            dir = dir.subdirs.entry(name).or_default();
        }
        Ok(())
    }

    fn list(&self, path: impl AsRef<Path>) -> Result<Vec<PathBuf>, io::Error> {
        let path = path.as_ref();
        // Copy the names, then build the paths after releasing the tree lock. Joining paths
        // allocates, and a writer blocked on this lock cannot start the next file.
        let (parent, names) = {
            let root = self.root.read().expect("root lock poisoned");
            let dir = root.get_directory(path)?;
            let mut names = Vec::with_capacity(dir.subdirs.len() + dir.files.len());
            names.extend(dir.subdirs.keys().cloned());
            names.extend(dir.files.keys().cloned());
            (path.to_path_buf(), names)
        };
        Ok(names.into_iter().map(|name| parent.join(name)).collect())
    }

    fn exists(&self, path: impl AsRef<Path>) -> bool {
        let root = self.root.read().expect("root lock poisoned");
        let path = path.as_ref();

        let Some(parent) = path.parent() else {
            return false;
        };

        // find the directory or return false if it does not exist
        let Some(dir) = root.get_directory(parent).ok() else {
            return false;
        };

        // get file / directory name
        let Ok(name) = file_name(path) else {
            return false;
        };

        // check if it exists as a directory or file
        dir.subdirs.contains_key(&name) || dir.files.contains_key(&name)
    }

    fn open(
        &self,
        path: impl AsRef<Path>,
    ) -> Result<impl BufRead + Seek + Send + 'static, io::Error> {
        let root = self.root.read().expect("root lock poisoned");
        let path = path.as_ref();

        let parent = file_parent(path)?;

        // find the directory
        let dir = root.get_directory(parent)?;

        // get file name
        let name = file_name(path)?;

        // get the file entry
        let file = match dir.files.get(&name) {
            Some(file) => file,
            None => return Err(io::Error::new(io::ErrorKind::NotFound, "file not found")),
        };

        // Snapshot the bytes. Readers keep this Arc after a later create() replaces the file.
        let data = file.data.read().expect("file data lock poisoned").clone();
        Ok(io::Cursor::new(data))
    }

    fn create(&self, path: impl AsRef<Path>) -> Result<impl Write + Seek, io::Error> {
        self.create_writer(path.as_ref())
    }

    fn read_to_string(&self, path: impl AsRef<Path>) -> Result<String, io::Error> {
        let bytes = self.read_bytes(path.as_ref())?;
        // Validate and copy after the tree lock is released. A large text file would otherwise
        // block every other file operation for the whole copy.
        let text = str::from_utf8(bytes.as_ref()).map_err(|error| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("invalid UTF-8: {error}"),
            )
        })?;
        Ok(text.to_string())
    }

    fn remove_file(&self, path: impl AsRef<Path>) -> Result<(), io::Error> {
        let mut root = self.root.write().expect("root lock poisoned");
        let path = path.as_ref();

        let parent = file_parent(path)?;

        // find the directory
        let dir = root.get_directory_mut(parent)?;

        // get file name
        let name = file_name(path)?;

        if dir.files.remove(&name).is_none() {
            if dir.subdirs.contains_key(&name) {
                return Err(io::Error::new(
                    io::ErrorKind::IsADirectory,
                    "path is a directory",
                ));
            }
            return Err(io::Error::new(io::ErrorKind::NotFound, "file not found"));
        }

        Ok(())
    }

    fn remove_dir_all(&self, path: impl AsRef<Path>) -> Result<(), io::Error> {
        let mut root = self.root.write().expect("root lock poisoned");
        let path = path.as_ref();

        let parent = file_parent(path)?;

        // find the parent directory
        let dir = root.get_directory_mut(parent)?;

        // get the dir name
        let name = file_name(path)?;

        dir.subdirs
            .remove(&name)
            .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, "subdir not found"))?;

        Ok(())
    }

    fn file_size(&self, path: impl AsRef<Path>) -> Result<u64, io::Error> {
        let root = self.root.read().expect("root lock poisoned");
        let path = path.as_ref();

        let parent = file_parent(path)?;

        // find the directory
        let dir = root.get_directory(parent)?;

        // get file name
        let name = file_name(path)?;

        // get the file entry
        let file = match dir.files.get(&name) {
            Some(file) => file,
            None => return Err(io::Error::new(io::ErrorKind::NotFound, "file not found")),
        };

        let data = file.data.read().expect("file data lock poisoned");
        Ok(data.0.len() as u64)
    }

    fn copy(&self, from: impl AsRef<Path>, to: impl AsRef<Path>) -> Result<(), io::Error> {
        let mut root = self.root.write().expect("root lock poisoned");
        let from = from.as_ref();
        let to = to.as_ref();

        let from_parent = file_parent(from)?;
        let to_parent = file_parent(to)?;

        // find the from directory
        let from_dir = root.get_directory(from_parent)?;

        // get the from file entry and clone the data
        let from_name = file_name(from)?;
        let from_file = match from_dir.files.get(&from_name) {
            Some(file) => file,
            None => return Err(io::Error::new(io::ErrorKind::NotFound, "file not found")),
        };
        let from_data = from_file
            .data
            .read()
            .expect("file data lock poisoned")
            .clone();

        // find the to directory
        let to_dir = root.get_directory_mut(to_parent)?;

        // get file names
        let to_name = file_name(to)?;
        if to_dir.subdirs.contains_key(&to_name) {
            return Err(io::Error::new(
                io::ErrorKind::IsADirectory,
                "destination is a directory",
            ));
        }
        let to_file = to_dir.files.entry(to_name).or_insert(FileEntry::new());
        // copy the data
        let mut to_data = to_file.data.write().expect("file data lock poisoned");
        *to_data = from_data;

        Ok(())
    }

    fn rename(&self, from: impl AsRef<Path>, to: impl AsRef<Path>) -> Result<(), io::Error> {
        let from = from.as_ref();
        let to = to.as_ref();
        {
            let root = self.root.read().expect("root lock poisoned");
            if canonical_file_path(&root, from)? == canonical_file_path(&root, to)? {
                let parent = file_parent(from)?;
                let dir = root.get_directory(parent)?;
                let name = file_name(from)?;
                if !dir.files.contains_key(&name) {
                    return Err(io::Error::new(io::ErrorKind::NotFound, "file not found"));
                }
                return Ok(());
            }
        }
        self.copy(from, to)?;
        self.remove_file(from)?;
        Ok(())
    }

    #[cfg(feature = "shapefile")]
    fn extract_zip(
        &self,
        archive: impl AsRef<Path>,
        target: impl AsRef<Path>,
    ) -> anyhow::Result<()> {
        use anyhow::Context;
        let file = self.open(&archive).context("opening zip file")?;
        let mut zip_archive = zip::ZipArchive::new(file).context("reading zip archive")?;
        log::info!(
            "Extracting {:?} kB from {}",
            zip_archive.decompressed_size().map(|s| s / 1024),
            archive.as_ref().display()
        );

        for i in 0..zip_archive.len() {
            let mut file = zip_archive
                .by_index(i)
                .with_context(|| format!("get file index {i}"))?;

            if file.is_symlink() {
                log::warn!(
                    "Skipping symlink {} in zip archive as it is not supported",
                    file.name(),
                );
                continue;
            }

            let Some(name) = file.enclosed_name() else {
                log::warn!(
                    "Skipping file {} in zip archive as it is not a valid path",
                    file.name(),
                );
                continue;
            };

            let target_name = target.as_ref().join(&name);

            if file.is_dir() {
                log::debug!("Creating directory {}", target_name.display());
                self.create_dir_all(&target_name)?;
                continue;
            }

            log::debug!("Extracting file {}", name.display());

            // Zip archives often omit directory entries. Create the parents, or `create`
            // fails for a path such as `dir/file.txt`.
            if let Some(parent) = target_name.parent() {
                self.create_dir_all(parent)?;
            }
            let mut output = self.create(&target_name)?;
            std::io::copy(&mut file, &mut output)?;
        }

        Ok(())
    }
}

#[cfg(test)]
mod test {

    use std::io::Read;

    use super::*;

    #[test]
    fn test_resolve_path() {
        let root = Root(Directory::default());
        assert_eq!(root.resolve_path(Path::new("folder")).unwrap(), ["folder"]);
        assert_eq!(
            root.resolve_path(Path::new("folder/folder2")).unwrap(),
            ["folder", "folder2"]
        );
        assert_eq!(
            root.resolve_path(Path::new("folder/folder2/folder3"))
                .unwrap(),
            ["folder", "folder2", "folder3"]
        );
        assert_eq!(
            root.resolve_path(Path::new("folder/../folder2")).unwrap(),
            ["folder2"]
        );
        assert_eq!(
            root.resolve_path(Path::new("./folder/../folder2")).unwrap(),
            ["folder2"]
        );
        assert_eq!(
            root.resolve_path(Path::new("folder/./folder2")).unwrap(),
            ["folder", "folder2"]
        );
        assert_eq!(
            root.resolve_path(Path::new("folder/folder2/./folder3"))
                .unwrap(),
            ["folder", "folder2", "folder3"]
        );
        assert_eq!(
            root.resolve_path(Path::new("folder/folder2/../folder3"))
                .unwrap(),
            ["folder", "folder3"]
        );
        assert_eq!(
            root.resolve_path(Path::new("folder/folder2/../../folder3"))
                .unwrap(),
            ["folder3"]
        );
        assert_eq!(
            root.resolve_path(Path::new("/folder/../folder2")).unwrap(),
            ["folder2"]
        );

        // test error cases
        assert!(root.resolve_path(Path::new("..")).is_err());
        assert!(root.resolve_path(Path::new("../a")).is_err());
        assert!(root.resolve_path(Path::new("folder/../..")).is_err());
        assert!(
            root.resolve_path(Path::new("folder/folder2/../../.."))
                .is_err()
        );
    }

    #[test]
    fn test_file_parent() {
        assert_eq!(file_parent(Path::new("folder")).unwrap(), Path::new(""));
        assert_eq!(
            file_parent(Path::new("folder/folder2")).unwrap(),
            Path::new("folder")
        );
        assert_eq!(
            file_parent(Path::new("folder/folder2/folder3")).unwrap(),
            Path::new("folder/folder2")
        );
        assert_eq!(
            file_parent(Path::new("folder/../folder2")).unwrap(),
            Path::new("folder/..")
        );

        assert_eq!(file_parent(Path::new("./")).unwrap(), Path::new(""));

        // test error cases
        assert!(file_parent(Path::new("/")).is_err());
        assert!(file_parent(Path::new("")).is_err());
    }

    #[test]
    fn paths_without_file_names_return_errors_instead_of_panicking() {
        let fs = MemoryFileSystem::new();
        assert!(!fs.exists("."));
        assert!(matches!(
            fs.create("."),
            Err(error) if error.kind() == io::ErrorKind::InvalidInput
        ));
        assert!(matches!(
            fs.open("."),
            Err(error) if error.kind() == io::ErrorKind::InvalidInput
        ));
        assert_eq!(
            fs.file_size(".").unwrap_err().kind(),
            io::ErrorKind::InvalidInput
        );
    }

    #[test]
    fn test_write_read_to_string_root() {
        let fs = super::MemoryFileSystem::new();
        let path = "test.txt";
        let content = "Hello, World!";

        fs.create(path)
            .unwrap()
            .write_all(content.as_bytes())
            .unwrap();

        let read = fs.read_to_string(path).unwrap();

        assert_eq!(read, content);
    }

    #[test]
    fn test_write_read_to_string_subdir() {
        let fs = super::MemoryFileSystem::new();
        let folder = Path::new("folder");
        fs.create_dir_all(folder).unwrap();
        let path = folder.join("test.txt");
        let content = "Hello, World!";

        fs.create(&path)
            .unwrap()
            .write_all(content.as_bytes())
            .unwrap();

        let read = fs.read_to_string(path).unwrap();

        assert_eq!(read, content);
    }

    #[test]
    fn test_read_string_invalid_utf8() {
        let fs = super::MemoryFileSystem::new();
        let folder = Path::new("folder");
        fs.create_dir_all(folder).unwrap();
        let path = folder.join("invalid.file");
        let content = [0, 1, 2, 3, 4, 5, 6, 255]; // invalid utf8

        fs.create(&path).unwrap().write_all(&content).unwrap();

        let read = fs.read_to_string(path).unwrap_err();
        assert_eq!(read.kind(), io::ErrorKind::InvalidInput);
    }

    #[test]
    fn test_create_open() {
        let fs = super::MemoryFileSystem::new();
        let path = "file.json";
        let content = "contents of the file";

        fs.create(path)
            .unwrap()
            .write_all(content.as_bytes())
            .unwrap();

        let mut read = fs.open(path).unwrap();
        let mut buff = Vec::new();
        assert_eq!(read.read_to_end(&mut buff).unwrap(), content.len());

        assert_eq!(buff, content.as_bytes());
    }

    #[test]
    fn test_create_not_found() {
        let fs = super::MemoryFileSystem::new();
        let folder = Path::new("folder");
        let path = folder.join("nonexistant_subdirectory").join("file.json");

        fs.create_dir_all(folder).unwrap();
        match fs.create(&path) {
            Ok(_) => panic!("file should not exist"),
            Err(e) => assert_eq!(e.kind(), io::ErrorKind::NotFound),
        };
    }

    #[test]
    fn test_file_does_not_exist() {
        let fs = super::MemoryFileSystem::new();
        let path = "test.txt";

        assert!(!fs.exists(path));

        match fs.open(path) {
            Ok(_) => panic!("file should not exist"),
            Err(e) => assert_eq!(e.kind(), io::ErrorKind::NotFound),
        }
    }

    #[test]
    fn test_file_does_not_exist_subdirs() {
        let fs = super::MemoryFileSystem::new();
        let folder = Path::new("folder1/folder2");
        let path = folder.join("nonexistant_subfolder").join("test.txt");

        fs.create_dir_all(folder).unwrap();
        assert!(!fs.exists(&path));

        match fs.open(path) {
            Ok(_) => panic!("file should not exist"),
            Err(e) => assert_eq!(e.kind(), io::ErrorKind::NotFound),
        }
    }

    #[test]
    fn test_create_and_remove_file() {
        let fs = super::MemoryFileSystem::new();
        let path = "test.txt";
        let content = "Hello, World!";

        fs.create(path)
            .unwrap()
            .write_all(content.as_bytes())
            .unwrap();

        assert!(fs.exists(path));

        fs.remove_file(path).unwrap();

        assert!(!fs.exists(path));

        match fs.open(path) {
            Ok(_) => panic!("file should not exist"),
            Err(e) => assert_eq!(e.kind(), io::ErrorKind::NotFound),
        }
    }

    #[test]
    fn test_create_and_list_files_and_folders() {
        let fs = super::MemoryFileSystem::new();
        let folder = Path::new("folder");
        fs.create_dir_all(folder).unwrap();
        let path1 = folder.join("test1.txt");
        let path2 = folder.join("test2.txt");
        let path3 = folder.join("subfolder1");
        let path4 = folder.join("subfolder2");

        fs.create(&path1).unwrap();
        fs.create(&path2).unwrap();
        fs.create_dir_all(&path3).unwrap();
        fs.create_dir_all(&path4).unwrap();

        let files = fs.list(folder).unwrap();
        assert_eq!(files.len(), 4);
        assert!(files.contains(&path1));
        assert!(files.contains(&path2));
        assert!(files.contains(&path3));
        assert!(files.contains(&path4));
    }

    #[test]
    fn test_file_size() {
        let fs = super::MemoryFileSystem::new();
        let path = "test.txt";
        let content = "Hello, World!";

        fs.create(path)
            .unwrap()
            .write_all(content.as_bytes())
            .unwrap();

        let size = fs.file_size(path).unwrap();
        assert_eq!(size, content.len() as u64);
    }

    #[test]
    fn test_copy_file() {
        let fs = super::MemoryFileSystem::new();
        let path1 = "test1.txt";
        let path2 = "test2.txt";
        let content = "Hello, World!";

        fs.create(path1)
            .unwrap()
            .write_all(content.as_bytes())
            .unwrap();

        fs.copy(path1, path2).unwrap();

        let read = fs.read_to_string(path2).unwrap();
        assert_eq!(read, content);
    }

    #[test]
    fn renaming_a_file_onto_itself_keeps_the_contents() {
        let fs = MemoryFileSystem::new();
        fs.create("dir/../file.txt")
            .unwrap()
            .write_all(b"kept")
            .unwrap();

        fs.rename("file.txt", "dir/../file.txt").unwrap();

        assert_eq!(fs.read_to_string("file.txt").unwrap(), "kept");
        assert!(fs.rename("missing.txt", "missing.txt").is_err());
    }

    #[test]
    fn create_truncates_before_the_writer_is_dropped() {
        let fs = MemoryFileSystem::new();
        fs.create("file.txt").unwrap().write_all(b"old").unwrap();

        let mut reader = fs.open("file.txt").unwrap();
        let writer = fs.create("file.txt").unwrap();
        assert_eq!(fs.read_to_string("file.txt").unwrap(), "");

        let mut previous = String::new();
        reader.read_to_string(&mut previous).unwrap();
        assert_eq!(previous, "old");
        drop(writer);
        assert_eq!(fs.read_to_string("file.txt").unwrap(), "");
    }

    #[test]
    fn a_file_and_a_directory_cannot_share_a_name() {
        let fs = MemoryFileSystem::new();
        fs.create_dir_all("folder").unwrap();
        match fs.create("folder") {
            Ok(_) => panic!("directory should not be opened as a file"),
            Err(error) => assert_eq!(error.kind(), io::ErrorKind::IsADirectory),
        }
        assert_eq!(
            fs.remove_file("folder").unwrap_err().kind(),
            io::ErrorKind::IsADirectory
        );

        fs.create("file.txt").unwrap().write_all(b"x").unwrap();
        assert_eq!(
            fs.create_dir_all("file.txt/child").unwrap_err().kind(),
            io::ErrorKind::AlreadyExists
        );
        fs.create_dir_all("dest").unwrap();
        assert_eq!(
            fs.copy("file.txt", "dest").unwrap_err().kind(),
            io::ErrorKind::IsADirectory
        );
    }

    #[test]
    fn absolute_and_relative_paths_share_the_single_root() {
        let fs = MemoryFileSystem::new();
        fs.create_dir_all("/folder").unwrap();
        fs.create("/folder/file.txt")
            .unwrap()
            .write_all(b"x")
            .unwrap();
        assert_eq!(fs.read_to_string("folder/file.txt").unwrap(), "x");
    }

    #[cfg(windows)]
    #[test]
    fn windows_prefixes_resolve_to_the_relative_tail() {
        let root = Root(Directory::default());
        assert_eq!(
            root.resolve_path(Path::new(r"C:\folder\file.txt")).unwrap(),
            ["folder", "file.txt"]
        );
        assert_eq!(
            root.resolve_path(Path::new(r"C:\folder\..\other")).unwrap(),
            ["other"]
        );

        let fs = MemoryFileSystem::new();
        fs.create_dir_all(r"D:\maps\in").unwrap();
        fs.create(r"D:\maps\in\tile.txt")
            .unwrap()
            .write_all(b"xyz")
            .unwrap();
        assert_eq!(fs.read_to_string(r"maps\in\tile.txt").unwrap(), "xyz");
    }

    #[test]
    fn save_to_disk_writes_a_directory_tree() {
        let dir = std::env::temp_dir().join(format!("pullauta-memfs-tree-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let fs = MemoryFileSystem::new();
        fs.create_dir_all("tree/sub").unwrap();
        fs.create("tree/sub/leaf.txt")
            .unwrap()
            .write_all(b"leaf")
            .unwrap();
        fs.create("tree/other.txt")
            .unwrap()
            .write_all(b"other")
            .unwrap();
        let tree = dir.join("tree");
        fs.save_to_disk("tree", &tree).unwrap();
        assert_eq!(
            std::fs::read(tree.join("sub").join("leaf.txt")).unwrap(),
            b"leaf"
        );
        assert_eq!(std::fs::read(tree.join("other.txt")).unwrap(), b"other");

        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[cfg(windows)]
    #[test]
    fn load_and_save_round_trip_windows_absolute_paths() {
        let dir = std::env::temp_dir().join(format!("pullauta-memfs-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let source = dir.join("tile.txt");
        std::fs::write(&source, b"xyz").unwrap();

        let fs = MemoryFileSystem::new();
        let internal = Path::new(r"D:\maps\in\tile.txt");
        fs.load_from_disk(&source, internal).unwrap();
        assert_eq!(fs.read_to_string(internal).unwrap(), "xyz");

        let saved = dir.join("nested").join("saved.txt");
        fs.save_to_disk(internal, &saved).unwrap();
        assert_eq!(std::fs::read(&saved).unwrap(), b"xyz");

        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[cfg(feature = "shapefile")]
    #[test]
    fn extract_zip_creates_missing_parent_directories() {
        let mut cursor = io::Cursor::new(Vec::new());
        {
            let mut zip = zip::ZipWriter::new(&mut cursor);
            zip.start_file(
                "nested/dir/file.txt",
                zip::write::SimpleFileOptions::default(),
            )
            .unwrap();
            zip.write_all(b"hello").unwrap();
            zip.finish().unwrap();
        }

        let fs = MemoryFileSystem::new();
        fs.create("archive.zip")
            .unwrap()
            .write_all(cursor.get_ref())
            .unwrap();
        fs.extract_zip("archive.zip", "out").unwrap();
        assert_eq!(
            fs.read_to_string("out/nested/dir/file.txt").unwrap(),
            "hello"
        );
    }
}
