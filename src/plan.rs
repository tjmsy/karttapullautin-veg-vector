//! This module contains logic for planning the processing execution.

use std::path::Path;
use std::path::PathBuf;

use anyhow::Context;
use rstar::{AABB, RTree, RTreeObject};
use rustc_hash::FxHashMap as HashMap;
use rustc_hash::FxHashSet as HashSet;
use web_time::Instant;

#[cfg(not(target_family = "wasm"))]
use rayon::prelude::*;

use crate::io::fs::FileSystem;

pub struct Plan {
    input_files: Vec<InputFile>,
    files_to_process: Vec<InputFileIndex>,
    mapping: HashMap<InputFileIndex, HashSet<InputFileIndex>>,
}

#[derive(Default)]
pub(crate) struct PlanSelection<'a> {
    pub input_paths: Option<&'a [PathBuf]>,
    pub targets: Option<&'a [&'a str]>,
}

pub struct InputFile {
    /// Path of the input LAS/LAZ file
    pub path: PathBuf,
    /// Path of the output PNG
    pub output_path: PathBuf,

    /// Path of the temporary .xyz.bin file to store points in
    pub staging_path: PathBuf,

    /// The header read from the input file
    pub header: Header,
}

#[derive(Debug, Default, Clone, Copy, Eq, PartialEq, Hash)]
pub struct InputFileIndex(usize);

impl Plan {
    pub fn new_from_input_files<F: FileSystem + Send + Clone + 'static>(
        fs: F,
        input_folder: &str,
        output_folder: &str,
        staging_folder: &Path,
        padding: f64,
    ) -> anyhow::Result<Self> {
        Self::build(
            fs,
            input_folder,
            output_folder,
            staging_folder,
            padding,
            PlanSelection::default(),
            |fs, paths, output, staging| {
                paths
                    .into_iter()
                    .map(|path| read_input_file(fs, path, output, staging))
                    .collect()
            },
        )
    }

    pub(crate) fn new_from_input_files_with_threads<
        F: FileSystem + Send + Sync + Clone + 'static,
    >(
        fs: F,
        input_folder: &str,
        output_folder: &str,
        staging_folder: &Path,
        padding: f64,
        header_threads: usize,
        selection: PlanSelection<'_>,
    ) -> anyhow::Result<Self> {
        Self::build(
            fs,
            input_folder,
            output_folder,
            staging_folder,
            padding,
            selection,
            |fs, paths, output, staging| {
                read_input_files(fs, paths, output, staging, header_threads)
            },
        )
    }

    fn build<F: FileSystem>(
        fs: F,
        input_folder: &str,
        output_folder: &str,
        staging_folder: &Path,
        padding: f64,
        selection: PlanSelection<'_>,
        read_headers: impl FnOnce(&F, Vec<PathBuf>, &str, &Path) -> anyhow::Result<Vec<InputFile>>,
    ) -> anyhow::Result<Self> {
        let started = Instant::now();
        let laz_files = match selection.input_paths {
            Some(paths) => filter_las_files(paths.iter().cloned())?,
            None => discover_las_files(&fs, input_folder)?,
        };
        let discovery_time = started.elapsed();
        log::info!("Reading headers for {} input files", laz_files.len());
        let started = Instant::now();
        let input_files = read_headers(&fs, laz_files, output_folder, staging_folder)?;
        let header_time = started.elapsed();

        // Existing outputs do not need a target mapping, but their inputs can
        // still supply neighboring points to unfinished targets.
        let started = Instant::now();
        let mut files_to_process: Vec<InputFileIndex> = Vec::with_capacity(input_files.len());
        for (i, input_file) in input_files.iter().enumerate() {
            if !fs.exists(&input_file.output_path) {
                files_to_process.push(InputFileIndex(i));
            }
        }
        let output_check_time = started.elapsed();
        let started = Instant::now();
        let pending_count = files_to_process.len();
        let mut plan = Self {
            input_files,
            files_to_process,
            mapping: HashMap::default(),
        };
        if let Some(targets) = selection.targets {
            plan.retain_targets(targets)?;
        }
        let mut pending = vec![false; plan.input_files.len()];
        for index in &plan.files_to_process {
            pending[index.0] = true;
        }
        plan.mapping = mapping_from_headers(&plan.input_files, padding, &pending);
        let neighbor_time = started.elapsed();

        log::info!(
            "[batch startup] discovery_ms={} headers_ms={} output_check_ms={} neighbors_ms={}",
            discovery_time.as_millis(),
            header_time.as_millis(),
            output_check_time.as_millis(),
            neighbor_time.as_millis(),
        );
        log::info!(
            "Found {} input files, {} of which need to be processed",
            plan.input_files.len(),
            pending_count
        );

        Ok(plan)
    }

    pub fn get_input_file(&self, index: InputFileIndex) -> &InputFile {
        &self.input_files[index.0]
    }

    pub fn input_files(&self) -> &[InputFile] {
        &self.input_files
    }

    pub fn files_to_process(&self) -> &[InputFileIndex] {
        &self.files_to_process
    }

    /// Check operational limits on targets and the sources selected for their extraction.
    pub(crate) fn validate_input_headers(&self, max_extent: f64) -> anyhow::Result<()> {
        let mut required = vec![false; self.input_files.len()];
        for (target, sources) in &self.mapping {
            required[target.0] = true;
            for source in sources {
                required[source.0] = true;
            }
        }
        for (input, required) in self.input_files.iter().zip(required) {
            if !required {
                continue;
            }
            input
                .header
                .bounds
                .validate(max_extent)
                .with_context(|| format!("validating LAS header for {}", input.path.display()))?;
            anyhow::ensure!(
                input
                    .header
                    .xy_quantization
                    .iter()
                    .all(|step| step.is_finite()),
                "invalid LAS XY coordinate resolution for {}",
                input.path.display()
            );
        }
        Ok(())
    }

    /// Keep all LAS/LAZ sources available for extraction, but produce only the requested sheets.
    pub(crate) fn retain_targets(&mut self, names: &[&str]) -> anyhow::Result<()> {
        anyhow::ensure!(!names.is_empty(), "batch target list is empty");
        let mut targets = HashSet::default();
        for name in names {
            anyhow::ensure!(targets.insert(*name), "duplicate batch target: {name}");
        }
        let mut outputs = HashSet::default();
        let mut selected = HashSet::default();
        for (index, input) in self.input_files.iter().enumerate() {
            anyhow::ensure!(
                outputs.insert(input.output_path.to_string_lossy().to_lowercase()),
                "LAS/LAZ inputs share an output name: {}",
                input.output_path.display()
            );
            if let Some(name) = input.path.file_name().and_then(|name| name.to_str())
                && targets.remove(name)
            {
                selected.insert(InputFileIndex(index));
            }
        }
        anyhow::ensure!(
            targets.is_empty(),
            "batch targets not found in LAS/LAZ input: {}",
            names
                .iter()
                .copied()
                .filter(|name| targets.contains(name))
                .collect::<Vec<_>>()
                .join(", ")
        );
        self.files_to_process
            .retain(|index| selected.contains(index));
        self.mapping.retain(|index, _| selected.contains(index));
        Ok(())
    }

    pub fn naive_planner(&self) -> Box<dyn Planner> {
        Box::new(NaivePlanner::new(self.mapping.clone()))
    }
    pub fn extract_once_planner(&self) -> Box<dyn Planner> {
        Box::new(ExtractOncePlanner::new(self.mapping.clone()))
    }
}

/// List LAS/LAZ inputs in a stable order and check for conflicting output names.
fn discover_las_files(fs: &impl FileSystem, folder: &str) -> anyhow::Result<Vec<PathBuf>> {
    filter_las_files(fs.list(folder).context("listing input files")?)
}

fn filter_las_files(paths: impl IntoIterator<Item = PathBuf>) -> anyhow::Result<Vec<PathBuf>> {
    let mut paths: Vec<_> = paths
        .into_iter()
        .filter(|path| {
            path.extension()
                .and_then(|extension| extension.to_str())
                .is_some_and(|extension| {
                    extension.eq_ignore_ascii_case("las") || extension.eq_ignore_ascii_case("laz")
                })
        })
        .collect();
    paths.sort();
    let mut outputs = HashMap::default();
    for path in &paths {
        let name = path.file_name().context("input filename")?;
        let output = PathBuf::from(name).with_extension("png");
        let key = output.to_string_lossy().to_lowercase();
        if let Some(previous) = outputs.insert(key, path) {
            anyhow::bail!(
                "LAS/LAZ inputs share an output name: {} and {}",
                previous.display(),
                path.display()
            );
        }
    }
    Ok(paths)
}

/// Read independent headers concurrently for larger disk-backed batches. Keep
/// the results in discovery order, including the first error we report.
fn read_input_files<F: FileSystem + Sync>(
    fs: &F,
    paths: Vec<PathBuf>,
    output_folder: &str,
    staging_folder: &Path,
    header_threads: usize,
) -> anyhow::Result<Vec<InputFile>> {
    #[cfg(target_family = "wasm")]
    let _ = header_threads;
    #[cfg(not(target_family = "wasm"))]
    if header_threads > 1 && paths.len() >= 64 && !fs.keeps_files_in_memory() {
        match rayon::ThreadPoolBuilder::new()
            .num_threads(header_threads)
            .build()
        {
            Ok(pool) => {
                let results: Vec<_> = pool.install(|| {
                    paths
                        .into_par_iter()
                        .map(|path| read_input_file(fs, path, output_folder, staging_folder))
                        .collect()
                });
                return results.into_iter().collect();
            }
            Err(error) => {
                log::warn!("Cannot start header read workers; reading sequentially: {error}")
            }
        }
    }

    paths
        .into_iter()
        .map(|path| read_input_file(fs, path, output_folder, staging_folder))
        .collect()
}

fn read_input_file(
    fs: &impl FileSystem,
    path: PathBuf,
    output_folder: &str,
    staging_folder: &Path,
) -> anyhow::Result<InputFile> {
    let name = path.file_name().context("input filename")?;
    let output_path = PathBuf::from(output_folder)
        .join(name)
        .with_extension("png");
    let staging_path = staging_folder.join(name).with_extension("xyz.bin");
    // A public LAS header is a few hundred bytes. Avoid filling the large
    // streaming buffer used when reading point data.
    let mut file = fs
        .open_with_buffer_capacity(&path, 4096)
        .with_context(|| format!("opening {}", path.display()))?;
    let header: Header = las::raw::Header::read_from(&mut file)
        .with_context(|| format!("reading LAS header for {}", path.display()))?
        .into();
    header
        .bounds
        .validate(f64::MAX)
        .with_context(|| format!("validating LAS header for {}", path.display()))?;
    log::debug!(
        "Reading file header: {:?} -> {:?}",
        path.file_name(),
        header
    );
    Ok(InputFile {
        path,
        output_path,
        staging_path,
        header,
    })
}

struct IndexedBounds {
    index: usize,
    envelope: AABB<[f64; 2]>,
}

impl RTreeObject for IndexedBounds {
    type Envelope = AABB<[f64; 2]>;

    fn envelope(&self) -> Self::Envelope {
        self.envelope
    }
}

fn envelope(bounds: &Rect) -> AABB<[f64; 2]> {
    AABB::from_corners([bounds.minx, bounds.miny], [bounds.maxx, bounds.maxy])
}

/// Create a mapping of which files are dependent on which other files, based on their headers and a padding value.
fn mapping_from_headers(
    headers: &[InputFile],
    padding: f64,
    targets: &[bool],
) -> HashMap<InputFileIndex, HashSet<InputFileIndex>> {
    let mut mapping: HashMap<InputFileIndex, HashSet<InputFileIndex>> = HashMap::default();
    let Some(last_target) = targets.iter().rposition(|&target| target) else {
        return mapping;
    };

    let index = RTree::bulk_load(
        headers
            .iter()
            .enumerate()
            .map(|(index, input)| IndexedBounds {
                index,
                envelope: envelope(&input.header.bounds),
            })
            .collect(),
    );
    // Preserve the original pair order and strict overlap test.
    for (i, ih) in headers.iter().enumerate().take(last_target + 1) {
        if targets[i] {
            mapping.entry(InputFileIndex(i)).or_default();
        }
        let padded_bounds = ih.header.bounds.expand(padding);
        let mut candidates: Vec<_> = index
            .locate_in_envelope_intersecting(&envelope(&padded_bounds))
            .map(|entry| entry.index)
            .filter(|&j| j > i && (targets[i] || targets[j]))
            .collect();
        candidates.sort_unstable();
        for j in candidates {
            if headers[j].header.bounds.overlaps(&padded_bounds) {
                if targets[i] {
                    mapping
                        .entry(InputFileIndex(i))
                        .or_default()
                        .insert(InputFileIndex(j));
                }
                if targets[j] {
                    mapping
                        .entry(InputFileIndex(j))
                        .or_default()
                        .insert(InputFileIndex(i));
                }
            }
        }
    }
    mapping
}

/// Represents the header of the input file.
#[derive(Debug)]
pub struct Header {
    pub bounds: Rect,
    pub xy_quantization: [f64; 2],
    #[allow(unused)]
    pub n_points: u32,
}

impl From<las::raw::Header> for Header {
    fn from(value: las::raw::Header) -> Self {
        Self {
            bounds: Rect::new(value.min_x, value.min_y, value.max_x, value.max_y),
            xy_quantization: [value.x_scale_factor.abs(), value.y_scale_factor.abs()],
            n_points: value.number_of_point_records,
        }
    }
}

/// Represents an operation that needs to be performed in order to process the input files. This is
/// generated by the `Planner` and executed by the `Performer`.
#[derive(Debug)]
pub enum Operation {
    /// Load and extract a file into the file(s) specified.
    /// The performer is required to respect the padding value (global),
    /// and put all points that are within the padding area into the respective
    /// destination files.
    Extract {
        from: InputFileIndex,
        to: Vec<InputFileIndex>,
    },
    /// This indicates that the tile can be processed, eg. it has been filled with all points
    /// from neighboring tiles (using `Extract` operations).
    Process { tile: InputFileIndex },
}

pub trait Planner {
    /// Get the next operation(s) to perform, if any. If it returns `None`, the processing is done.
    fn next_operation(&mut self) -> Option<Vec<Operation>>;
}

pub struct NaivePlanner {
    mapping: HashMap<InputFileIndex, HashSet<InputFileIndex>>,
}

impl NaivePlanner {
    fn new(mapping: HashMap<InputFileIndex, HashSet<InputFileIndex>>) -> Self {
        Self { mapping }
    }
}
impl Planner for NaivePlanner {
    fn next_operation(&mut self) -> Option<Vec<Operation>> {
        // take the first key and process it
        let &i = self.mapping.keys().next()?;

        // construct operations to perform:
        let mut ops = Vec::new();

        // we need to extract from the tile itself to the tile
        ops.push(Operation::Extract {
            from: i,
            to: vec![i],
        });

        // for each of our dependencies, extract from it to the tile itself (but not to any other
        // tiles that also depend on it, which is what the `ExtractOncePlanner` does)
        if let Some(deps) = self.mapping.remove(&i) {
            for dep in deps {
                ops.push(Operation::Extract {
                    from: dep,
                    to: vec![i],
                });
            }
        }

        // now we can process the tile i
        ops.push(Operation::Process { tile: i });

        Some(ops)
    }
}

struct ExtractOncePlanner {
    mapping: HashMap<InputFileIndex, HashSet<InputFileIndex>>,
}

impl ExtractOncePlanner {
    fn new(mut mapping: HashMap<InputFileIndex, HashSet<InputFileIndex>>) -> Self {
        // for the logic we need every

        for (key, value) in mapping.iter_mut() {
            // also include the tile itself as a dependency, since we also need to extract it to
            // itself in order to process it
            value.insert(*key);
        }
        Self { mapping }
    }
}
impl Planner for ExtractOncePlanner {
    fn next_operation(&mut self) -> Option<Vec<Operation>> {
        // Point-count weighting could improve this heuristic, but needs representative runtime measurements.
        // For now, take the file with the fewest dependencies.
        let i = self
            .mapping
            .iter()
            .min_by_key(|(_, deps)| deps.len())
            .map(|(&i, _)| i)?;
        let deps = self.mapping.remove(&i)?;

        // mapping is tile -> who should extract to _me_ for me to be able to process

        // construct operations to perform:
        let mut ops = Vec::new();

        // first extract all our dependencies to the ones that depend on them (including the tile itself)
        for dep in deps {
            // The selected tile was removed from the map, but it also needs each dependency.
            let mut to = vec![i];

            // we need to extract from dep to everyone that depends on dep
            for (j, tile) in self.mapping.iter_mut() {
                // depends on dep? (also remove if exists)
                if tile.remove(&dep) {
                    // yes - we should extract into this one
                    to.push(*j);
                }
            }

            ops.push(Operation::Extract { from: dep, to });
        }

        // now we can process the tile
        ops.push(Operation::Process { tile: i });

        Some(ops)
    }
}

/// A simple rectangle struct to represent a rectangle in 2D space.
#[derive(Debug, Clone)]
pub struct Rect {
    pub minx: f64,
    pub miny: f64,
    pub maxx: f64,
    pub maxy: f64,
}

impl Rect {
    pub fn new(minx: f64, miny: f64, maxx: f64, maxy: f64) -> Self {
        Self {
            minx,
            miny,
            maxx,
            maxy,
        }
    }

    /// Expand the rectangle by a given padding value in all directions.
    pub fn expand(&self, padding: f64) -> Self {
        Self {
            minx: self.minx - padding,
            miny: self.miny - padding,
            maxx: self.maxx + padding,
            maxy: self.maxy + padding,
        }
    }

    pub(crate) fn expected_points(&self, padding: f64, quantization: [f64; 2]) -> Self {
        let margin = |min: f64, max: f64, step: f64| {
            padding + step + 8.0 * f64::EPSILON * min.abs().max(max.abs())
        };
        let x = margin(self.minx, self.maxx, quantization[0]);
        let y = margin(self.miny, self.maxy, quantization[1]);
        Self::new(self.minx - x, self.miny - y, self.maxx + x, self.maxy + y)
    }

    pub(crate) fn validate(&self, max_extent: f64) -> anyhow::Result<()> {
        let width = self.maxx - self.minx;
        let height = self.maxy - self.miny;
        anyhow::ensure!(
            width.is_finite() && height.is_finite() && width >= 0.0 && height >= 0.0,
            "invalid XY bounds {self:?}"
        );
        anyhow::ensure!(
            width <= max_extent && height <= max_extent,
            "XY bounds {self:?} span {width} x {height}, exceeding the extent limit {max_extent}"
        );
        Ok(())
    }

    /// Check if this rectangle overlaps with another rectangle.
    pub fn overlaps(&self, other: &Rect) -> bool {
        other.maxx > self.minx
            && other.minx < self.maxx
            && other.maxy > self.miny
            && other.miny < self.maxy
    }

    /// Check if point is within the rectangle (excluding the boundary).
    pub fn contains(&self, x: f64, y: f64) -> bool {
        x > self.minx && x < self.maxx && y > self.miny && y < self.maxy
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spatial_mapping_matches_pairwise_overlap() {
        let mut seed = 17_u64;
        let mut random = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((seed >> 33) % 1000) as f64
        };
        let mut bounds = vec![
            Rect::new(0.0, 0.0, 10.0, 10.0),
            Rect::new(10.0, 0.0, 20.0, 10.0),
            Rect::new(11.0, 0.0, 21.0, 10.0),
            Rect::new(5.0, 5.0, 5.0, 5.0),
        ];
        for _ in 0..250 {
            let x = random();
            let y = random();
            bounds.push(Rect::new(x, y, x + random() / 20.0, y + random() / 20.0));
        }
        let inputs: Vec<_> = bounds
            .iter()
            .enumerate()
            .map(|(i, bounds)| InputFile {
                path: PathBuf::from(format!("{i}.las")),
                output_path: PathBuf::new(),
                staging_path: PathBuf::new(),
                header: Header {
                    bounds: bounds.clone(),
                    xy_quantization: [0.0; 2],
                    n_points: 0,
                },
            })
            .collect();
        for padding in [0.0, 1.0, 40.0] {
            let mut expected: HashMap<InputFileIndex, HashSet<InputFileIndex>> = HashMap::default();
            for (i, a) in bounds.iter().enumerate() {
                expected.entry(InputFileIndex(i)).or_default();
                for (j, b) in bounds.iter().enumerate().skip(i + 1) {
                    if b.overlaps(&a.expand(padding)) {
                        expected
                            .entry(InputFileIndex(i))
                            .or_default()
                            .insert(InputFileIndex(j));
                        expected
                            .entry(InputFileIndex(j))
                            .or_default()
                            .insert(InputFileIndex(i));
                    }
                }
            }
            assert_eq!(
                mapping_from_headers(&inputs, padding, &vec![true; inputs.len()]),
                expected
            );
            let targets: Vec<_> = (0..inputs.len()).map(|i| i % 7 == 0).collect();
            expected.retain(|index, _| targets[index.0]);
            assert_eq!(mapping_from_headers(&inputs, padding, &targets), expected);
        }
        assert!(mapping_from_headers(&[], 1.0, &[]).is_empty());
    }

    #[test]
    fn discovery_accepts_uppercase_extensions_and_rejects_output_collisions() {
        use crate::io::fs::memory::MemoryFileSystem;

        let fs = MemoryFileSystem::new();
        fs.create_dir_all("input").unwrap();
        for path in ["input/b.LAZ", "input/a.las", "input/notes.txt"] {
            drop(fs.create(path).unwrap());
        }
        assert_eq!(
            discover_las_files(&fs, "input").unwrap(),
            [PathBuf::from("input/a.las"), PathBuf::from("input/b.LAZ")]
        );
        drop(fs.create("input/A.LAZ").unwrap());
        let error = discover_las_files(&fs, "input").unwrap_err();
        assert!(error.to_string().contains("share an output name"));
    }

    #[derive(Debug, PartialEq, Eq)]
    struct OperationSummary {
        extract_counts: HashMap<(InputFileIndex, InputFileIndex), u32>,
        processed_tiles: HashMap<InputFileIndex, InputFileIndex>,
    }

    fn convert(
        mapping: HashMap<usize, HashSet<usize>>,
    ) -> HashMap<InputFileIndex, HashSet<InputFileIndex>> {
        mapping
            .into_iter()
            .map(|(k, v)| {
                (
                    InputFileIndex(k),
                    v.into_iter().map(InputFileIndex).collect(),
                )
            })
            .collect()
    }

    fn summarize_operations(mut planner: impl Planner) -> OperationSummary {
        // keep track of how many times we extract from each tile to each tile
        let mut extract_counts: HashMap<(InputFileIndex, InputFileIndex), u32> = HashMap::default();
        let mut processed_tiles: HashMap<InputFileIndex, InputFileIndex> = HashMap::default();
        while let Some(next_ops) = planner.next_operation() {
            for op in next_ops {
                match op {
                    Operation::Extract { from, to } => {
                        for to_i in to {
                            *extract_counts.entry((from, to_i)).or_default() += 1;
                        }
                    }
                    Operation::Process { tile } => {
                        processed_tiles.entry(tile).or_default().0 += 1;
                    }
                }
            }
        }

        OperationSummary {
            extract_counts,
            processed_tiles,
        }
    }

    #[test]
    fn test_planning_single() {
        let mapping = HashMap::from_iter([(0, HashSet::default())]);
        let mapping = convert(mapping);

        let ops1 = summarize_operations(NaivePlanner::new(mapping.clone()));
        let ops2 = summarize_operations(ExtractOncePlanner::new(mapping));
        assert_eq!(ops1, ops2);
    }

    #[test]
    fn target_selection_keeps_extraction_from_unselected_neighbours() {
        let input_files = ["target", "context"]
            .into_iter()
            .map(|name| InputFile {
                path: PathBuf::from(format!("input/{name}.las")),
                output_path: PathBuf::from(format!("output/{name}.png")),
                staging_path: PathBuf::from(format!("staging/{name}.xyz.bin")),
                header: Header {
                    bounds: Rect::new(0.0, 0.0, 1.0, 1.0),
                    xy_quantization: [0.001; 2],
                    n_points: 1,
                },
            })
            .collect();
        let mut plan = Plan {
            input_files,
            files_to_process: vec![InputFileIndex(0), InputFileIndex(1)],
            mapping: convert(HashMap::from_iter([
                (0, HashSet::from_iter([1])),
                (1, HashSet::from_iter([0])),
            ])),
        };
        assert!(plan.retain_targets(&["missing.las"]).is_err());
        plan.retain_targets(&["target.las"]).unwrap();
        assert_eq!(plan.files_to_process(), &[InputFileIndex(0)]);
        let ops = summarize_operations(ExtractOncePlanner::new(plan.mapping));
        assert_eq!(
            ops.extract_counts,
            HashMap::from_iter([
                ((InputFileIndex(0), InputFileIndex(0)), 1),
                ((InputFileIndex(1), InputFileIndex(0)), 1),
            ])
        );
    }

    #[test]
    fn test_planning_1() {
        let mapping = HashMap::from_iter([
            (0, vec![1, 2].into_iter().collect()),
            (1, vec![2].into_iter().collect()),
            (2, HashSet::default()),
        ]);
        let mapping = convert(mapping);

        let ops1 = summarize_operations(NaivePlanner::new(mapping.clone()));
        let ops2 = summarize_operations(ExtractOncePlanner::new(mapping));
        assert_eq!(ops1, ops2);
    }

    #[test]
    fn test_planning_big() {
        // {1: {0, 3, 5, 6, 2}, 6: {7, 5, 1, 8, 2}, 4: {9, 7, 3, 5, 11}, 0: {5, 3, 1}, 8: {11, 7, 5, 12, 6}, 12: {11, 7, 14, 8, 13}, 11: {7, 14, 10, 13, 9, 12, 8, 4}, 14: {11, 13, 12}, 10: {9, 11, 13}, 5: {0, 7, 3, 6, 2, 1, 8, 4}, 3: {0, 7, 5, 1, 4}, 9: {11, 7, 10, 4, 13}, 7: {11, 3, 6, 9, 5, 12, 8, 4}, 2: {6, 5, 1}, 13: {9, 11, 12, 10, 14}}

        let mapping = HashMap::from_iter([
            (0, vec![5, 3, 1].into_iter().collect()),
            (1, vec![0, 3, 5, 6, 2].into_iter().collect()),
            (2, vec![6, 5, 1].into_iter().collect()),
            (3, vec![0, 7, 5, 1, 4].into_iter().collect()),
            (4, vec![9, 7, 3, 5, 11].into_iter().collect()),
            (5, vec![0, 7, 3, 6, 2, 1, 8, 4].into_iter().collect()),
            (6, vec![7, 5, 1].into_iter().collect()),
            (7, vec![11, 3, 6, 9, 5, 12, 8, 4].into_iter().collect()),
            (8, vec![11, 7, 5, 12, 6].into_iter().collect()),
            (9, vec![11, 7, 10, 4, 13].into_iter().collect()),
            (10, vec![9, 11, 13].into_iter().collect()),
            (11, vec![7, 14, 10, 13, 9, 12, 8, 4].into_iter().collect()),
            (12, vec![11, 7, 14, 8, 13].into_iter().collect()),
            (13, vec![9, 11, 12, 10, 14].into_iter().collect()),
            (14, vec![11, 13, 12].into_iter().collect()),
        ]);
        let mapping = convert(mapping);

        let ops1 = summarize_operations(NaivePlanner::new(mapping.clone()));
        let ops2 = summarize_operations(ExtractOncePlanner::new(mapping));
        assert_eq!(ops1, ops2);
    }
}
