use log::debug;
use log::info;
use pullauta::config::Config;
use pullauta::io::fs::FileSystem;
use pullauta::io::fs::memory::MemoryFileSystem;
use rayon::prelude::*;
use std::env;
use std::fs;
use std::path::Path;
use std::path::PathBuf;
use std::sync::Arc;

#[cfg(not(target_family = "wasm"))]
fn parse_vectortile_args(
    args: &[String],
) -> Result<(PathBuf, PathBuf, pullauta::vectortiles::BuildOptions), String> {
    fn value<'a>(args: &'a [String], name: &str) -> Result<Option<&'a str>, String> {
        let Some(index) = args.iter().position(|arg| arg == name) else {
            return Ok(None);
        };
        args.get(index + 1)
            .map(|value| Some(value.as_str()))
            .ok_or_else(|| format!("{name} needs a value"))
    }

    fn parse<T>(args: &[String], name: &str) -> Result<Option<T>, String>
    where
        T: std::str::FromStr,
        T::Err: std::fmt::Display,
    {
        value(args, name)?
            .map(|value| {
                value
                    .parse()
                    .map_err(|error| format!("invalid value for {name}: {error}"))
            })
            .transpose()
    }

    let mut positional = Vec::new();
    let mut index = 0;
    while index < args.len() {
        match args[index].as_str() {
            "--threads"
            | "--crs"
            | "--overview-zoom"
            | "--tile-owner"
            | "--grid-alignment"
            | "--raster-strip-rows"
            | "--raster-strip-cache" => {
                if index + 1 >= args.len() {
                    return Err(format!("{} needs a value", args[index]));
                }
                index += 2;
            }
            "--vegetation-only" | "--no-tile-files" => index += 1,
            argument if argument.starts_with("--") => {
                return Err(format!("unknown option: {argument}"));
            }
            _ => {
                positional.push(PathBuf::from(&args[index]));
                index += 1;
            }
        }
    }
    if positional.len() != 2 {
        return Err("expected a run folder and an output folder".to_string());
    }

    let threads = parse(args, "--threads")?.unwrap_or(2);
    let crs = value(args, "--crs")?
        .map(|value| {
            pullauta::vectortiles::project::Crs::parse(value)
                .map_err(|error| format!("--crs: {error}"))
        })
        .transpose()?
        .unwrap_or_default();
    let overview_zoom = value(args, "--overview-zoom")?
        .map(|value| {
            if value == "none" {
                Ok(None)
            } else {
                value
                    .parse::<u8>()
                    .map(Some)
                    .map_err(|error| format!("invalid value for --overview-zoom: {error}"))
            }
        })
        .transpose()?
        .unwrap_or(Some(13));
    let tile_owner = value(args, "--tile-owner")?
        .map(|value| {
            value
                .parse::<pullauta::vectortiles::tiler::TileOwner>()
                .map_err(|error| format!("--tile-owner: {error}"))
        })
        .transpose()?;
    let grid_alignment = parse::<usize>(args, "--grid-alignment")?.unwrap_or(1);
    if !matches!(grid_alignment, 1 | 3) {
        return Err("--grid-alignment must be 1 or 3".to_string());
    }
    let raster_strip_rows = parse::<usize>(args, "--raster-strip-rows")?;
    if raster_strip_rows == Some(0) {
        return Err("--raster-strip-rows must be positive".to_string());
    }
    let raster_strip_cache = value(args, "--raster-strip-cache")?.map(PathBuf::from);

    let options = pullauta::vectortiles::BuildOptions {
        vegetation_only: args.iter().any(|arg| arg == "--vegetation-only"),
        tile_files: !args.iter().any(|arg| arg == "--no-tile-files"),
        threads,
        crs,
        overview_zoom,
        tile_owner,
        grid_alignment,
        raster_strip_rows,
        raster_strip_cache,
        ..Default::default()
    };
    let mut positional = positional.into_iter();
    let input = positional
        .next()
        .ok_or_else(|| "expected a run folder and an output folder".to_string())?;
    let output = positional
        .next()
        .ok_or_else(|| "expected a run folder and an output folder".to_string())?;
    Ok((input, output, options))
}

fn parse_crop_bounds(args: &[String]) -> Result<[f64; 4], String> {
    if args.len() < 6 {
        return Err("expected input, output, minx, miny, maxx and maxy".to_string());
    }
    let mut bounds = [0.0_f64; 4];
    for (index, bound) in bounds.iter_mut().enumerate() {
        *bound = args[index + 2]
            .parse()
            .map_err(|error| format!("invalid crop bound {}: {error}", index + 1))?;
        if !bound.is_finite() {
            return Err(format!("crop bound {} must be finite", index + 1));
        }
    }
    if bounds[0] > bounds[2] || bounds[1] > bounds[3] {
        return Err("crop minimum bounds must not exceed maximum bounds".to_string());
    }
    Ok(bounds)
}

fn parse_render_args(args: &[String]) -> Result<(f64, usize, bool), String> {
    let angle = args
        .first()
        .ok_or_else(|| "expected angle and nwidth".to_string())?
        .parse::<f64>()
        .map_err(|error| format!("invalid render angle: {error}"))?;
    if !angle.is_finite() {
        return Err("render angle must be finite".to_string());
    }
    let nwidth = args
        .get(1)
        .ok_or_else(|| "expected angle and nwidth".to_string())?
        .parse::<usize>()
        .map_err(|error| format!("invalid render nwidth: {error}"))?;
    if nwidth == 0 {
        return Err("render nwidth must be positive".to_string());
    }
    Ok((
        angle,
        nwidth,
        args.get(2).is_some_and(|arg| arg == "nodepressions"),
    ))
}

fn parse_scale(args: &[String], default: f64) -> Result<f64, String> {
    let Some(value) = args.first() else {
        return Ok(default);
    };
    let scale = value
        .parse::<f64>()
        .map_err(|error| format!("invalid scale: {error}"))?;
    if !scale.is_finite() || scale <= 0.0 {
        return Err("scale must be finite and positive".to_string());
    }
    Ok(scale)
}

fn is_raw_dxf(path: &Path) -> bool {
    let is_dxf = path
        .extension()
        .is_some_and(|extension| extension.eq_ignore_ascii_case("dxf"));
    let is_binary_dxf = path
        .file_stem()
        .and_then(|stem| Path::new(stem).extension())
        .is_some_and(|extension| extension.eq_ignore_ascii_case("bin"));
    is_dxf && !is_binary_dxf
}

fn uses_raw_dxf(input: &Path, output: &Path) -> bool {
    is_raw_dxf(input) || is_raw_dxf(output)
}

#[cfg(not(target_family = "wasm"))]
#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

fn main() {
    // setup and configure logging, default to INFO when RUST_LOG is not set
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("info"))
        .format(|buf, record| {
            use std::io::Write;
            let ts = buf.timestamp_seconds();
            let level_style = buf.default_level_style(record.level());

            writeln!(
                buf,
                "[{} {:?} {level_style}{}{level_style:#} {}] {}",
                ts,
                std::thread::current().id(),
                record.level(),
                record.module_path().unwrap_or(""),
                record.args()
            )
        })
        .init();

    #[cfg(not(target_family = "wasm"))]
    if env::args_os()
        .nth(1)
        .is_some_and(|command| command == "pack-vegetation-tiles")
    {
        let args: Vec<_> = env::args_os().skip(2).collect();
        let result = (|| -> anyhow::Result<usize> {
            anyhow::ensure!(
                args.len() == 2,
                "usage: pullauta pack-vegetation-tiles <output-directory> <tile-roots-list>"
            );
            let roots = fs::read_to_string(&args[1])?;
            let roots: Vec<_> = roots
                .lines()
                .filter(|line| !line.is_empty())
                .map(PathBuf::from)
                .collect();
            pullauta::vectortiles::pack_vegetation_tiles(&roots, Path::new(&args[0]))
        })();
        match result {
            Ok(tiles) => info!("packed {tiles} vegetation tiles"),
            Err(error) => {
                eprintln!("pack-vegetation-tiles: {error:#}");
                std::process::exit(1);
            }
        }
        return;
    }

    let mut thread: String = String::new();

    let config = Arc::new(cli_result("config", Config::load_or_create_default()));

    let fs = pullauta::io::fs::local::LocalFileSystem;

    let mut args: Vec<String> = env::args().collect();

    args.remove(0); // program name

    if !args.is_empty() && args[0].trim().parse::<usize>().is_ok() {
        thread = args.remove(0);
    }

    let command = if !args.is_empty() {
        args.remove(0)
    } else {
        String::new()
    };

    let command_lowercase = command.to_lowercase();

    if command.is_empty()
        || command_lowercase.ends_with(".las")
        || command_lowercase.ends_with(".laz")
        || command_lowercase.ends_with(".xyz")
        || command_lowercase.ends_with(".xyz.bin")
    {
        const VERSION: &str = env!("CARGO_PKG_VERSION");
        println!("Karttapullautin v{VERSION}\nThere is no warranty. Use it at your own risk!\n");
    }

    let batch: bool = config.batch;

    if command == "batch-targets" && (!batch || args.len() != 1) {
        eprintln!("usage: pullauta batch-targets <filename-list> (requires batch=1)");
        std::process::exit(1);
    }
    if (command.is_empty() || command == "batch-targets") && batch {
        let targets_file = (command == "batch-targets").then(|| args[0].as_str());
        run_batch(config, targets_file);
        return;
    }


    let tmpfolder = PathBuf::from(format!("temp{thread}"));
    cli_result("temporary directory", fs::create_dir_all(&tmpfolder));

    let pnorthlinesangle = config.pnorthlinesangle;
    let pnorthlineswidth = config.pnorthlineswidth;

    if command.is_empty() && fs.exists(tmpfolder.join("vegetation.png")) && !batch {
        info!("Rendering png maps");
        pullauta::render::render_both(
            &fs,
            &config,
            &thread,
            &tmpfolder,
            pnorthlinesangle,
            pnorthlineswidth,
        )
        .unwrap_or_else(|error| cli_error("render", error));
        info!("\nAll done!");
        return;
    }

    if command.is_empty() && !batch {
        println!(
            "USAGE:\npullauta [parameter 1] [parameter 2] [parameter 3] ... [parameter n]\nSee README.MD for more details"
        );
        return;
    }

    if command == "cliffgeneralize" {
        info!("Not implemented in this version, use the perl version");
        return;
    }

    if command == "ground" {
        info!("Not implemented in this version, use the perl version");
        return;
    }

    if command == "ground2" {
        info!("Not implemented in this version, use the perl version");
        return;
    }

    if command == "groundfix" {
        info!("Not implemented in this version, use the perl version");
        return;
    }

    if command == "profile" {
        info!("Not implemented in this version, use the perl version");
        return;
    }

    if command == "makecliffsold" {
        info!("Not implemented in this version, use the perl version");
        return;
    }

    if command == "makeheight" {
        info!("Not implemented in this version, use the perl version");
        return;
    }

    if command == "xyzfixer" {
        info!("Not implemented in this version, use the perl version");
        return;
    }

    if command == "vege" {
        info!("Not implemented in this version, use the perl version");
        return;
    }

    if command == "internal2xyz" {
        if args.len() < 2 {
            info!("USAGE: internal2xyz [input file] [output file]");
            return;
        }

        cli_result(
            "internal2xyz",
            pullauta::io::internal2xyz(&fs, &args[0], &args[1]),
        );
        return;
    }

    // the vector tile builder reads and writes files and uses clocks: not part of the browser/WebAssembly builds
    #[cfg(not(target_family = "wasm"))]
    {
        if command == "vectortiles" {
            let (input, output, options) = match parse_vectortile_args(&args) {
                Ok(parsed) => parsed,
                Err(error) => {
                    eprintln!("vectortiles: {error}");
                    eprintln!("USAGE: pullauta vectortiles <run folder> <output folder> [options]");
                    std::process::exit(2);
                }
            };
            let stats =
                pullauta::vectortiles::build(&input, &output, &options).unwrap_or_else(|e| {
                    eprintln!("vectortiles: {e}");
                    std::process::exit(1)
                });
            info!("done: {} tiles from {} sheets", stats.tiles, stats.sheets);
            return;
        }
    }
    #[cfg(target_family = "wasm")]
    if command == "vectortiles" {
        info!("vectortiles is not available in the WebAssembly build");
        return;
    }

    if command == "bin2dxf" {
        if args.len() < 2 {
            info!("USAGE: bin2dxf [.dxf.bin input file] [.dxf output file]");
            return;
        }
        cli_result("bin2dxf", pullauta::io::bin2dxf(&fs, &args[0], &args[1]));
        return;
    }

    if command == "blocks" {
        cli_result("blocks", pullauta::blocks::blocks(&fs, &tmpfolder));
        return;
    }

    if command == "dotknolls" {
        cli_result(
            "dotknolls",
            pullauta::knolls::dotknolls(&fs, &config, &tmpfolder),
        );
        return;
    }

    if command == "dxfmerge" {
        cli_result("dxfmerge", pullauta::merge::bindxfmerge(&fs, &config));
        return;
    }

    if command == "merge" {
        let scale = match parse_scale(&args, 1.0) {
            Ok(scale) => scale,
            Err(error) => {
                eprintln!("merge: {error}");
                return;
            }
        };
        cli_result("merge", pullauta::merge::bindxfmerge(&fs, &config));
        cli_result(
            "merge",
            pullauta::merge::pngmergevege(&fs, &config, scale, false),
        );
        return;
    }

    if command == "knolldetector" {
        cli_result(
            "knolldetector",
            pullauta::knolls::knolldetector(&fs, &config, &tmpfolder),
        );
        return;
    }

    if command == "makecliffs" {
        cli_result(
            "makecliffs",
            pullauta::cliffs::makecliffs(&fs, &config, &tmpfolder),
        );
        return;
    }

    if command == "makevege" {
        cli_result(
            "makevege",
            pullauta::vegetation::makevege(&fs, &config, &tmpfolder),
        );
    }

    if command == "pngmerge" || command == "pngmergedepr" {
        let scale = match parse_scale(&args, 4.0) {
            Ok(scale) => scale,
            Err(error) => {
                eprintln!("{command}: {error}");
                return;
            }
        };
        cli_result(
            &command,
            pullauta::merge::pngmerge(&fs, &config, scale, command == "pngmergedepr"),
        );
        return;
    }

    if command == "pngmergevege" {
        let scale = match parse_scale(&args, 1.0) {
            Ok(scale) => scale,
            Err(error) => {
                eprintln!("pngmergevege: {error}");
                return;
            }
        };
        cli_result(
            "pngmergevege",
            pullauta::merge::pngmergevege(&fs, &config, scale, false),
        );
        return;
    }

    if command == "pngmergevegeundergrowth" {
        let scale = match parse_scale(&args, 1.0) {
            Ok(scale) => scale,
            Err(error) => {
                eprintln!("pngmergevegeundergrowth: {error}");
                return;
            }
        };
        cli_result(
            "pngmergevegeundergrowth",
            pullauta::merge::pngmergevege(&fs, &config, scale, true),
        );
        return;
    }

    if command == "polylinedxfcrop" {
        let bounds = match parse_crop_bounds(&args) {
            Ok(bounds) => bounds,
            Err(error) => {
                eprintln!("polylinedxfcrop: {error}");
                eprintln!(
                    "usage: pullauta polylinedxfcrop <input.bin.dxf> <output.bin.dxf> <minx> <miny> <maxx> <maxy>"
                );
                return;
            }
        };
        let dxffilein = Path::new(&args[0]);
        let dxffileout = Path::new(&args[1]);

        // helpful message if normal dxf file is specified
        if uses_raw_dxf(dxffilein, dxffileout) {
            info!(
                "The polylinedxfcrop command no longer takes raw DXF files as input and output. Please provide paths to `.bin.dxf` files instead."
            );
            return;
        }

        cli_result(
            "polylinedxfcrop",
            pullauta::crop::polylinebindxfcrop(
                &fs,
                dxffilein,
                dxffileout,
                config.output_dxf,
                bounds[0],
                bounds[1],
                bounds[2],
                bounds[3],
            ),
        );
        return;
    }

    if command == "pointdxfcrop" {
        let bounds = match parse_crop_bounds(&args) {
            Ok(bounds) => bounds,
            Err(error) => {
                eprintln!("pointdxfcrop: {error}");
                eprintln!(
                    "usage: pullauta pointdxfcrop <input.bin.dxf> <output.bin.dxf> <minx> <miny> <maxx> <maxy>"
                );
                return;
            }
        };
        let dxffilein = Path::new(&args[0]);
        let dxffileout = Path::new(&args[1]);
        if uses_raw_dxf(dxffilein, dxffileout) {
            info!(
                "The pointdxfcrop command no longer takes raw DXF files as input and output. Please provide paths to `.bin.dxf` files instead."
            );
            return;
        }
        cli_result(
            "pointdxfcrop",
            pullauta::crop::pointbindxfcrop(
                &fs,
                dxffilein,
                dxffileout,
                config.output_dxf,
                bounds[0],
                bounds[1],
                bounds[2],
                bounds[3],
            ),
        );
        return;
    }

    if command == "smoothjoin" {
        cli_result(
            "smoothjoin",
            pullauta::merge::smoothjoin(&fs, &config, &tmpfolder),
        );
    }

    if command == "xyzknolls" {
        cli_result(
            "xyzknolls",
            pullauta::knolls::xyzknolls(&fs, &config, &tmpfolder),
        );
    }

    #[cfg(feature = "shapefile")]
    if command == "unzipmtk" {
        cli_result(
            "unzipmtk",
            pullauta::shapefile::unzip_and_render(&fs, &config, &tmpfolder, &args),
        );
    }

    #[cfg(feature = "shapefile")]
    if command == "mtkshaperender" {
        cli_result(
            "mtkshaperender",
            pullauta::shapefile::render(&fs, &config, &tmpfolder, false),
        );
    }

    if command == "xyz2contours" {
        if args.len() < 4 {
            eprintln!(
                "usage: pullauta xyz2contours <contour-interval> <xyz-input> <heightmap-output|null> <dxf-output>"
            );
            return;
        }
        let cinterval = match args[0].parse::<f64>() {
            Ok(interval) if interval.is_finite() && interval > 0.0 => interval,
            Ok(_) => {
                eprintln!("xyz2contours: contour interval must be finite and positive");
                return;
            }
            Err(error) => {
                eprintln!("xyz2contours: invalid contour interval: {error}");
                return;
            }
        };
        let xyzfilein = args[1].clone();
        let xyzfileout = args[2].clone();
        let dxffile = args[3].clone();
        let hmap = cli_result(
            "xyz2contours",
            pullauta::contours::xyz2heightmap(&fs, &config, &tmpfolder, &xyzfilein),
        );

        if xyzfileout != "null" && !xyzfileout.is_empty() {
            cli_result("xyz2contours", hmap.to_file(&fs, xyzfileout));
        }

        cli_result(
            "xyz2contours",
            pullauta::contours::heightmap2contours(
                &fs,
                &tmpfolder,
                cinterval,
                &hmap,
                &dxffile,
                config.output_dxf,
            ),
        );
        return;
    }

    if command == "render" {
        let (angle, nwidth, nodepressions) = match parse_render_args(&args) {
            Ok(parsed) => parsed,
            Err(error) => {
                eprintln!("render: {error}");
                eprintln!("usage: pullauta render <angle-degrees> <nwidth> [nodepressions]");
                return;
            }
        };
        cli_result(
            "render",
            pullauta::render::render(
                &fs,
                &config,
                &thread,
                &tmpfolder,
                angle,
                nwidth,
                nodepressions,
            ),
        );
        return;
    }
    if command_lowercase.ends_with(".zip") {
        let mut zips: Vec<String> = vec![command];
        zips.extend(args);
        cli_result(
            "process zip",
            pullauta::process::process_zip(&fs, &config, &thread, &tmpfolder, &zips, false),
        );
        return;
    }

    if command_lowercase.ends_with(".las")
        || command_lowercase.ends_with(".laz")
        || command_lowercase.ends_with(".xyz")
        || command_lowercase.ends_with(".xyz.bin")
    {
        let mut norender: bool = false;
        if args.len() > 1 {
            norender = args[1].clone() == "norender";
        }

        if config.experimental_use_in_memory_fs {
            let fs = MemoryFileSystem::new();

            let input = memory_input_path(&command);
            debug!("Copying input file into memory fs: {command}");
            cli_result(
                "process tile",
                fs.load_from_disk(Path::new(&command), &input),
            );
            debug!("Done");

            cli_result(
                "process tile",
                pullauta::process::process_tile(
                    &fs, &config, &thread, &tmpfolder, &input, norender,
                )
                .map_err(|error| format!("{error:#}")),
            );
            cli_result("process tile", save_memory_tile(&fs, &thread, &tmpfolder));
        } else {
            cli_result(
                "process tile",
                pullauta::process::process_tile(
                    &fs,
                    &config,
                    &thread,
                    &tmpfolder,
                    Path::new(&command),
                    norender,
                )
                .map_err(|error| format!("{error:#}")),
            );
        }
    }
}

/// Set up the selected batch filesystem and launch the processing plan.
fn run_batch(config: Arc<Config>, targets_file: Option<&str>) {
    let fs = pullauta::io::fs::local::LocalFileSystem;
    let targets = targets_file.map(|path| {
        fs::read_to_string(path).unwrap_or_else(|error| {
            eprintln!("batch-targets: cannot read {path}: {error}");
            std::process::exit(1);
        })
    });
    let targets = targets.as_deref().map(|names| {
        names.lines().filter(|line| !line.is_empty()).collect::<Vec<_>>()
    });

    let listing_started = web_time::Instant::now();
    let input_paths = cli_result("batch", fs.list(&config.lazfolder));
    log::info!(
        "[batch startup] input_directory_ms={}",
        listing_started.elapsed().as_millis()
    );
    let mut zip_files = Vec::new();
    for path in &input_paths {
        if path.extension().is_some_and(|extension| extension == "zip") {
            zip_files.push(path.to_string_lossy().into_owned());
        }
    }

    if config.experimental_use_in_memory_fs {
        let fs = MemoryFileSystem::new();
        cli_result("batch", load_batch_into_memory(&fs, &config));
        pullauta::process::launch_threads_for_targets(
            fs.clone(), config.clone(), &zip_files, targets.as_deref(),
        ).unwrap_or_else(batch_failed);
        cli_result("batch", save_memory_batch(&fs, &config));
    } else {
        pullauta::process::launch_threads_for_targets_with_inputs(
            fs,
            config,
            &zip_files,
            targets.as_deref(),
            Some(&input_paths),
        )
        .unwrap_or_else(batch_failed);
    }
}
/// The stored name has to keep the suffix `process_tile` uses to choose a reader.
/// `.xyz.bin` is two suffixes; `Path::extension` would leave only `.bin`.
fn memory_input_path(command: &str) -> PathBuf {
    let name = Path::new(command)
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or("input.laz")
        .to_lowercase();
    let suffix = if name.ends_with(".xyz.bin") {
        ".xyz.bin"
    } else if name.ends_with(".las") {
        ".las"
    } else if name.ends_with(".xyz") {
        ".xyz"
    } else {
        ".laz"
    };
    PathBuf::from(format!("input{suffix}"))
}

fn load_batch_into_memory(fs: &MemoryFileSystem, config: &Config) -> std::io::Result<()> {
    fs.create_dir_all(&config.lazfolder)?;
    let mut inputs = Vec::new();
    for file in fs::read_dir(&config.lazfolder)? {
        let file = file?;
        if file.file_type()?.is_dir() {
            continue;
        }
        inputs.push(file.path());
    }
    if !config.vectorconf.is_empty() {
        inputs.push(PathBuf::from(&config.vectorconf));
    }
    // Reading the sheets is independent. The copy into memory happens after each
    // file's directory entry is created, so the reads overlap.
    inputs.par_iter().try_for_each(|path| {
        println!("Copying {} into memory fs", path.display());
        fs.load_from_disk(path, path)
    })
}

fn save_memory_batch(fs: &MemoryFileSystem, config: &Config) -> std::io::Result<()> {
    // batchoutfolder is the map output. Working directories (temp{thread}, and
    // temp_{tile}_dir when savetempfolders is set) sit next to it and are part of
    // the on-disk result too.
    info!(
        "Copying {} from memory fs to disk",
        config.batchoutfolder.as_str()
    );
    fs.save_to_disk(&config.batchoutfolder, &config.batchoutfolder)?;
    for path in fs.list(".")? {
        let Some(name) = path.file_name().and_then(|name| name.to_str()) else {
            continue;
        };
        if !name.starts_with("temp") {
            continue;
        }
        info!("Copying {} from memory fs to disk", path.display());
        fs.save_to_disk(&path, &path)?;
    }
    Ok(())
}

fn save_memory_tile(fs: &MemoryFileSystem, thread: &str, tmpfolder: &Path) -> std::io::Result<()> {
    // The thread id is part of the rendered file name (`pullautus.png` only when it is empty).
    for name in [
        format!("pullautus{thread}.png"),
        format!("pullautus{thread}.pgw"),
        format!("pullautus_depr{thread}.png"),
        format!("pullautus_depr{thread}.pgw"),
    ] {
        if fs.exists(&name) {
            info!("Copying {name} from memory fs to disk");
            fs.save_to_disk(&name, &name)?;
        }
    }
    if fs.exists(tmpfolder) {
        info!("Copying {} from memory fs to disk", tmpfolder.display());
        fs.save_to_disk(tmpfolder, tmpfolder)?;
    }
    Ok(())
}

fn batch_failed(error: anyhow::Error) {
    eprintln!("batch: {error:#}");
    std::process::exit(1);
}

fn cli_result<T, E: std::fmt::Display>(command: &str, result: Result<T, E>) -> T {
    result.unwrap_or_else(|error| cli_error(command, error))
}

fn cli_error(command: &str, error: impl std::fmt::Display) -> ! {
    eprintln!("{command}: {error}");
    std::process::exit(1)
}

#[cfg(all(test, not(target_family = "wasm")))]
mod tests {
    use super::{
        memory_input_path, parse_crop_bounds, parse_render_args, parse_scale,
        parse_vectortile_args, uses_raw_dxf,
    };
    use std::path::Path;

    #[test]
    fn memory_input_keeps_the_reader_suffix() {
        assert_eq!(
            memory_input_path(r"C:\data\tile.LAS"),
            Path::new("input.las")
        );
        assert_eq!(memory_input_path("sheet.xyz"), Path::new("input.xyz"));
        assert_eq!(
            memory_input_path("cloud.xyz.bin"),
            Path::new("input.xyz.bin")
        );
        assert_eq!(memory_input_path("sheet.laz"), Path::new("input.laz"));
    }

    #[test]
    fn crop_arguments_require_finite_ordered_bounds() {
        assert_eq!(
            parse_crop_bounds(&[
                "in".into(),
                "out".into(),
                "-2".into(),
                "1".into(),
                "3".into(),
                "4".into()
            ])
            .unwrap(),
            [-2.0, 1.0, 3.0, 4.0]
        );
        for args in [
            vec![],
            vec![
                "in".into(),
                "out".into(),
                "0".into(),
                "bad".into(),
                "1".into(),
                "1".into(),
            ],
            vec![
                "in".into(),
                "out".into(),
                "0".into(),
                "0".into(),
                "NaN".into(),
                "1".into(),
            ],
            vec![
                "in".into(),
                "out".into(),
                "2".into(),
                "0".into(),
                "1".into(),
                "1".into(),
            ],
        ] {
            assert!(parse_crop_bounds(&args).is_err(), "args: {args:?}");
        }
    }

    #[test]
    fn render_arguments_reject_invalid_dimensions_and_angles() {
        assert_eq!(
            parse_render_args(&["12.5".into(), "3".into(), "nodepressions".into()]).unwrap(),
            (12.5, 3, true)
        );
        for args in [
            vec![],
            vec!["NaN".into(), "3".into()],
            vec!["0".into(), "0".into()],
            vec!["bad".into(), "3".into()],
        ] {
            assert!(parse_render_args(&args).is_err(), "args: {args:?}");
        }
    }

    #[test]
    fn crop_commands_detect_raw_dxf_paths() {
        assert!(uses_raw_dxf(
            std::path::Path::new("input.dxf"),
            std::path::Path::new("output.dxf")
        ));
        assert!(!uses_raw_dxf(
            std::path::Path::new("input.bin.dxf"),
            std::path::Path::new("output.bin.dxf")
        ));
    }

    #[test]
    fn scale_arguments_use_defaults_and_reject_invalid_values() {
        assert_eq!(parse_scale(&[], 4.0).unwrap(), 4.0);
        assert_eq!(parse_scale(&["0.5".into()], 4.0).unwrap(), 0.5);
        for value in ["bad", "0", "-1", "NaN", "inf"] {
            assert!(parse_scale(&[value.into()], 1.0).is_err(), "value: {value}");
        }
    }

    #[test]
    fn vectortile_arguments_parse_paths_and_options() {
        let args = [
            "runs".to_string(),
            "output".to_string(),
            "--threads".to_string(),
            "4".to_string(),
            "--overview-zoom".to_string(),
            "none".to_string(),
            "--grid-alignment".to_string(),
            "3".to_string(),
            "--vegetation-only".to_string(),
            "--no-tile-files".to_string(),
        ];
        let (input, output, options) = parse_vectortile_args(&args).unwrap();

        assert_eq!(input, std::path::PathBuf::from("runs"));
        assert_eq!(output, std::path::PathBuf::from("output"));
        assert_eq!(options.threads, 4);
        assert_eq!(options.overview_zoom, None);
        assert_eq!(options.grid_alignment, 3);
        assert!(options.vegetation_only);
        assert!(!options.tile_files);
    }

    #[test]
    fn vectortile_arguments_report_invalid_options_without_panicking() {
        for args in [
            vec!["runs".into(), "output".into(), "--threads".into()],
            vec![
                "runs".into(),
                "output".into(),
                "--threads".into(),
                "many".into(),
            ],
            vec!["runs".into(), "output".into(), "--unknown".into()],
            vec![
                "runs".into(),
                "output".into(),
                "--grid-alignment".into(),
                "2".into(),
            ],
            vec![
                "runs".into(),
                "output".into(),
                "--raster-strip-rows".into(),
                "0".into(),
            ],
            vec![
                "runs".into(),
                "output".into(),
                "--overview-zoom".into(),
                "bad".into(),
            ],
        ] {
            assert!(parse_vectortile_args(&args).is_err(), "args: {args:?}");
        }
    }
}
