use std::{path::Path, str::FromStr};

use ini::Ini;

/// The config parsed from the .ini configuration file.
pub struct Config {
    pub batch: bool,
    pub processes: u64,
    /// Number of threads used to route one decoded point chunk to its dependent tiles.
    pub extract_threads: usize,
    /// Maximum concurrent LAS/LAZ header readers during batch startup.
    pub batch_header_threads: usize,
    pub batch_point_memory_bytes: usize,
    pub las_header_warning_tolerance: f64,
    pub raster_max_extent: f64,
    pub raster_max_dimension: usize,
    pub raster_max_bytes: u64,

    /// If true, use parallel decompression for LAZ files.
    pub laz_parallel: bool,

    pub experimental_use_in_memory_fs: bool,

    /// Whether to output the result as DXF.
    pub output_dxf: bool,

    // only one can be set at a time
    pub vegeonly: bool,
    pub cliffsonly: bool,
    pub contoursonly: bool,

    pub pnorthlinesangle: f64,
    pub pnorthlineswidth: usize,

    pub lazfolder: String,
    pub batchoutfolder: String,
    pub savetempfiles: bool,
    pub savetempfolders: bool,

    pub scalefactor: f64,
    pub vege_bitmode: bool,
    pub zoff: f64,
    pub thinfactor: f64,

    pub skipknolldetection: bool,
    pub vegemode: bool,

    pub xfactor: f64,
    pub yfactor: f64,
    pub zfactor: f64,

    pub contour_interval: f64,
    pub basemapcontours: f64,

    pub detectbuildings: bool,

    pub water_class: u8,

    // merge
    pub inidotknolls: f64,
    pub smoothing: f64,
    pub curviness: f64,
    pub indexcontours: f64,
    pub formline: f64,
    pub depression_length: usize,

    // cliffs
    pub c1_limit: f64,
    pub c2_limit: f64,
    pub cliff_thin: f64,
    pub steep_factor: f64,
    pub flat_place: f64,
    pub no_small_ciffs: f64,

    // vegetation
    pub zones: Vec<Zone>,
    pub thresholds: Vec<(f64, f64, f64)>,
    pub greenshades: Vec<f64>,
    pub yellowheight: f64,
    pub yellowthreshold: f64,
    pub greenground: f64,
    pub pointvolumefactor: f64,
    pub pointvolumeexponent: f64,
    pub greenhigh: f64,
    pub topweight: f64,
    pub greentone: f64,
    pub vegezoffset: f64,
    pub uglimit: f64,
    pub uglimit2: f64,
    pub addition: i32,
    pub firstandlastreturnasground: u32,
    pub firstandlastfactor: f64,
    pub lastfactor: f64,
    pub yellowfirstlast: u32,
    pub vegethin: u32,
    pub greendetectsize: f64,
    pub proceed_yellows: bool,
    pub med: u32,
    pub med2: u32,
    pub medyellow: u32,
    pub water: u8,
    pub buildings: u8,
    pub waterele: f64,

    // render
    pub buildingcolor: (u8, u8, u8),
    pub vectorconf: String,
    pub mtkskiplayers: Vec<String>,
    pub cliffdebug: bool,

    pub formlinesteepness: f64,
    // pub formline: f64,
    pub formlineaddition: f64,
    pub dashlength: f64,
    pub gaplength: f64,
    pub minimumgap: u32,
    pub label_depressions: bool,
    pub remove_touching_contours: bool,

    pub depressions_color: (u8, u8, u8),
    pub decorate_depressions: bool,
    /// Also write the map without depressions (`pullautus.png`). Default on.
    pub render_nodepressions: bool,
    /// Produce only what the vector tiles need: no PNG maps, the water cells, text DXF of the final layers only.
    pub vector_output: bool,
}

pub struct Zone {
    pub low: f64,
    pub high: f64,
    pub roof: f64,
    pub factor: f64,
}

const DEFAULT_CONFIG_FILE: &str = "pullauta.ini";

impl Config {
    pub fn load_or_create_default() -> Result<Self, Box<dyn std::error::Error>> {
        let path = Path::new(DEFAULT_CONFIG_FILE);
        // populate the default if no file was found
        if !path.exists() {
            std::fs::write(path, include_bytes!("../pullauta.default.ini"))?;
        }
        Self::from_file(path)
    }

    fn from_file(path: &Path) -> Result<Self, Box<dyn std::error::Error>> {
        let conf = Ini::load_from_file(path)?;

        let gs = conf.general_section();
        let parse_float_list = |value: &str, key: &str| {
            value
                .split('|')
                .map(|part| {
                    part.parse::<f64>()
                        .map_err(|error| -> Box<dyn std::error::Error> {
                            format!("invalid value {part:?} in `{key}`: {error}").into()
                        })
                })
                .collect::<Result<Vec<_>, _>>()
        };

        // only one can be set at a time
        let vegeonly: bool = parse_bool(gs, "vegeonly", false)?;
        let cliffsonly: bool = parse_bool(gs, "cliffsonly", false)?;
        let contoursonly: bool = parse_bool(gs, "contoursonly", false)?;

        // clippy complains about this, but we want it like this for understandability
        #[allow(clippy::nonminimal_bool)]
        if (vegeonly && (cliffsonly || contoursonly))
            || (cliffsonly && (vegeonly || contoursonly))
            || (contoursonly && (vegeonly || cliffsonly))
        {
            return Err(
                "Only one of vegeonly, cliffsonly, or contoursonly can be set!"
                    .to_string()
                    .into(),
            );
        }

        fn parse_typed<T: FromStr>(
            props: &ini::Properties,
            name: &str,
            default: T,
        ) -> Result<T, std::io::Error>
        where
            T::Err: std::fmt::Display,
        {
            match props.get(name) {
                Some(value) => value.parse::<T>().map_err(|error| {
                    std::io::Error::new(
                        std::io::ErrorKind::InvalidInput,
                        format!("invalid value for `{name}`: {error}"),
                    )
                }),
                None => Ok(default),
            }
        }

        fn parse_bool(
            props: &ini::Properties,
            name: &str,
            default: bool,
        ) -> Result<bool, std::io::Error> {
            match props.get(name) {
                None => Ok(default),
                Some("0") => Ok(false),
                Some("1") => Ok(true),
                Some(_) => Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidInput,
                    format!("`{name}` must be `0` or `1`"),
                )),
            }
        }

        fn parse_rgb(
            props: &ini::Properties,
            name: &str,
            default: (u8, u8, u8),
        ) -> Result<(u8, u8, u8), std::io::Error> {
            let Some(value) = props.get(name) else {
                return Ok(default);
            };
            let invalid = || {
                std::io::Error::new(
                    std::io::ErrorKind::InvalidInput,
                    format!("`{name}` must contain three comma-separated values from 0 to 255"),
                )
            };
            let mut components = value.split(',').map(str::trim);
            let red = components
                .next()
                .ok_or_else(invalid)?
                .parse::<u8>()
                .map_err(|_| invalid())?;
            let green = components
                .next()
                .ok_or_else(invalid)?
                .parse::<u8>()
                .map_err(|_| invalid())?;
            let blue = components
                .next()
                .ok_or_else(invalid)?
                .parse::<u8>()
                .map_err(|_| invalid())?;
            if components.next().is_some() {
                return Err(invalid());
            }
            Ok((red, green, blue))
        }

        let laz_parallel: bool = parse_bool(gs, "parallel_laz_decompression", false)?;
        let output_dxf: bool = parse_bool(gs, "output_dxf", false)?;

        let pnorthlinesangle: f64 = parse_typed(gs, "northlinesangle", 0.0)?;
        let pnorthlineswidth: usize = parse_typed(gs, "northlineswidth", 0)?;

        let processes: u64 = parse_typed(gs, "processes", 2)?;
        let batch_header_threads: usize = parse_typed(gs, "batch_header_threads", 1)?;
        if !(1..=16).contains(&batch_header_threads) {
            return Err("Value of `batch_header_threads` must be between 1 and 16".into());
        }
        let extract_threads: usize = parse_typed(gs, "extract_threads", 1)?;
        if !(1..=64).contains(&extract_threads) {
            return Err("Value of `extract_threads` must be between 1 and 64".into());
        }
        let batch_point_memory_bytes = parse_typed(gs, "batch_point_memory_mib", 0usize)?
            .checked_mul(1024 * 1024)
            .ok_or("Value of `batch_point_memory_mib` is too large")?;
        let las_header_warning_tolerance: f64 =
            parse_typed(gs, "las_header_warning_tolerance", 1.0)?;
        if !las_header_warning_tolerance.is_finite() || las_header_warning_tolerance < 0.0 {
            return Err("`las_header_warning_tolerance` must be finite and non-negative".into());
        }
        let raster_max_extent: f64 = parse_typed(gs, "raster_max_extent", 25_000.0)?;
        let raster_max_dimension: usize = parse_typed(gs, "raster_max_dimension", 65_536)?;
        let raster_max_bytes = parse_typed(gs, "raster_max_mib", 512u64)?
            .checked_mul(1024 * 1024)
            .ok_or("Value of `raster_max_mib` is too large")?;
        if !raster_max_extent.is_finite() || raster_max_extent <= 0.0 {
            return Err("`raster_max_extent` must be finite and positive".into());
        }
        if raster_max_dimension == 0 {
            return Err("`raster_max_dimension` must be positive".into());
        }
        if raster_max_bytes == 0 {
            return Err("`raster_max_mib` must be positive".into());
        }
        let experimental_use_in_memory_fs: bool =
            parse_bool(gs, "experimental_use_in_memory_fs", false)?;
        if batch_point_memory_bytes > 0 && experimental_use_in_memory_fs {
            return Err(
                "batch_point_memory_mib cannot be combined with experimental_use_in_memory_fs"
                    .into(),
            );
        }

        let lazfolder = gs.get("lazfolder").unwrap_or("").to_string();
        let batchoutfolder = gs.get("batchoutfolder").unwrap_or("").to_string();
        let savetempfiles: bool = parse_bool(gs, "savetempfiles", false)?;
        let savetempfolders: bool = parse_bool(gs, "savetempfolders", false)?;

        let scalefactor: f64 = parse_typed(gs, "scalefactor", 1.0)?;
        if !scalefactor.is_finite() || scalefactor <= 0.0 {
            return Err("`scalefactor` must be finite and positive".into());
        }
        let vege_bitmode: bool = parse_bool(gs, "vege_bitmode", false)?;
        let zoff = parse_typed(gs, "zoffset", 0.0)?;
        let mut thinfactor: f64 = parse_typed(gs, "thinfactor", 1.0)?;
        if !(0.0..=1.0).contains(&thinfactor) {
            return Err(format!(
                "Value {thinfactor} of `thinfactor` is outside the allowed range of 0.0 to 1.0"
            )
            .into());
        }
        if thinfactor == 0.0 {
            thinfactor = 1.0;
        }

        let skipknolldetection = parse_bool(gs, "skipknolldetection", false)?;
        let vegemode: bool = parse_bool(gs, "vegemode", false)?;
        if vegemode {
            return Err("vegemode=1 not implemented, use perl version"
                .to_string()
                .into());
        }

        let mut xfactor: f64 = parse_typed(gs, "coordxfactor", 1.0)?;
        let mut yfactor: f64 = parse_typed(gs, "coordyfactor", 1.0)?;
        let mut zfactor: f64 = parse_typed(gs, "coordzfactor", 1.0)?;
        if !xfactor.is_finite() || !yfactor.is_finite() || !zfactor.is_finite() {
            return Err("`coordxfactor`, `coordyfactor` and `coordzfactor` must be finite".into());
        }
        if xfactor == 0.0 {
            xfactor = 1.0;
        }
        if yfactor == 0.0 {
            yfactor = 1.0;
        }
        if zfactor == 0.0 {
            zfactor = 1.0;
        }

        let contour_interval: f64 = parse_typed(gs, "contour_interval", 5.0)?;
        if !contour_interval.is_finite() || contour_interval <= 0.0 {
            return Err("`contour_interval` must be finite and positive".into());
        }

        let basemapcontours: f64 = parse_typed(gs, "basemapinterval", 0.0)?;

        let detectbuildings: bool = parse_bool(gs, "detectbuildings", false)?;

        let water_class = parse_typed(gs, "waterclass", 9)?;

        let inidotknolls: f64 = parse_typed(gs, "knolls", 0.8)?;
        let smoothing: f64 = parse_typed(gs, "smoothing", 1.0)?;
        let curviness: f64 = parse_typed(gs, "curviness", 1.0)?;
        let indexcontours: f64 = parse_typed(gs, "indexcontours", 12.5)?;
        let formline: f64 = parse_typed(gs, "formline", 2.0)?;

        let depression_length: usize = parse_typed(gs, "depression_length", 181)?;

        // cliffs
        let c1_limit: f64 = parse_typed(gs, "cliff1", 1.0)?;
        let c2_limit: f64 = parse_typed(gs, "cliff2", 1.0)?;
        let cliff_thin: f64 = parse_typed(gs, "cliffthin", 1.0)?;
        if !(0.0..=1.0).contains(&cliff_thin) {
            return Err(format!(
                "Value {cliff_thin} of `cliffthin` is outside the allowed range of 0.0 to 1.0"
            )
            .into());
        }
        let steep_factor: f64 = parse_typed(gs, "cliffsteepfactor", 0.33)?;
        let flat_place: f64 = parse_typed(gs, "cliffflatplace", 6.6)?;
        let no_small_ciffs: f64 = parse_typed(gs, "cliffnosmallciffs", 0.0)?;

        // vegetation

        let mut zones = vec![];
        let mut i: u32 = 1;
        loop {
            let zone = gs.get(format!("zone{i}")).unwrap_or("");
            if zone.is_empty() {
                break;
            }

            let values = parse_float_list(zone, &format!("zone{i}"))?;
            if values.len() != 4 {
                return Err(format!("`zone{i}` must contain four values separated by `|`").into());
            }
            zones.push(Zone {
                low: values[0],
                high: values[1],
                roof: values[2],
                factor: values[3],
            });
            i += 1;
        }
        let thresholds = {
            let mut thresholds = vec![];
            let mut i: u32 = 1;
            loop {
                let last_threshold = gs.get(format!("thresold{i}")).unwrap_or("");
                if last_threshold.is_empty() {
                    break;
                }
                let values = parse_float_list(last_threshold, &format!("thresold{i}"))?;
                if values.len() != 3 {
                    return Err(format!(
                        "`thresold{i}` must contain three values separated by `|`"
                    )
                    .into());
                }
                thresholds.push((values[0], values[1], values[2]));
                i += 1;
            }
            thresholds
        };

        let greenshades = gs
            .get("greenshades")
            .filter(|value| !value.is_empty())
            .map(|value| parse_float_list(value, "greenshades"))
            .transpose()?
            .unwrap_or_default();
        let yellowheight: f64 = parse_typed(gs, "yellowheight", 0.9)?;
        let yellowthreshold: f64 = parse_typed(gs, "yellowthresold", 0.9)?;
        let greenground: f64 = parse_typed(gs, "greenground", 0.9)?;
        let pointvolumefactor: f64 = parse_typed(gs, "pointvolumefactor", 0.1)?;
        let pointvolumeexponent: f64 = parse_typed(gs, "pointvolumeexponent", 1.0)?;
        let greenhigh: f64 = parse_typed(gs, "greenhigh", 2.0)?;
        let topweight: f64 = parse_typed(gs, "topweight", 0.8)?;
        let greentone: f64 = parse_typed(gs, "lightgreentone", 200.0)?;
        let vegezoffset: f64 = parse_typed(gs, "vegezoffset", 0.0)?;
        let uglimit: f64 = parse_typed(gs, "undergrowth", 0.35)?;
        let uglimit2: f64 = parse_typed(gs, "undergrowth2", 0.56)?;
        let addition: i32 = parse_typed(gs, "greendotsize", 0)?;
        let firstandlastreturnasground = parse_typed(gs, "firstandlastreturnasground", 1)?;
        let firstandlastfactor = parse_typed(gs, "firstandlastreturnfactor", 0.0)?;
        let lastfactor = parse_typed(gs, "lastreturnfactor", 0.0)?;

        let yellowfirstlast = parse_typed(gs, "yellowfirstlast", 1)?;
        let vegethin: u32 = parse_typed(gs, "vegethin", 0)?;

        let greendetectsize: f64 = parse_typed(gs, "greendetectsize", 3.0)?;
        let proceed_yellows: bool = parse_bool(gs, "yellow_smoothing", false)?;
        let med: u32 = parse_typed(gs, "medianboxsize", 0)?;
        let med2: u32 = parse_typed(gs, "medianboxsize2", 0)?;
        let medyellow: u32 = parse_typed(gs, "yellowmedianboxsize", 0)?;
        let water = parse_typed(gs, "waterclass", 0)?;
        let buildings = parse_typed(gs, "buildingsclass", 0)?;
        let waterele = parse_typed(gs, "waterelevation", -999999.0)?;

        // render
        let buildingcolor = parse_rgb(gs, "buildingcolor", (0, 0, 0))?;

        let vectorconf = gs.get("vectorconf").unwrap_or("").into();
        let mtkskiplayers: Vec<String> = gs
            .get("mtkskiplayers")
            .unwrap_or("")
            .split(',')
            .map(Into::into)
            .collect();

        let cliffdebug: bool = parse_bool(gs, "cliffdebug", false)?;

        let formlinesteepness: f64 = parse_typed(gs, "formlinesteepness", 0.37)?;
        let formlineaddition: f64 = parse_typed(gs, "formlineaddition", 13.0)?;
        let dashlength: f64 = parse_typed(gs, "dashlength", 60.0)?;
        let gaplength: f64 = parse_typed(gs, "gaplength", 12.0)?;
        let minimumgap: u32 = parse_typed(gs, "minimumgap", 30)?;
        let label_depressions: bool = parse_bool(gs, "label_formlines_depressions", false)?;
        let remove_touching_contours: bool = parse_bool(gs, "remove_touching_contours", false)?;

        let depressions_color = parse_rgb(gs, "depressions_color", (200, 0, 200))?;
        let decorate_depressions = parse_bool(gs, "decorate_depressions", false)?;
        let render_nodepressions = parse_bool(gs, "render_nodepressions", true)?;
        let vector_output = parse_bool(gs, "vector_output", false)?;

        let batch = parse_bool(gs, "batch", false)?;
        if batch && processes == 0 {
            return Err(
                "Value of `processes` cannot be zero if parameter `batch` is 1"
                    .to_string()
                    .into(),
            );
        }
        Ok(Self {
            batch,
            processes,
            batch_header_threads,
            extract_threads,
            batch_point_memory_bytes,
            las_header_warning_tolerance,
            raster_max_extent,
            raster_max_dimension,
            raster_max_bytes,
            output_dxf,
            laz_parallel,
            experimental_use_in_memory_fs,
            vegeonly,
            cliffsonly,
            contoursonly,
            pnorthlinesangle,
            pnorthlineswidth,
            lazfolder,
            batchoutfolder,
            savetempfolders,
            savetempfiles,
            scalefactor,
            vege_bitmode,
            zoff,
            thinfactor,
            skipknolldetection,
            vegemode,
            xfactor,
            yfactor,
            zfactor,
            contour_interval,
            basemapcontours,
            detectbuildings,
            water_class,
            inidotknolls,
            smoothing,
            curviness,
            indexcontours,
            formline,
            depression_length,
            c1_limit,
            c2_limit,
            cliff_thin,
            steep_factor,
            flat_place,
            no_small_ciffs,
            zones,
            thresholds,
            greenshades,
            yellowheight,
            yellowthreshold,
            greenground,
            pointvolumefactor,
            pointvolumeexponent,
            greenhigh,
            topweight,
            greentone,
            vegezoffset,
            uglimit,
            uglimit2,
            addition,
            firstandlastreturnasground,
            firstandlastfactor,
            lastfactor,
            yellowfirstlast,
            vegethin,
            greendetectsize,
            proceed_yellows,
            med,
            med2,
            medyellow,
            water,
            buildings,
            waterele,
            buildingcolor,
            vectorconf,
            mtkskiplayers,
            cliffdebug,
            formlinesteepness,
            formlineaddition,
            dashlength,
            gaplength,
            minimumgap,
            label_depressions,
            remove_touching_contours,
            depressions_color,
            decorate_depressions,
            render_nodepressions,
            vector_output,
        })
    }
}

#[cfg(test)]
mod test {
    use std::path::Path;

    use super::Config;

    #[test]
    fn should_load_config_template_successfully() {
        Config::from_file(Path::new("pullauta.default.ini"))
            .expect("Could not load and parse the default config template");
    }

    #[test]
    fn malformed_config_values_return_config_errors() {
        let template = std::fs::read_to_string("pullauta.default.ini").unwrap();
        for (key, value) in [
            ("zone1", "1|broken|3|4"),
            ("thresold1", "1|2"),
            ("greenshades", "0.1|broken"),
            ("processes", "two"),
            ("batch_header_threads", "0"),
            ("batch_header_threads", "17"),
            ("scalefactor", "invalid"),
            ("scalefactor", "NaN"),
            ("las_header_warning_tolerance", "-1"),
            ("las_header_warning_tolerance", "NaN"),
            ("las_header_warning_tolerance", "inf"),
            ("raster_max_extent", "NaN"),
            ("raster_max_dimension", "0"),
            ("raster_max_mib", "0"),
            ("contour_interval", "0"),
            ("coordxfactor", "inf"),
            ("batch", "yes"),
            ("vegeonly", "true"),
        ] {
            let original = template
                .lines()
                .find(|line| {
                    line.split_once('=')
                        .is_some_and(|(name, _)| name.trim() == key)
                })
                .unwrap();
            let malformed = template.replacen(original, &format!("{key}={value}"), 1);
            let path = std::env::temp_dir().join(format!(
                "pullauta_invalid_config_{key}_{}.ini",
                std::process::id()
            ));
            std::fs::write(&path, malformed).unwrap();

            let error = match Config::from_file(&path) {
                Ok(_) => panic!("invalid `{key}` was accepted"),
                Err(error) => error,
            };
            assert!(error.to_string().contains(key), "{error}");

            std::fs::remove_file(path).unwrap();
        }
    }

    #[test]
    fn malformed_rgb_colors_return_config_errors() {
        let template = std::fs::read_to_string("pullauta.default.ini").unwrap();
        for (key, value) in [
            ("buildingcolor", "10,broken,30"),
            ("buildingcolor", "10,20"),
            ("depressions_color", "10,20,300"),
            ("depressions_color", "10,20,30,40"),
        ] {
            let original = template
                .lines()
                .find(|line| {
                    line.split_once('=')
                        .is_some_and(|(name, _)| name.trim() == key)
                })
                .unwrap();
            let malformed = template.replacen(original, &format!("{key}={value}"), 1);
            let path = std::env::temp_dir().join(format!(
                "pullauta_invalid_color_{key}_{}.ini",
                std::process::id()
            ));
            std::fs::write(&path, malformed).unwrap();

            let error = match Config::from_file(&path) {
                Ok(_) => panic!("invalid `{key}` was accepted"),
                Err(error) => error,
            };
            assert!(error.to_string().contains(key), "{error}");

            std::fs::remove_file(path).unwrap();
        }
    }

    #[test]
    fn omitted_optional_general_settings_use_their_defaults() {
        let template = std::fs::read_to_string("pullauta.default.ini").unwrap();
        let config_text = template
            .lines()
            .filter(|line| {
                ![
                    "processes",
                    "batch_header_threads",
                    "savetempfiles",
                    "savetempfolders",
                    "batch",
                    "las_header_warning_tolerance",
                ]
                .iter()
                .any(|key| line.starts_with(&format!("{key}=")))
            })
            .collect::<Vec<_>>()
            .join("\n");
        let path = std::env::temp_dir().join(format!(
            "pullauta_missing_settings_{}.ini",
            std::process::id()
        ));
        std::fs::write(&path, config_text).unwrap();

        let config = Config::from_file(&path).unwrap();
        assert_eq!(config.processes, 2);
        assert_eq!(config.batch_header_threads, 1);
        assert_eq!(config.las_header_warning_tolerance, 1.0);
        assert!(!config.savetempfiles);
        assert!(!config.savetempfolders);
        assert!(!config.batch);

        std::fs::remove_file(path).unwrap();
    }
}
