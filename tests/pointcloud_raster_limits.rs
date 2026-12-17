#![cfg(not(target_family = "wasm"))]

use std::fs;
use std::io::{Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use las::point::Classification;
use las::{Header, Point, Writer};

struct RunDirectory(PathBuf);

impl RunDirectory {
    fn new(name: &str) -> Self {
        let path = Path::new(env!("CARGO_TARGET_TMPDIR"))
            .join(format!("raster-limits-{}-{name}", std::process::id()));
        fs::create_dir_all(path.join("input")).unwrap();
        Self(path)
    }

    fn run(&self, settings: &str, args: &[&str]) -> Output {
        fs::write(
            self.0.join("pullauta.ini"),
            format!("vegeonly=1\nvector_output=1\nprocesses=1\nlazfolder=input\n{settings}"),
        )
        .unwrap();
        Command::new(env!("CARGO_BIN_EXE_pullauta"))
            .current_dir(&self.0)
            .args(args)
            .output()
            .unwrap()
    }
}

impl Drop for RunDirectory {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn write_cloud(path: &Path, outlier: bool) {
    let mut writer = Writer::from_path(path, Header::default()).unwrap();
    for (x, y) in [(10.0, 20.0), (50.0, 20.0), (10.0, 60.0), (50.0, 60.0)] {
        writer
            .write_point(Point {
                x,
                y,
                z: 10.0,
                classification: Classification::Ground,
                number_of_returns: 1,
                return_number: 1,
                ..Point::default()
            })
            .unwrap();
    }
    if outlier {
        writer
            .write_point(Point {
                x: 2_010.0,
                y: 2_020.0,
                z: 10.0,
                classification: Classification::new(13).unwrap(),
                number_of_returns: 1,
                return_number: 1,
                ..Point::default()
            })
            .unwrap();
    }
    writer.close().unwrap();
    drop(writer);
    // Put the original maxima back into the LAS public header without altering the points.
    if outlier {
        set_header_maxima(path, 50.0, 60.0);
    }
}

fn set_header_maxima(path: &Path, max_x: f64, max_y: f64) {
    let mut file = fs::OpenOptions::new().write(true).open(path).unwrap();
    for (offset, value) in [(179, max_x), (195, max_y)] {
        file.seek(SeekFrom::Start(offset)).unwrap();
        file.write_all(&value.to_le_bytes()).unwrap();
    }
}

fn assert_rejected(output: Output, message: &str) -> String {
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert_eq!(output.status.code(), Some(1), "stderr: {stderr}");
    assert!(stderr.contains(message), "stderr: {stderr}");
    stderr.into_owned()
}

#[test]
fn outlier_with_normal_header_is_rejected_in_single_and_batch_modes() {
    let single = RunDirectory::new("single");
    for name in ["sheet.las", "sheet.laz"] {
        write_cloud(&single.0.join(name), true);
        let stderr = assert_rejected(single.run("", &[name]), "outside expected LAS bounds");
        assert!(stderr.contains(name), "{stderr}");
        assert!(stderr.contains("1001 x 1001 cells"), "{stderr}");
        assert!(stderr.contains("12024012 estimated bytes"), "{stderr}");
    }
    assert!(!single.0.join("temp/vegetation.png").exists());

    for budget in [0, 16] {
        let batch = RunDirectory::new(&format!("batch-{budget}"));
        let source = batch.0.join("input/sheet.las");
        let settings = format!("batch=1\nsavetempfolders=1\nbatch_point_memory_mib={budget}\n");
        write_cloud(&source, true);
        let stderr = assert_rejected(batch.run(&settings, &[]), "outside expected LAS bounds");
        assert!(stderr.contains("sheet.las"), "{stderr}");
        assert!(stderr.contains("1001 x 1001 cells"), "{stderr}");
        assert!(!batch.0.join("temp_staging/sheet.xyz.bin").exists());
        assert!(!batch.0.join("temp_sheet_dir/vegetation.png").exists());

        write_cloud(&source, false);
        let output = batch.run(&settings, &[]);
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert!(batch.0.join("temp_sheet_dir/vegetation.png").exists());
    }
}

#[test]
fn oversized_header_and_crop_are_rejected_before_processing_points() {
    let batch = RunDirectory::new("header-and-crop");
    let source = batch.0.join("input/sheet.las");
    write_cloud(&source, false);
    set_header_maxima(&source, 100_000.0, 100_000.0);
    assert_rejected(batch.run("batch=1\n", &[]), "exceeding the extent limit");
    set_header_maxima(&source, 5_000.0, 5_000.0);
    assert_rejected(
        batch.run("batch=1\nsavetempfiles=1\nraster_max_mib=1\n", &[]),
        "batch map or undergrowth crop raster",
    );
    assert!(!batch.0.join("out/sheet_undergrowth.pgw").exists());
}

#[test]
fn heightmap_and_vegetation_limits_apply_at_their_own_resolutions() {
    let single = RunDirectory::new("raster-resolution");
    fs::write(
        single.0.join("sheet.xyz"),
        "10 20 10 2 1 1\n2010 2020 10 2 1 1\n",
    )
    .unwrap();
    assert_rejected(
        single.run("raster_max_mib=1\n", &["sheet.xyz"]),
        "heightmap raster 1001 x 1001",
    );

    write_cloud(&single.0.join("sheet.las"), false);
    assert_rejected(
        single.run(
            "scalefactor=1000\ngreendetectsize=100\nraster_max_dimension=100\n",
            &["sheet.las"],
        ),
        "vegetation yellow raster",
    );
    let output = single.run("coordxfactor=-2\ncoordyfactor=0.5\n", &["sheet.las"]);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(single.0.join("temp/vegetation.png").exists());
}
