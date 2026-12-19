#![cfg(not(target_family = "wasm"))]

use las::point::Classification;
use las::{Header, Point, Writer};
use std::fs;
use std::path::PathBuf;
use std::process::Command;

struct RunDirectory(PathBuf);

impl RunDirectory {
    fn new() -> Self {
        let path = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
            .join(format!("batch-startup-{}", std::process::id()));
        fs::create_dir_all(path.join("input")).unwrap();
        fs::create_dir_all(path.join("output")).unwrap();
        fs::write(
            path.join("pullauta.ini"),
            "batch=1\nlazfolder=input\nbatchoutfolder=output\n",
        )
        .unwrap();
        Self(path)
    }
}

impl Drop for RunDirectory {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn batch_startup_reports_inputs_and_skips_existing_outputs() {
    let run = RunDirectory::new();
    let mut writer = Writer::from_path(run.0.join("input/sheet.las"), Header::default()).unwrap();
    writer
        .write_point(Point {
            x: 10.0,
            y: 20.0,
            z: 5.0,
            classification: Classification::Ground,
            ..Point::default()
        })
        .unwrap();
    writer.close().unwrap();
    drop(writer);
    fs::write(run.0.join("output/sheet.png"), []).unwrap();
    fs::write(run.0.join("targets.txt"), "sheet.las\n").unwrap();

    for args in [vec![], vec!["batch-targets", "targets.txt"]] {
        let output = Command::new(env!("CARGO_BIN_EXE_pullauta"))
            .current_dir(&run.0)
            .env("RUST_LOG", "info")
            .args(args)
            .output()
            .unwrap();
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(output.status.success(), "{stderr}");
        assert!(
            stderr.contains("Reading headers for 1 input files"),
            "{stderr}"
        );
        assert!(
            stderr.contains("Found 1 input files, 0 of which need to be processed"),
            "{stderr}"
        );
        assert!(!run.0.join("temp").exists());
    }
}
