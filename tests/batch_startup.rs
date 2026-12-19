#![cfg(not(target_family = "wasm"))]

use las::point::Classification;
use las::{Header, Point, Writer};
use std::fs;
use std::path::PathBuf;
use std::process::Command;

struct RunDirectory(PathBuf);

impl RunDirectory {
    fn new(name: &str) -> Self {
        let path = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
            .join(format!("batch-startup-{}-{name}", std::process::id()));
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
    let run = RunDirectory::new("existing");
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
        assert!(stderr.contains("[batch startup] discovery_ms="), "{stderr}");
        assert!(!run.0.join("temp").exists());
    }

    fs::copy(
        run.0.join("input/sheet.las"),
        run.0.join("input/context.las"),
    )
    .unwrap();
    let output = Command::new(env!("CARGO_BIN_EXE_pullauta"))
        .current_dir(&run.0)
        .env("RUST_LOG", "info")
        .args(["batch-targets", "targets.txt"])
        .output()
        .unwrap();
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "{stderr}");
    assert!(
        stderr.contains("Found 2 input files, 0 of which need to be processed"),
        "{stderr}"
    );
    assert!(!run.0.join("temp_staging").exists());
}

#[test]
fn large_batch_reads_headers_and_reports_errors_in_path_order() {
    let run = RunDirectory::new("large");
    fs::write(
        run.0.join("pullauta.ini"),
        "batch=1\nlazfolder=input\nbatchoutfolder=output\nbatch_header_threads=4\n",
    )
    .unwrap();
    let source = run.0.join("input/sheet000.las");
    let mut writer = Writer::from_path(&source, Header::default()).unwrap();
    writer
        .write_point(Point {
            x: 10.0,
            y: 20.0,
            z: 5.0,
            ..Point::default()
        })
        .unwrap();
    writer.close().unwrap();
    drop(writer);
    for index in 0..80 {
        if index != 0 {
            fs::copy(&source, run.0.join(format!("input/sheet{index:03}.las"))).unwrap();
        }
        fs::write(run.0.join(format!("output/sheet{index:03}.png")), []).unwrap();
    }
    let invoke = || {
        Command::new(env!("CARGO_BIN_EXE_pullauta"))
            .current_dir(&run.0)
            .env("RUST_LOG", "info")
            .output()
            .unwrap()
    };
    let output = invoke();
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "{stderr}");
    assert!(
        stderr.contains("Found 80 input files, 0 of which need to be processed"),
        "{stderr}"
    );

    fs::write(run.0.join("input/sheet002.las"), []).unwrap();
    fs::write(run.0.join("input/sheet070.las"), []).unwrap();
    let output = invoke();
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(!output.status.success(), "{stderr}");
    assert!(stderr.contains("sheet002.las"), "{stderr}");
    assert!(!stderr.contains("sheet070.las"), "{stderr}");
}

#[test]
#[ignore = "manual warm-cache startup timing on the current filesystem"]
fn compare_header_reader_counts() {
    let run = RunDirectory::new("timing");
    let source = run.0.join("input/sheet0000.las");
    let mut writer = Writer::from_path(&source, Header::default()).unwrap();
    writer
        .write_point(Point {
            x: 10.0,
            y: 20.0,
            z: 5.0,
            ..Point::default()
        })
        .unwrap();
    writer.close().unwrap();
    drop(writer);
    for index in 0..1000 {
        if index != 0 {
            fs::copy(&source, run.0.join(format!("input/sheet{index:04}.las"))).unwrap();
        }
        fs::write(run.0.join(format!("output/sheet{index:04}.png")), []).unwrap();
    }
    for threads in [1, 4, 4, 1, 1, 4] {
        fs::write(
            run.0.join("pullauta.ini"),
            format!(
                "batch=1\nlazfolder=input\nbatchoutfolder=output\nbatch_header_threads={threads}\n"
            ),
        )
        .unwrap();
        let output = Command::new(env!("CARGO_BIN_EXE_pullauta"))
            .current_dir(&run.0)
            .env("RUST_LOG", "info")
            .output()
            .unwrap();
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(output.status.success(), "{stderr}");
        let timing = stderr
            .lines()
            .find(|line| line.contains("discovery_ms="))
            .unwrap();
        eprintln!("threads={threads} {timing}");
    }
}
