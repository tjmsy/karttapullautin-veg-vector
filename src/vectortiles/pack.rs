//! Package disjoint vegetation MVT directories without polygonising again.

use super::{finish_archive, pmtiles};
use anyhow::{Context, ensure};
use std::fs;
use std::path::{Path, PathBuf};

struct Tile {
    id: u64,
    z: u8,
    x: u32,
    y: u32,
    path: PathBuf,
}

/// Read raw z/x/y.pbf files from each root. Tile coordinates must be unique.
pub fn pack_vegetation_tiles(roots: &[PathBuf], output: &Path) -> anyhow::Result<usize> {
    let mut tiles = Vec::new();
    for root in roots {
        for zoom in fs::read_dir(root).with_context(|| format!("read {}", root.display()))? {
            let zoom = zoom?;
            let z = zoom.file_name().to_string_lossy().parse::<u8>()?;
            ensure!(matches!(z, 13 | 14), "unsupported vegetation zoom {z}");
            let limit = 1 << z;
            for column in fs::read_dir(zoom.path())? {
                let column = column?;
                let x = column.file_name().to_string_lossy().parse::<u32>()?;
                ensure!(x < limit, "invalid x coordinate at z{z}: {x}");
                for entry in fs::read_dir(column.path())? {
                    let entry = entry?;
                    let path = entry.path();
                    ensure!(
                        path.extension().is_some_and(|ext| ext == "pbf")
                            && entry.file_type()?.is_file(),
                        "expected a raw tile file at {}",
                        path.display()
                    );
                    let y = path
                        .file_stem()
                        .context("missing y coordinate")?
                        .to_string_lossy()
                        .parse::<u32>()?;
                    ensure!(y < limit, "invalid y coordinate at z{z}: {y}");
                    tiles.push(Tile {
                        id: pmtiles::tile_id(z, x, y),
                        z,
                        x,
                        y,
                        path,
                    });
                }
            }
        }
    }
    tiles.sort_unstable_by_key(|tile| tile.id);
    let first = tiles.first().context("no vegetation tiles to pack")?;
    for pair in tiles.windows(2) {
        ensure!(
            pair[0].id != pair[1].id,
            "duplicate tile {}/{}/{}",
            pair[0].z,
            pair[0].x,
            pair[0].y
        );
    }
    let max_zoom = tiles.last().context("no vegetation tiles to pack")?.z;
    let (mut min_x, mut min_y, mut max_x, mut max_y) = (u32::MAX, u32::MAX, 0, 0);
    fs::create_dir_all(output)?;
    let mut writer = pmtiles::PmtilesWriter::create(&output.join("map.pmtiles"))?;
    for tile in &tiles {
        let bytes =
            fs::read(&tile.path).with_context(|| format!("read {}", tile.path.display()))?;
        ensure!(!bytes.is_empty(), "empty tile {}", tile.path.display());
        writer.write_tile(tile.id, &bytes)?;
        if tile.z == max_zoom {
            (min_x, min_y, max_x, max_y) = (
                min_x.min(tile.x),
                min_y.min(tile.y),
                max_x.max(tile.x),
                max_y.max(tile.y),
            );
        }
    }
    finish_archive(
        writer,
        output,
        first.z,
        max_zoom,
        (min_x, min_y, max_x, max_y),
        true,
    )?;
    Ok(tiles.len())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packs_disjoint_roots_in_either_order_and_preserves_output_on_duplicate() {
        let directory =
            std::env::temp_dir().join(format!("vegetation_pack_{:016x}", rand::random::<u64>()));
        let west = directory.join("west");
        let east = directory.join("east");
        for (root, relative, data) in [
            (&west, "13/100/200.pbf", b"overview".as_slice()),
            (&west, "14/200/400.pbf", b"west".as_slice()),
            (&east, "14/202/400.pbf", b"east".as_slice()),
        ] {
            let path = root.join(relative);
            fs::create_dir_all(path.parent().unwrap()).unwrap();
            fs::write(path, data).unwrap();
        }
        let output = directory.join("out");
        let path = output.join("map.pmtiles");
        assert_eq!(
            pack_vegetation_tiles(&[east.clone(), west.clone()], &output).unwrap(),
            3
        );
        let first = fs::read(&path).unwrap();
        assert_eq!(
            pmtiles::read_tile(&path, pmtiles::tile_id(14, 202, 400))
                .unwrap()
                .unwrap(),
            b"east"
        );
        assert_eq!(
            pack_vegetation_tiles(&[west.clone(), east], &output).unwrap(),
            3
        );
        assert_eq!(fs::read(&path).unwrap(), first);
        let result = pack_vegetation_tiles(&[west.clone(), west], &output).unwrap_err();
        assert!(result.to_string().contains("duplicate tile"));
        assert_eq!(fs::read(&path).unwrap(), first);
        fs::remove_dir_all(directory).unwrap();
    }
}
