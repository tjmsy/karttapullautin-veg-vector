//! Row-streamed, 4-connected component indexing.
//!
//! Horizontal runs are joined against the previous row. The earliest run is
//! always the root, preserving raster order even when a later row joins regions.

use super::raster::{CellMask, Component};

struct Run {
    x0: usize,
    x1: usize,
    y: usize,
}

// One run plus its union-find parent and final component owner.
pub(super) const INDEX_BYTES_PER_RUN: usize =
    std::mem::size_of::<Run>() + 2 * std::mem::size_of::<usize>();

pub(super) struct ComponentIndex {
    width: usize,
    height: usize,
    runs: Vec<Run>,
    parents: Vec<usize>,
    previous: std::ops::Range<usize>,
}

impl ComponentIndex {
    pub fn new(width: usize) -> Self {
        Self {
            width,
            height: 0,
            runs: Vec::new(),
            parents: Vec::new(),
            previous: 0..0,
        }
    }

    fn root(&mut self, mut i: usize) -> usize {
        while self.parents[i] != i {
            self.parents[i] = self.parents[self.parents[i]];
            i = self.parents[i];
        }
        i
    }

    pub(super) fn run_count(&self) -> usize {
        self.runs.len()
    }

    /// Rows may arrive in separate strips, provided their global order is kept.
    pub fn push_row(&mut self, row: &[bool]) {
        assert_eq!(row.len(), self.width);
        self.push_row_with(|x| row[x]);
    }

    pub fn push_row_with(&mut self, on: impl Fn(usize) -> bool) {
        let start = self.runs.len();
        let mut x = 0;
        let mut previous = self.previous.start;
        while x < self.width {
            if !on(x) {
                x += 1;
                continue;
            }
            let x0 = x;
            x += 1;
            while x < self.width && on(x) {
                x += 1;
            }
            let x1 = x;
            let id = self.runs.len();
            self.runs.push(Run {
                x0,
                x1,
                y: self.height,
            });
            self.parents.push(id);
            // Half-open intervals must overlap, so diagonal contact stays separate.
            while previous < self.previous.end && self.runs[previous].x1 <= x0 {
                previous += 1;
            }
            let mut neighbor = previous;
            while neighbor < self.previous.end && self.runs[neighbor].x0 < x {
                let a = self.root(id);
                let b = self.root(neighbor);
                self.parents[a.max(b)] = a.min(b);
                neighbor += 1;
            }
            // The run-end check already established that this cell is off.
            if x < self.width {
                x += 1;
            }
        }
        self.previous = start..self.runs.len();
        self.height += 1;
    }

    pub fn finish(self) -> Vec<Component> {
        self.into_components(|_| true).collect()
    }

    pub fn into_components(
        mut self,
        keep: impl Fn(usize) -> bool,
    ) -> impl Iterator<Item = Component> {
        // First gather bounds, then allocate the same cropped masks as the
        // original flood fill. No per-pixel visited bitmap or flood stack.
        let mut components: Vec<Component> = Vec::new();
        let mut owners = vec![usize::MAX; self.runs.len()];
        for i in 0..self.runs.len() {
            let root = self.root(i);
            let run = &self.runs[i];
            if owners[root] == usize::MAX {
                owners[root] = components.len();
                components.push(Component {
                    x0: run.x0,
                    y0: run.y,
                    w: 0,
                    h: 0,
                    cells: 0,
                    mask: CellMask::default(),
                });
            }
            let component = &mut components[owners[root]];
            // w/h temporarily store the exclusive maximum coordinates.
            component.x0 = component.x0.min(run.x0);
            component.w = component.w.max(run.x1);
            component.h = run.y + 1;
            component.cells += run.x1 - run.x0;
            owners[i] = owners[root];
        }
        for component in &mut components {
            component.w -= component.x0;
            component.h -= component.y0;
        }
        drop(self.parents);
        // Reuse the owner array as linked lists of runs. Only the component
        // requested by the caller needs a dense mask.
        let mut heads = vec![usize::MAX; components.len()];
        for (i, owner) in owners.iter_mut().enumerate().rev() {
            *owner = std::mem::replace(&mut heads[*owner], i);
        }
        components
            .into_iter()
            .zip(heads)
            .filter_map(move |(mut component, mut i)| {
                if !keep(component.cells) {
                    return None;
                }
                component.mask = CellMask::new(component.w * component.h);
                while i != usize::MAX {
                    let run = &self.runs[i];
                    let offset = (run.y - component.y0) * component.w + run.x0 - component.x0;
                    component.mask.set_run(offset, offset + run.x1 - run.x0);
                    i = owners[i];
                }
                Some(component)
            })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_later_strip_joins_both_earlier_components() {
        let mut index = ComponentIndex::new(5);
        index.push_row(&[true, true, false, true, true]);
        index.push_row(&[true; 5]);
        let components = index.finish();
        assert_eq!(components.len(), 1);
        assert_eq!(components[0].cells, 9);
        assert_eq!((components[0].w, components[0].h), (5, 2));
    }

    #[test]
    fn uniform_forest_stores_one_run_per_row() {
        let mut index = ComponentIndex::new(10_000);
        for _ in 0..100 {
            index.push_row(&vec![true; 10_000]);
        }
        assert_eq!(index.runs.len(), 100);
        assert_eq!(index.finish()[0].cells, 1_000_000);
    }

    #[test]
    fn run_scanning_evaluates_each_cell_once() {
        let row = [false, true, true, false, true, false, true, true];
        let calls = std::cell::Cell::new(0);
        let mut index = ComponentIndex::new(row.len());

        index.push_row_with(|x| {
            calls.set(calls.get() + 1);
            row[x]
        });

        assert_eq!(calls.get(), row.len());
        assert_eq!(index.finish().iter().map(|c| c.cells).sum::<usize>(), 5);
    }
}
