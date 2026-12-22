//! No test of the workspace writes to the system temp dir (`/tmp` on Linux):
//! the machine's rule is that data never goes there. Tests write next to their
//! binary (`test_scratch()` in each crate, `CARGO_TARGET_TMPDIR` in integration
//! tests). CPU only: reads the sources.

use std::path::{Path, PathBuf};

fn rust_files(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = std::fs::read_dir(dir) else { return };
    for e in entries.flatten() {
        let p = e.path();
        if p.is_dir() {
            rust_files(&p, out);
        } else if p.extension().is_some_and(|x| x == "rs") {
            out.push(p);
        }
    }
}

#[test]
fn no_source_uses_the_system_temp_dir() {
    let crates = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap().to_path_buf();
    let mut files = Vec::new();
    rust_files(&crates, &mut files);
    assert!(files.len() > 50, "found only {} sources under {}", files.len(), crates.display());
    // Built from pieces so this file does not match itself.
    let patterns = [["std::env::", "temp_dir()"].concat(), ["\"/", "tmp/"].concat()];
    let mut hits = Vec::new();
    for f in &files {
        let text = std::fs::read_to_string(f).unwrap();
        for (i, line) in text.lines().enumerate() {
            if patterns.iter().any(|p| line.contains(p.as_str())) {
                hits.push(format!("{}:{}: {}", f.display(), i + 1, line.trim()));
            }
        }
    }
    assert!(hits.is_empty(), "{} uses of the system temp dir:\n{}", hits.len(), hits.join("\n"));
}
