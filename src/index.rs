//! Indexing pipeline: walk a directory, embed each image with MobileCLIP,
//! and store the vectors in a Memvid `.mv2` file.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use memvid_core::{ClipModel, Memvid, PutOptions};
use walkdir::WalkDir;

/// Image extensions we know CLIP can embed.
const SUPPORTED_EXTENSIONS: &[&str] = &["jpg", "jpeg", "png", "webp", "gif", "bmp"];

pub fn run(db: &Path, dir: &Path) -> Result<()> {
    anyhow::ensure!(dir.is_dir(), "{} is not a directory", dir.display());

    let images = discover_images(dir);
    anyhow::ensure!(
        !images.is_empty(),
        "no supported images found under {}",
        dir.display()
    );
    println!("Found {} image(s). Loading CLIP model…", images.len());

    // MobileCLIP-S2, 512-dim. Downloads weights on first use.
    let clip = ClipModel::default_model().context("failed to load CLIP model")?;

    // Append to an existing index, or create a fresh one.
    let mut mem = if db.exists() {
        Memvid::open(db).with_context(|| format!("failed to open {}", db.display()))?
    } else {
        Memvid::create(db).with_context(|| format!("failed to create {}", db.display()))?
    };
    mem.enable_clip().context("failed to enable CLIP index")?;

    // Frames are assigned ids in insertion order at commit time, starting from
    // the current committed count. `put_*` returns a WAL sequence number — not
    // the frame id — so we track the id ourselves to keep the CLIP index aligned.
    let mut next_frame_id = mem.frame_count() as u64;
    let mut indexed = 0usize;
    for path in &images {
        match embed_and_store(&mut mem, &clip, path, next_frame_id) {
            Ok(()) => {
                next_frame_id += 1;
                indexed += 1;
                println!("  [{indexed}/{}] {}", images.len(), path.display());
            }
            Err(e) => eprintln!("  skipped {} ({e:#})", path.display()),
        }
    }

    mem.commit().context("failed to commit index")?;
    println!("Indexed {indexed} image(s) into {}", db.display());
    Ok(())
}

/// Embed one image and record it. The payload stores the path (not the image
/// bytes), so the `.mv2` file stays small and images are never duplicated.
fn embed_and_store(mem: &mut Memvid, clip: &ClipModel, path: &Path, frame_id: u64) -> Result<()> {
    let embedding = clip
        .encode_image_file(path)
        .with_context(|| format!("CLIP encode failed for {}", path.display()))?;

    let abs = path
        .canonicalize()
        .unwrap_or_else(|_| path.to_path_buf())
        .to_string_lossy()
        .into_owned();
    let name = path
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| abs.clone());

    let options = PutOptions::builder()
        .title(name)
        .uri(abs.clone())
        .tag("kind", "image")
        .build();

    mem.put_bytes_with_options(abs.as_bytes(), options)
        .context("put_bytes_with_options failed")?;
    mem.add_clip_embedding(frame_id, embedding)
        .context("add_clip_embedding failed")?;
    Ok(())
}

fn discover_images(dir: &Path) -> Vec<PathBuf> {
    WalkDir::new(dir)
        .into_iter()
        .filter_map(Result::ok)
        .filter(|e| e.file_type().is_file())
        .map(|e| e.into_path())
        .filter(|p| is_supported(p))
        .collect()
}

fn is_supported(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .map(|e| SUPPORTED_EXTENSIONS.contains(&e.to_ascii_lowercase().as_str()))
        .unwrap_or(false)
}
