//! Search pipeline: embed the text query with MobileCLIP and run a CLIP
//! similarity search against the Memvid index.

use std::path::Path;

use anyhow::{Context, Result};
use memvid_core::{ClipModel, Memvid};

pub fn run(db: &Path, query: &str, top_k: usize, open_top: bool) -> Result<()> {
    anyhow::ensure!(
        db.exists(),
        "index {} not found — run `imgsearch index <dir>` first",
        db.display()
    );

    let clip = ClipModel::default_model().context("failed to load CLIP model")?;
    let query_embedding = clip
        .encode_text(query)
        .context("CLIP text encoding failed")?;

    let mut mem = Memvid::open(db).with_context(|| format!("failed to open {}", db.display()))?;
    let hits = mem
        .search_clip(&query_embedding, top_k)
        .context("CLIP search failed")?;

    if hits.is_empty() {
        println!("No matches for \"{query}\".");
        return Ok(());
    }

    println!("Top {} match(es) for \"{query}\":\n", hits.len());
    let mut top_path: Option<String> = None;
    for (rank, hit) in hits.iter().enumerate() {
        let path = mem
            .frame_by_id(hit.frame_id)
            .ok()
            .and_then(|f| f.uri)
            .unwrap_or_else(|| format!("frame#{}", hit.frame_id));

        // L2 distance is lower-is-better; map to a 0..1 similarity for readability.
        let similarity = 1.0 / (1.0 + hit.distance);
        println!("  {}. {path}  (similarity {:.3})", rank + 1, similarity);

        if rank == 0 {
            top_path = Some(path);
        }
    }

    if open_top && let Some(path) = top_path {
        println!("\nOpening {path}…");
        open::that(&path).with_context(|| format!("failed to open {path}"))?;
    }

    Ok(())
}
