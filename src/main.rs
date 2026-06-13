//! imgsearch — semantic image search over a local folder.
//!
//! Uses MobileCLIP-S2 embeddings (via `memvid-core`) to index images and
//! retrieve them with natural-language queries. All vectors live in a single
//! portable `.mv2` file; original images stay where they are on disk.

mod index;
mod search;

use std::path::PathBuf;

use anyhow::Result;
use clap::{Parser, Subcommand};

const DEFAULT_DB: &str = "images.mv2";

#[derive(Parser)]
#[command(
    name = "imgsearch",
    version,
    about = "Natural-language image search powered by CLIP + Memvid"
)]
struct Cli {
    /// Path to the Memvid database file.
    #[arg(long, global = true, default_value = DEFAULT_DB)]
    db: PathBuf,

    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Recursively scan a directory and index every supported image.
    Index {
        /// Directory to scan for images.
        dir: PathBuf,
    },

    /// Search the index with a natural-language query.
    Search {
        /// Query text, e.g. "a black cat sleeping on a couch".
        query: String,

        /// Number of results to return.
        #[arg(long, short = 'k', default_value_t = 5)]
        top_k: usize,

        /// Open the top result in the OS default image viewer.
        #[arg(long)]
        open: bool,
    },
}

fn main() -> Result<()> {
    let cli = Cli::parse();

    match cli.command {
        Command::Index { dir } => index::run(&cli.db, &dir),
        Command::Search { query, top_k, open } => search::run(&cli.db, &query, top_k, open),
    }
}
