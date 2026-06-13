# imgsearch

**Search your images by what's *in* them — not by filename.** A fast, fully-local
CLI that finds pictures from plain-English descriptions like *"a black cat sleeping
on a couch"* or *"an orange and purple sunset"*.

Built in Rust. CLIP for understanding, **[Memvid](https://memvid.com) as the memory
layer** — every embedding, index, and bit of metadata lives in a single portable
`.mv2` file. No database server, no cloud, no API keys, no internet after setup.

---

## Problem

Everyone has thousands of photos and screenshots scattered across folders. Finding
one means scrolling endlessly or remembering a filename like `IMG_4821.jpg`. Tags
and folders rot the moment you stop maintaining them. Cloud photo search exists, but
it means uploading your private library to someone else's servers.

There's no good answer for **private, local, semantic** image search that you can
point at any folder and just *ask*.

## Solution

`imgsearch` indexes a directory of images by their visual content using
**MobileCLIP-S2** embeddings, and lets you retrieve them with natural language. The
text query and the images are projected into the same vector space, so "a red sports
car" matches the right photo even if the file is named `2019_trip_0042.jpg`.

The entire searchable memory — vectors, the CLIP similarity index, and the path
metadata that links results back to your files — is stored by **Memvid** in one
self-contained `.mv2` file. Your original images never move and are never duplicated.

## Why now

- **MobileCLIP** makes CLIP-quality embeddings cheap enough to run locally on a laptop.
- **Memvid** collapses the usual RAG stack (vector DB + metadata store + index files)
  into a single portable file — no infra to run, trivial to ship and back up.
- Together they make *private, offline, zero-infrastructure* semantic search practical.

## Architecture

```
                 indexing                                   search
   ┌────────────┐                              ┌──────────────────────┐
   │  image dir │                              │  "a black cat ..."    │
   └─────┬──────┘                              └───────────┬───────────┘
         │ walk + filter (jpg/png/webp/…)                  │ encode_text
         ▼                                                 ▼
   ┌────────────┐   encode_image    ┌────────┐      ┌────────────┐
   │ MobileCLIP │ ────────────────► │ vector │      │ MobileCLIP │
   │   (vision) │                   │ 512-d  │      │   (text)   │
   └────────────┘                   └───┬────┘      └─────┬──────┘
                                        │ add_clip_embedding │ search_clip
                                        ▼                    ▼
                            ┌─────────────────────────────────────┐
                            │   Memvid  ·  images.mv2 (the memory) │
                            │   CLIP index + frame metadata (path) │
                            └─────────────────────────────────────┘
```

- **CLIP layer** — `memvid-core`'s MobileCLIP-S2 encoder (ONNX) turns images and text
  into 512-dim vectors.
- **Memory layer** — `memvid-core` stores the embeddings in its CLIP index and the
  original file path in each frame's metadata, then commits everything to one `.mv2`.
- **Retrieval** — text query → embedding → CLIP similarity search → ranked file paths.
  Lower L2 distance = closer match (shown as a 0–1 similarity score).

Results are returned ranked, and `--open` launches the top hit in your OS's default
viewer (Linux/macOS/Windows).

## Setup

Requires the Rust toolchain.

```bash
# 1. Fetch the MobileCLIP-S2 weights once (~190 MB → ~/.memvid/models)
./scripts/download-models.sh

# 2. Build
cargo build --release
```

> `memvid-core` doesn't auto-download models yet, so the script grabs them up front.
> After this, everything runs **offline**.

## Usage

```bash
# Index a folder (recursive). Creates/updates images.mv2
imgsearch index ~/Pictures

# Search
imgsearch search "a black cat sleeping on a couch"
imgsearch search "mountain landscape during sunset" --top-k 10
imgsearch search "people working in an office" --open   # opens the best match

# Use a custom database file
imgsearch --db trips.mv2 index ~/Pictures/trips
imgsearch --db trips.mv2 search "a red sports car on a highway"
```

### Try it immediately

The repo ships with a tiny sample set:

```bash
imgsearch --db demo.mv2 index testimages
imgsearch --db demo.mv2 search "an orange and purple sunset"
# → testimages/sunset_gradient.png
```

## Supported formats

JPG, JPEG, PNG, WEBP, GIF, BMP.

## How it maps to the spec

| Capability                         | Implementation                                  |
|------------------------------------|-------------------------------------------------|
| Recursive image discovery          | `walkdir` over the target directory             |
| CLIP semantic matching             | MobileCLIP-S2 via `memvid-core` (ONNX)          |
| Local vector storage (memory layer)| Memvid CLIP index inside a single `.mv2`        |
| Path metadata                      | stored in each Memvid frame's `uri`             |
| No image duplication               | frame payload is the *path*, not the image bytes|
| Cross-platform open                | `open` crate                                    |
| Offline operation                  | no network after model download                 |
