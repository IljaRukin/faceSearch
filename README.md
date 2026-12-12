# Face Search Scraper

## image scrapper

This script uses Playwright to open a page, scroll until it reaches the bottom, and download images that appear while the page loads dynamically.

Example commands:

```bash
python scrapper.py "https://mm-alicante.fotonad.com/set/c250414b-fd6c-40bc-844c-db20759645d3" "alicante"
python scrapper.py "https://www.pictrs.com/sven/4472005/langdistanz-und-halbdistanz?l=de" "moritzburg"
```

## face detector

Scans the photos in a folder (or a glob of folders) and logs every image whose face matches the reference image or whose number matches the bib number. Matches are printed to the console, appended to `<folder>_found.log`, and copied to `<folder>_found`.

- `-img <reference.jpg> [more.jpg ...]` enables face matching. Multiple reference photos are all used (best match wins), which helps when the athlete appears at different angles/lighting.
- `--face-model antelopev2` (default) uses the more accurate ResNet-100 recognition model; it falls back to `buffalo_l` automatically if the download is unavailable. `buffalo_l` is a lighter ResNet-50 alternative.
- `--threshold 0.35` controls face similarity. Matches below the threshold are retried with horizontal-flip TTA and, for large images or missed detections, a higher-resolution pass.
- `--det-size 640` controls face detector input size. Lower values are faster but can miss small faces; `480` is a useful speed/recall tradeoff for large batches.
- `-num <bib>` enables bib number OCR. Tokens must contain the bib as a complete number (`56`, `B56`, `S6` after common OCR confusions), so `560` and `56L` no longer match `56`. For 4+ digit targets, a trailing OCR letter is tolerated (`6154A` matches `6154`). Adjacent OCR boxes on the same line are also joined, which recovers split reads such as `615` + `4`.
- Large images are OCR'd at a fast resolution first and automatically retried at higher resolution only when no match is found.
- Shell-style globs are expanded to multiple folders. Output goes to one folder; duplicate names are deduplicated and conflicting names are prefixed with the source folder. Folders ending in `_found` are skipped automatically.

```bash
python -m detector moritzburg -img reference.jpg -num 56
python -m detector moritzburg -img reference.jpg
python -m detector moritzburg -num 56
python -m detector moritzburg -img front.jpg profile.jpg -num 56
python -m detector "alicante*" -img Alicante.jpg -num 6154 --out alicante_found
```

Device selection: face inference uses GPU (CUDA) by default and falls back to CPU if unavailable; add `-cpu` to force CPU. OCR runs on CPU by default because the small PP-OCR models are faster there; add `--ocr-gpu` to run OCR on the GPU as well. Requires `onnxruntime-gpu` plus the `nvidia-*-cu12` packages; GPU needs a driver that supports CUDA 12.x.

### Model notes for a 4 GB laptop GPU (RTX 2050)

- `antelopev2` (SCRFD-10GF + ResNet-100/Glint360K, ~450 MB) fits comfortably and is more accurate than `buffalo_l` (~330 MB).
- The bundled `rapidocr-onnxruntime` uses PP-OCRv3. Upgrading to PP-OCRv4/v5 (`rapidocr` or PaddleOCR) improves digit OCR further, especially for small/bent bibs; the current multi-scale pipeline already fixes the common scale/matching failures.
- Running face detection/recognition on the GPU and OCR on the CPU keeps VRAM free for the higher-resolution face retry pass.
