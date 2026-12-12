import argparse
import filecmp
import glob
import logging
import os
import re
import shutil
import site
import sys
from pathlib import Path

import cv2
import numpy as np
import onnxruntime
from rapidocr_onnxruntime import RapidOCR
from insightface.app import FaceAnalysis
from insightface.utils import ensure_available

FACE_THRESHOLD_DEFAULT = 0.35
FACE_MODEL_DEFAULT = "antelopev2"
FACE_MODEL_FALLBACK = "buffalo_l"
FACE_DET_THRESHOLD = 0.25
FACE_RETRY_MARGIN = 0.15
FACE_HIGH_RES_PIXELS = 2_000_000
FACE_HIGH_RES_SIZES = [(640, 640), (1280, 1280)]
OCR_MIN_SCORE = 0.15
OCR_FAST_SIDE = 1920
OCR_MID_SIDE = 3200
OCR_FULL_SIDE = 4000
OCR_DET_MAX_SIDE = 4000
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

DIGIT_CONFUSIONS = str.maketrans({
    "O": "0", "o": "0", "Q": "0", "D": "0",
    "I": "1", "i": "1", "l": "1", "|": "1", "!": "1", "]": "1",
    "Z": "2", "z": "2",
    "E": "3",
    "A": "4", "a": "4",
    "S": "5", "s": "5",
    "G": "6", "b": "6",
    "T": "7",
    "B": "8",
    "g": "9", "q": "9",
})

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("analyze")


def select_device(gpu_requested: bool):
    if not gpu_requested:
        return False
    if "CUDAExecutionProvider" in onnxruntime.get_available_providers():
        return True
    log.warning("GPU requested (-gpu) but CUDA is unavailable, falling back to CPU")
    return False


def face_providers(use_gpu: bool):
    if use_gpu:
        return ["CUDAExecutionProvider", "CPUExecutionProvider"]
    return ["CPUExecutionProvider"]


def add_cuda_dlls():
    paths = []
    for sp in site.getsitepackages():
        nvidia = Path(sp) / "nvidia"
        if not nvidia.is_dir():
            continue
        for d in sorted(nvidia.iterdir()):
            bin_dir = d / "bin"
            if bin_dir.is_dir():
                paths.append(str(bin_dir))
    if paths:
        os.environ["PATH"] = os.pathsep.join(paths) + os.pathsep + os.environ.get("PATH", "")
        log.info("Added CUDA DLL paths: %s", "; ".join(paths))


def read_image(path: Path):
    data = np.fromfile(str(path), dtype=np.uint8)
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def prepare_model_dir(name: str):
    try:
        model_dir = ensure_available("models", name, root="~/.insightface")
    except Exception as ex:
        log.warning("could not download face model %s: %s", name, ex)
        return None
    path = Path(model_dir)
    nested = path / name
    if nested.is_dir() and not any(path.glob("*.onnx")):
        log.info("Flattening nested model directory %s", nested)
        for item in nested.iterdir():
            target = path / item.name
            if target.exists():
                if target.is_dir():
                    shutil.rmtree(target)
                else:
                    target.unlink()
            shutil.move(str(item), str(target))
        nested.rmdir()
    return path


def load_face_app(use_gpu: bool, model_name: str, det_size: int = 640):
    providers = face_providers(use_gpu)
    names = [model_name]
    if model_name != FACE_MODEL_FALLBACK:
        names.append(FACE_MODEL_FALLBACK)
    for name in names:
        prepare_model_dir(name)
        try:
            app = FaceAnalysis(name=name, providers=providers,
                               allowed_modules=["detection", "recognition"])
            app.prepare(ctx_id=0 if use_gpu else -1, det_thresh=FACE_DET_THRESHOLD,
                        det_size=(det_size, det_size))
            log.info("Loaded face model %s (det_size=%d)", name, det_size)
            return app
        except Exception as ex:
            log.warning("could not load face model %s: %s", name, ex)
    raise SystemExit("no usable face model; install insightface models or run without -img")


def face_area(face) -> float:
    b = face.bbox
    return max(0.0, float((b[2] - b[0]) * (b[3] - b[1])))


def get_faces(app, img, sizes=None):
    det = app.det_model
    old_sizes = getattr(det, "input_sizes", None)
    if sizes is not None:
        det.input_sizes = list(sizes)
    try:
        return app.get(img)
    finally:
        if sizes is not None and old_sizes is not None:
            det.input_sizes = old_sizes


def load_reference_embeddings(app, ref_paths):
    embeddings = []
    for ref_path in ref_paths:
        img = read_image(ref_path)
        if img is None:
            log.warning("could not read reference image: %s", ref_path)
            continue
        faces = get_faces(app, img)
        if not faces:
            log.info("Retrying reference detection at high resolution: %s", ref_path)
            faces = get_faces(app, img, FACE_HIGH_RES_SIZES)
        if not faces:
            log.warning("no face found in reference image: %s", ref_path)
            continue
        ref = max(faces, key=face_area)
        log.info("Reference face detected in %s (det score %.3f)", ref_path, ref.det_score)
        embeddings.append(ref.normed_embedding)
    if not embeddings:
        raise SystemExit("no face found in any reference image")
    return embeddings


def face_similarity(faces, ref_embeddings) -> float:
    best = -1.0
    for face in faces:
        if face.det_score < FACE_DET_THRESHOLD:
            continue
        for ref in ref_embeddings:
            sim = float(np.dot(ref, face.normed_embedding))
            if sim > best:
                best = sim
    return best


def face_matches(app, img, ref_embeddings, threshold: float):
    faces = app.get(img)
    best = face_similarity(faces, ref_embeddings)
    if best >= threshold:
        return True, best

    if not faces:
        high_res = get_faces(app, img, FACE_HIGH_RES_SIZES)
        best = max(best, face_similarity(high_res, ref_embeddings))
        return best >= threshold, best

    if best < threshold - FACE_RETRY_MARGIN:
        return False, best

    flipped = cv2.flip(img, 1)
    best = max(best, face_similarity(app.get(flipped), ref_embeddings))
    if best >= threshold:
        return True, best

    if img.shape[0] * img.shape[1] >= FACE_HIGH_RES_PIXELS:
        high_res = get_faces(app, img, FACE_HIGH_RES_SIZES)
        best = max(best, face_similarity(high_res, ref_embeddings))
        if best >= threshold:
            return True, best
        high_res_flip = get_faces(app, flipped, FACE_HIGH_RES_SIZES)
        best = max(best, face_similarity(high_res_flip, ref_embeddings))

    return best >= threshold, best


def normalize_token(token: str) -> str:
    return re.sub(r"[^0-9A-Za-z]", "", token)


def normalize_digits(text: str) -> str:
    return text.translate(DIGIT_CONFUSIONS)


def token_variants(token: str) -> set:
    raw = normalize_token(str(token))
    if not raw or not any(c.isdigit() for c in raw):
        return set()
    variants = {raw, normalize_digits(raw)}
    match = re.match(r"^[A-Za-z]+([0-9].*)$", raw)
    if match:
        rest = match.group(1)
        variants.add(rest)
        variants.add(normalize_digits(rest))
    return {v for v in variants if v}


def token_matches(token: str, target: str) -> bool:
    variants = token_variants(token)
    targets = token_variants(target)
    if variants & targets:
        return True
    for expected in targets:
        if len(expected) < 4:
            continue
        for value in variants:
            tail = value[len(expected):]
            if value.startswith(expected) and 0 < len(tail) <= 2 and tail.isalpha():
                return True
    return False


def box_bounds(box):
    pts = np.asarray(box, dtype=float)
    if pts.shape != (4, 2):
        return None
    x0, y0 = pts.min(axis=0)
    x1, y1 = pts.max(axis=0)
    return x0, y0, x1, y1


def add_hit(hits, seen, text, score):
    key = (normalize_token(text), round(score, 3))
    if key in seen:
        return
    seen.add(key)
    hits.append((text, round(score, 3)))


def bib_hits(ocr_result, target: str) -> list:
    hits = []
    seen = set()
    boxes = []
    for item in ocr_result or []:
        try:
            box, text, score = item
        except (TypeError, ValueError):
            continue
        score = float(score)
        text = str(text)
        bounds = box_bounds(box)
        if bounds is None:
            continue
        boxes.append((bounds, text, score))
        if score < OCR_MIN_SCORE or not token_matches(text, target):
            continue
        add_hit(hits, seen, text, score)

    if len(str(target)) >= 3:
        boxes.sort(key=lambda b: ((b[0][1] + b[0][3]) / 2, b[0][0]))
        for i, (a, ta, sa) in enumerate(boxes):
            ah = max(1.0, a[3] - a[1])
            for b, tb, sb in boxes[i + 1:]:
                bh = max(1.0, b[3] - b[1])
                ay, by = (a[1] + a[3]) / 2, (b[1] + b[3]) / 2
                if abs(ay - by) > 0.75 * max(ah, bh):
                    continue
                gap = b[0] - a[2]
                if gap < -0.5 * max(ah, bh) or gap > 2.0 * max(ah, bh):
                    continue
                if sa < OCR_MIN_SCORE or sb < OCR_MIN_SCORE:
                    continue
                combined = f"{ta}{tb}"
                if token_matches(combined, target):
                    add_hit(hits, seen, combined, min(sa, sb))

    return hits


def run_ocr(ocr, img):
    try:
        result = ocr(img)
    except Exception as ex:
        log.debug("OCR failed: %s", ex)
        return []
    if not result:
        return []
    return result[0] or []


def resize_for_ocr(img, max_side: int):
    h, w = img.shape[:2]
    longest = max(h, w)
    if longest <= max_side:
        return img
    scale = max_side / float(longest)
    return cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)


def bib_matches(ocr, img, target: str) -> tuple:
    if not target:
        return False, []

    h, w = img.shape[:2]
    longest = max(h, w)
    sides = [OCR_FAST_SIDE]
    if longest > OCR_FAST_SIDE:
        sides.append(OCR_MID_SIDE if longest > OCR_FULL_SIDE else longest)
    if longest > OCR_FULL_SIDE:
        sides.append(longest)

    for side in sides:
        hits = bib_hits(run_ocr(ocr, resize_for_ocr(img, side)), target)
        if hits:
            return True, hits
    return False, []


def analyze(app, ocr, ref_embeddings, use_face, use_bib, img_path: Path, target: str, threshold: float):
    img = read_image(img_path)
    if img is None:
        return None
    result = {"name": img_path.name, "face": False, "face_sim": 0.0, "bib": False, "bib_hits": []}
    if use_face:
        result["face"], result["face_sim"] = face_matches(app, img, ref_embeddings, threshold)
    if use_bib:
        result["bib"], result["bib_hits"] = bib_matches(ocr, img, target)
    return result


def has_wildcard(text: str) -> bool:
    return any(c in text for c in "*?[")


def is_within(path: Path, parent: Path) -> bool:
    try:
        path.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def expand_inputs(pattern: str, out_dir=None):
    matches = [Path(p) for p in glob.glob(pattern)]
    if not matches and Path(pattern).exists():
        matches = [Path(pattern)]
    folders = []
    seen = set()
    wildcard = has_wildcard(pattern)
    for path in matches:
        if not path.is_dir():
            continue
        if wildcard and path.name.lower().endswith("_found"):
            continue
        if out_dir is not None and is_within(path, out_dir):
            continue
        key = str(path.resolve())
        if key in seen:
            continue
        seen.add(key)
        folders.append(path)
    folders.sort(key=lambda p: (p.name.lower(), str(p).lower()))
    if not folders:
        raise SystemExit(f"no folders matched: {pattern}")
    return folders


def default_out_dir(pattern: str, folders) -> Path:
    if len(folders) == 1 and not has_wildcard(pattern):
        base = str(folders[0]).rstrip("/\\")
    else:
        base = re.sub(r"[*?\[\]]", "", pattern).rstrip("/\\")
        if not base:
            base = "matches"
    return Path(base + "_found")


def list_images(folders):
    images = []
    for folder in folders:
        for path in sorted(folder.iterdir(), key=lambda p: (p.name.lower(), p.name)):
            if path.is_file() and path.suffix.lower() in IMAGE_EXTS:
                images.append(path)
    return images


def copy_match(src: Path, out_dir: Path):
    dest = out_dir / src.name
    if not dest.exists():
        shutil.copy2(src, dest)
        return dest, True
    if filecmp.cmp(src, dest, shallow=False):
        return dest, False
    dest = out_dir / f"{src.parent.name}_{src.name}"
    counter = 2
    while dest.exists() and not filecmp.cmp(src, dest, shallow=False):
        dest = out_dir / f"{src.parent.name}_{counter}_{src.name}"
        counter += 1
    if dest.exists():
        return dest, False
    shutil.copy2(src, dest)
    return dest, True


def display_path(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(Path.cwd().resolve()))
    except ValueError:
        return str(path)


def main():
    parser = argparse.ArgumentParser(description="Match faces and bib numbers in photos")
    parser.add_argument("images_dir",
                        help="directory or glob pattern to analyze, e.g. moritzburg or 'alicante*'")
    parser.add_argument("-img", dest="references", nargs="+", default=None,
                        help="one or more reference images of the athlete; enables face matching")
    parser.add_argument("-num", dest="bib_number", default=None,
                        help="bib number to look for (e.g. 56); enables OCR")
    parser.add_argument("--threshold", type=float, default=FACE_THRESHOLD_DEFAULT,
                        help="face similarity threshold (default %(default)s)")
    parser.add_argument("--face-model", default=FACE_MODEL_DEFAULT,
                        help=f"insightface model pack (default {FACE_MODEL_DEFAULT}; "
                             f"falls back to {FACE_MODEL_FALLBACK})")
    parser.add_argument("--det-size", type=int, default=640,
                        help="face detector input size (default 640; lower is faster)")
    parser.add_argument("--log", default=None,
                        help="log file for matches (default <images_dir>_found.log)")
    parser.add_argument("--out", default=None,
                        help="folder to copy matches into (default <images_dir>_found)")
    parser.add_argument("--limit", type=int, default=0,
                        help="only analyze the first N images (0 = all)")
    device_group = parser.add_mutually_exclusive_group()
    device_group.add_argument("-gpu", action="store_true",
                              help="use the GPU (CUDA) for face inference; falls back to CPU if unavailable (default)")
    device_group.add_argument("-cpu", action="store_true",
                              help="force CPU inference")
    parser.add_argument("--ocr-gpu", action="store_true",
                        help="run OCR on the GPU too (default: CPU; usually faster for small OCR models)")
    args = parser.parse_args()

    use_gpu = select_device(not args.cpu)
    log.info("Using %s for face inference", "GPU (CUDAExecutionProvider)" if use_gpu else "CPU")
    if use_gpu:
        add_cuda_dlls()

    use_face = bool(args.references)
    use_bib = bool(args.bib_number)
    if not use_face and not use_bib:
        raise SystemExit("provide at least one of -img or -num")

    folders = expand_inputs(args.images_dir)
    out_dir = Path(args.out) if args.out else default_out_dir(args.images_dir, folders)
    folders = [folder for folder in folders if not is_within(folder, out_dir)]
    if not folders:
        raise SystemExit(f"no input folders left after excluding output folder: {out_dir}")
    out_dir.mkdir(exist_ok=True)
    log.info("Scanning %d folder(s) matching %s", len(folders), args.images_dir)
    log.info("Copying matches to %s", out_dir)

    out_log = Path(args.log) if args.log else Path(str(out_dir) + ".log")
    log.info("Logging matches to %s", out_log)
    file_handler = logging.FileHandler(out_log, encoding="utf-8")
    file_handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
    match_logger = logging.getLogger("matches")
    match_logger.setLevel(logging.INFO)
    match_logger.propagate = False
    match_logger.addHandler(file_handler)
    match_logger.addHandler(logging.StreamHandler(sys.stdout))
    log.addHandler(file_handler)

    app = None
    ocr = None
    ref_embeddings = None
    if use_face:
        log.info("Loading face analysis model")
        app = load_face_app(use_gpu, args.face_model, args.det_size)
        ref_paths = [Path(p) for p in args.references]
        ref_embeddings = load_reference_embeddings(app, ref_paths)
    if use_bib:
        ocr_gpu = use_gpu and args.ocr_gpu
        log.info("Loading OCR model on %s", "GPU" if ocr_gpu else "CPU")
        ocr = RapidOCR(det_use_cuda=ocr_gpu, det_model_path=None,
                       rec_use_cuda=ocr_gpu, rec_model_path=None,
                       cls_use_cuda=ocr_gpu, cls_model_path=None,
                       text_score=OCR_MIN_SCORE,
                       det_limit_side_len=OCR_DET_MAX_SIDE,
                       det_limit_type="max")

    images = list_images(folders)
    if args.limit > 0:
        images = images[: args.limit]
    if not images:
        raise SystemExit(f"no images found in {len(folders)} folder(s)")
    log.info("Analyzing %d images from %d folder(s) (face=%s, bib=%s, face threshold=%.2f)",
             len(images), len(folders), use_face, use_bib, args.threshold)

    face_hits = 0
    bib_hits_count = 0
    both = 0
    for i, img_path in enumerate(images, 1):
        result = analyze(app, ocr, ref_embeddings, use_face, use_bib,
                         img_path, args.bib_number, args.threshold)
        if result is None:
            log.info("[%d/%d] could not read %s", i, len(images), display_path(img_path))
            continue
        reasons = []
        if result["face"]:
            face_hits += 1
            reasons.append(f"face (similarity {result['face_sim']:.3f})")
        if result["bib"]:
            bib_hits_count += 1
            reasons.append("bib " + ", ".join(f"{t}({s})" for t, s in result["bib_hits"]))
        if result["face"] and result["bib"]:
            both += 1
        if reasons:
            source = display_path(img_path)
            match_logger.info("MATCH %s: %s", source, " + ".join(reasons))
            dest, copied = copy_match(img_path, out_dir)
            if copied:
                log.info("copied %s -> %s", source, dest)
            else:
                log.info("already present: %s", dest)
        if i % 10 == 0 or i == len(images):
            log.info("progress %d/%d (%.1f%%)", i, len(images), 100.0 * i / len(images))

    match_logger.info("Summary: scanned=%d face=%d bib=%d both=%d folders=%d",
                      len(images), face_hits, bib_hits_count, both, len(folders))


if __name__ == "__main__":
    main()
