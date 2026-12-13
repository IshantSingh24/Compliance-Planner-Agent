from concurrent.futures import ThreadPoolExecutor
import re
import shutil
import subprocess
import tempfile

import pymupdf

_MULTI_SPACE_RE = re.compile(r" {2,}")


def run_tesseract(png_bytes: bytes, psm: int) -> str:
    """Run Tesseract OCR on PNG bytes, returning empty string if tesseract is unavailable."""
    if shutil.which("tesseract") is None:
        return ""
    with tempfile.NamedTemporaryFile(suffix=".png") as tmp_img:
        tmp_img.write(png_bytes)
        tmp_img.flush()
        raw_out = subprocess.check_output(
            ["tesseract", tmp_img.name, "stdout", "--psm", str(psm)],
            stderr=subprocess.DEVNULL,
        )
    return raw_out.decode("utf-8", errors="ignore").strip()


def extract_patch_ocr_items(
    page: pymupdf.Page,
    words: list[tuple],
) -> tuple[list[tuple[float, float, str]], int]:
    jobs: list[tuple[int, float, float, bytes]] = []
    for img_meta in page.get_image_info(xrefs=True):
        rect = pymupdf.Rect(img_meta["bbox"])
        if rect.y0 > 95.0 and rect.width > 30.0 and rect.height > 8.0:
            hits = sum(1 for word in words if rect.contains(((word[0] + word[2]) * 0.5, (word[1] + word[3]) * 0.5)))
            if hits == 0:
                psm_mode = 6 if rect.height > 28.0 else 7
                pixmap = page.get_pixmap(clip=rect, dpi=300)
                jobs.append((psm_mode, rect.y0, rect.x0, pixmap.tobytes("png")))

    if not jobs:
        return [], 0

    with ThreadPoolExecutor(max_workers=min(4, len(jobs))) as pool:
        ocr_results = list(pool.map(lambda job: run_tesseract(job[3], psm=job[0]), jobs))

    recovered: list[tuple[float, float, str]] = []
    patch_total = 0
    for (_, top, left, _), recognized in zip(jobs, ocr_results):
        if recognized:
            patch_total += 1
            for row_idx, line in enumerate(recognized.splitlines()):
                cleaned = _MULTI_SPACE_RE.sub(" ", line).strip()
                if cleaned:
                    recovered.append((top + row_idx * 0.1, left, cleaned))
    return recovered, patch_total


def extract_low_text_page_ocr(page: pymupdf.Page) -> list[str]:
    has_body_scan = any(
        img["bbox"][1] > 50.0
        and (img["bbox"][2] - img["bbox"][0]) > 150.0
        and (img["bbox"][3] - img["bbox"][1]) > 80.0
        for img in page.get_image_info(xrefs=True)
    )
    if not has_body_scan:
        return []
    pixmap = page.get_pixmap(dpi=220)
    page_ocr = run_tesseract(pixmap.tobytes("png"), psm=6)
    return [_MULTI_SPACE_RE.sub(" ", ln).strip() for ln in page_ocr.splitlines() if ln.strip()]
