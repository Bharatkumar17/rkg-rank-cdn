#!/usr/bin/env python3
"""
RAJASTHAN GK GURU — V241 ULTRA APEX AUTOPILOT
Production Multi-Engine PDF Extraction, OCR, Validation, Ranking & 1,000-Shard Builder

Features:
- Multi-engine PDF extraction: PyMuPDF (fitz) primary + pdfplumber/pypdf coordinate fallback
- Scanned & Hybrid PDF OCR: OpenCV preprocessing (deskew, denoise, CLAHE, Otsu/adaptive threshold)
  + Tesseract OCR (hin+eng / eng) with word bounding boxes & low-confidence page retry
- Intelligent header & table recognition (English + Hindi/Devanagari), multi-column page support,
  wrapped candidate names, repeated header/footer removal, admin column-mapping override
- Strict Roll Number & Marks validation (preserves leading zeros & >10-digit roll numbers,
  never fabricates normalized marks, never confuses Roll No / Rank / Page No / DOB / Serial No)
- Standard competition ranking (100, 100, 95 -> 1, 1, 3): Overall, Category, Category+Gender,
  TSP, Non-TSP, and Normalized Marks Rank (only when officially present)
- Deterministic 1,000-shard builder with 100% Python/JS shard-key parity & atomic staging swap
- Confidence gate (auto-publish high-confidence builds, AWAITING_APPROVAL for low-confidence/ambiguous)
- Authenticated Apps Script status/completion/failure callbacks & commit-pinned CDN verifier
"""

from __future__ import annotations

import argparse
import concurrent.futures
import dataclasses
import gc
import hashlib
import json
import logging
import math
import os
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.parse
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import requests

# Optional / Engine imports (graceful fallback so both GitHub Actions and sandbox VM run natively)
try:
    import fitz  # PyMuPDF
except ImportError:
    fitz = None

try:
    import pdfplumber
except ImportError:
    pdfplumber = None

try:
    import pypdf
except ImportError:
    pypdf = None

try:
    import pypdfium2
except ImportError:
    pypdfium2 = None

try:
    import cv2
    import numpy as np
except ImportError:
    cv2 = None
    np = None

try:
    from PIL import Image
except ImportError:
    Image = None

try:
    import pytesseract
except ImportError:
    pytesseract = None

try:
    import gdown
except ImportError:
    gdown = None


VERSION = "V241.0-ULTRA-APEX-AUTOPILOT"
SHARD_COUNT = 1000

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] [RKG-V241] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
LOGGER = logging.getLogger("rkg_v241")


# =============================================================================
# CUSTOM EXCEPTIONS
# =============================================================================
class RKGBuildError(Exception):
    """Base error for V241 Rank Builder."""
    code: str = "BUILD_ERROR"


class DriveDownloadError(RKGBuildError):
    code = "DRIVE_DOWNLOAD_ERROR"


class InvalidPDFDownloadError(RKGBuildError):
    code = "INVALID_PDF_DOWNLOAD"


class PDFPermissionError(RKGBuildError):
    code = "PDF_PERMISSION_ERROR"


class ColumnMappingRequiredError(RKGBuildError):
    code = "COLUMN_MAPPING_REQUIRED"

    def __init__(self, message: str, detected_headers: Optional[List[str]] = None, sample_rows: Optional[List[List[str]]] = None):
        super().__init__(message)
        self.detected_headers = detected_headers or []
        self.sample_rows = sample_rows or []


class ValidationFailedError(RKGBuildError):
    code = "VALIDATION_FAILED"


class CDNVerificationError(RKGBuildError):
    code = "CDN_VERIFICATION_ERROR"


class CallbackAuthError(RKGBuildError):
    code = "CALLBACK_AUTH_ERROR"


# =============================================================================
# UNIFIED DETERMINISTIC SHARD KEY (100% IDENTICAL TO FRONTEND JS)
# =============================================================================
def compute_shard_key(roll_no: str) -> str:
    """
    Deterministic 1,000-shard key generator (000..999).
    Matches JavaScript `computeShardKeyV241(rollNo)` identically:
    - If extracted digits length >= 3: last 3 digits.
    - Otherwise: polynomial hash `h = (h * 31 + ord(ch)) % 1000` over uppercased trimmed string.
    """
    cleaned = str(roll_no or "").strip().upper()
    digits = re.sub(r"\D+", "", cleaned)
    if len(digits) >= 3:
        return digits[-3:]
    h = 0
    for ch in cleaned:
        h = (h * 31 + ord(ch)) % SHARD_COUNT
    return f"{h:03d}"


def sanitize_slug(text: str, fallback: str = "exam_rank_list") -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", str(text or "").strip().lower()).strip("_")
    return slug[:64] if slug else fallback


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# =============================================================================
# CONFIGURATION & DATA MODELS
# =============================================================================
@dataclass
class BuildConfig:
    exam_name: str
    job_id: str = ""
    rank_list_id: str = ""
    drive_pdf_url: str = ""
    pdf_path: str = ""
    folder_name: str = ""
    output_root: str = "ranks"
    max_marks: Optional[float] = None
    min_marks: float = -50.0
    ranking_policy: str = "AUTO"  # AUTO | RAW_MARKS | NORMALIZED_MARKS
    tie_break_rule: str = "STANDARD_COMPETITION"  # Never assigns different rank to equal scores
    column_mapping: Optional[Dict[str, int]] = None
    manual_corrections: Optional[List[Dict[str, Any]]] = None
    auto_publish_threshold: float = 0.85
    force_publish: bool = False
    callback_url: str = ""
    callback_secret: str = ""
    ocr_dpi: int = 240
    ocr_retry_dpi: int = 320
    ocr_retry_threshold: float = 70.0
    batch_size: int = 25
    max_workers: int = 2
    min_roll_length: int = 4
    max_roll_length: int = 22
    preview_limit: int = 50
    github_repo: str = ""
    github_branch: str = "main"
    github_commit_sha: str = ""

    def __post_init__(self) -> None:
        if not self.folder_name:
            self.folder_name = sanitize_slug(self.exam_name)
        if not self.job_id:
            self.job_id = f"JOB_{int(time.time())}_{hashlib.sha1(self.folder_name.encode()).hexdigest()[:6].upper()}"
        self.ranking_policy = (self.ranking_policy or "AUTO").strip().upper()
        if self.ranking_policy not in {"AUTO", "RAW_MARKS", "NORMALIZED_MARKS"}:
            self.ranking_policy = "AUTO"


@dataclass
class WordBox:
    text: str
    x0: float
    y0: float
    x1: float
    y1: float
    conf: float = 100.0
    page_num: int = 1

    @property
    def xc(self) -> float:
        return (self.x0 + self.x1) / 2.0

    @property
    def yc(self) -> float:
        return (self.y0 + self.y1) / 2.0

    @property
    def height(self) -> float:
        return max(1.0, self.y1 - self.y0)


@dataclass
class CandidateRecord:
    roll_no: str
    candidate_name: str
    raw_marks: Optional[float]
    normalized_marks: Optional[float]
    category: str
    gender: str
    area: str
    source_page: int
    extraction_method: str
    confidence_score: float
    official_rank: Optional[int] = None
    sub_category: str = ""
    row_order: int = 0
    # Populated by RankingEngineV241
    overall_rank: Optional[int] = None
    category_rank: Optional[int] = None
    gender_rank: Optional[int] = None
    category_gender_rank: Optional[int] = None
    tsp_rank: Optional[int] = None
    non_tsp_rank: Optional[int] = None
    sub_category_rank: Optional[int] = None
    normalized_rank: Optional[int] = None
    tie_group_count: int = 1
    tie_group_start: Optional[int] = None
    tie_group_end: Optional[int] = None
    percentile: Optional[float] = None
    ranking_score: Optional[float] = None
    ocr_corrected: bool = False

    def to_shard_dict(self) -> Dict[str, Any]:
        return {
            "roll_no": self.roll_no,
            "candidate_name": self.candidate_name,
            "raw_marks": self.raw_marks,
            "normalized_marks": self.normalized_marks,
            "category": self.category,
            "gender": self.gender,
            "area": self.area,
            "sub_category": self.sub_category,
            "official_rank": self.official_rank,
            "source_page": self.source_page,
            "extraction_method": self.extraction_method,
            "confidence_score": round(self.confidence_score, 4),
            "overall_rank": self.overall_rank,
            "category_rank": self.category_rank,
            "gender_rank": self.gender_rank,
            "category_gender_rank": self.category_gender_rank,
            "tsp_rank": self.tsp_rank,
            "non_tsp_rank": self.non_tsp_rank,
            "sub_category_rank": self.sub_category_rank,
            "normalized_rank": self.normalized_rank,
            "tie_group_count": self.tie_group_count,
            "tie_group_start": self.tie_group_start,
            "tie_group_end": self.tie_group_end,
            "percentile": self.percentile,
            "ranking_score": self.ranking_score,
        }


@dataclass
class PageExtractionStats:
    page_num: int
    page_type: str  # NATIVE_TEXT | SCANNED_IMAGE
    engine_used: str
    ocr_confidence: Optional[float] = None
    rows_detected: int = 0
    valid_records: int = 0
    invalid_records: int = 0
    retried_ocr: bool = False
    panels_detected: int = 1
    duration_ms: float = 0.0


@dataclass
class PDFAnalysisReport:
    pdf_type: str  # NATIVE_TEXT | SCANNED_IMAGE | HYBRID
    total_pages: int
    native_pages: int
    scanned_pages: int
    detected_headers: List[str]
    table_structure: str  # SINGLE_COLUMN | MULTI_COLUMN | UNKNOWN
    possible_columns: Dict[str, Optional[int]]
    repeated_headers_footers: List[str]
    page_types: Dict[int, str]
    sample_rows: List[List[str]]
    engine_available: str


# =============================================================================
# GOOGLE DRIVE DOWNLOADER & PDF VALIDATOR
# =============================================================================
def extract_drive_file_id(url_or_id: str) -> str:
    s = str(url_or_id or "").strip()
    if not s:
        return ""
    patterns = [
        r"/file/d/([a-zA-Z0-9_-]{15,})",
        r"/d/([a-zA-Z0-9_-]{15,})",
        r"[?&]id=([a-zA-Z0-9_-]{15,})",
        r"^([a-zA-Z0-9_-]{20,})$",
    ]
    for pat in patterns:
        m = re.search(pat, s)
        if m:
            return m.group(1)
    return ""


def validate_pdf_file(pdf_path: str) -> Dict[str, Any]:
    """
    Strictly validates a downloaded or local PDF file.
    Rejects HTML error/login pages, empty files, corrupted files, and encrypted/permission-locked PDFs.
    """
    p = Path(pdf_path)
    if not p.exists() or not p.is_file():
        raise InvalidPDFDownloadError(f"PDF file not found: {pdf_path}")

    size = p.stat().st_size
    if size < 256:
        raise InvalidPDFDownloadError(f"Downloaded file is too small ({size} bytes) to be a valid PDF.")

    with open(p, "rb") as f:
        head = f.read(1024)

    head_lower = head.lstrip().lower()
    if (
        head_lower.startswith(b"<!doctype html")
        or head_lower.startswith(b"<html")
        or b"<head>" in head_lower
        or b"accounts.google.com" in head_lower
        or b"google drive - quota exceeded" in head_lower
        or b"you need access" in head_lower
    ):
        raise InvalidPDFDownloadError(
            "Downloaded content is an HTML webpage (likely Google Drive permission error, login wall, or invalid link) instead of a PDF."
        )

    if not head.startswith(b"%PDF-"):
        # Sometimes leading whitespace precedes %PDF-
        if b"%PDF-" not in head[:64]:
            raise InvalidPDFDownloadError("File does not start with valid %PDF- magic header.")

    # Verify readability and check encryption/permission locks
    page_count = 0
    if fitz is not None:
        try:
            doc = fitz.open(str(p))
            if doc.needs_pass or doc.is_encrypted:
                # Attempt empty password only if allowed; if still locked -> permission error
                if not doc.authenticate(""):
                    doc.close()
                    raise PDFPermissionError("PDF is password-protected or encrypted and cannot be extracted.")
            page_count = len(doc)
            doc.close()
        except PDFPermissionError:
            raise
        except Exception as exc:
            raise InvalidPDFDownloadError(f"PyMuPDF failed to open PDF: {exc}") from exc
    elif pypdf is not None:
        try:
            reader = pypdf.PdfReader(str(p))
            if reader.is_encrypted:
                # Try empty password for owner-only restrictions; reject if user password required
                try:
                    res = reader.decrypt("")
                    if res == 0:
                        raise PDFPermissionError("PDF is password-protected or encrypted and cannot be extracted.")
                except PDFPermissionError:
                    raise
                except Exception as exc:
                    raise PDFPermissionError(f"PDF encryption/permission error: {exc}") from exc
                # Even if decrypted with empty password, check if text extraction permission bit is denied
                # Note: pypdf raises or blocks if encrypted with user password
            page_count = len(reader.pages)
        except PDFPermissionError:
            raise
        except Exception as exc:
            msg = str(exc).lower()
            if "encrypt" in msg or "password" in msg or "permission" in msg:
                raise PDFPermissionError(f"PDF permission/encryption error: {exc}") from exc
            raise InvalidPDFDownloadError(f"pypdf failed to read PDF: {exc}") from exc
    else:
        raise RKGBuildError("No PDF engine (PyMuPDF or pypdf) available to validate PDF.")

    if page_count <= 0:
        raise InvalidPDFDownloadError("PDF contains zero pages.")

    return {"size_bytes": size, "page_count": page_count, "valid": True}


def download_drive_pdf(drive_url_or_id: str, dest_path: str, timeout: int = 120) -> str:
    """
    Downloads a PDF from Google Drive (or direct HTTPS PDF URL) and validates its magic header.
    """
    file_id = extract_drive_file_id(drive_url_or_id)
    dest = Path(dest_path)
    dest.parent.mkdir(parents=True, exist_ok=True)

    errors: List[str] = []

    if file_id:
        # Method 1: Direct usercontent endpoint (handles large files without gdown fuzzy bugs)
        session = requests.Session()
        headers = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) RKG-V241-Autopilot"}
        urls = [
            f"https://drive.usercontent.google.com/download?id={file_id}&export=download&confirm=t",
            f"https://drive.google.com/uc?export=download&id={file_id}&confirm=t",
        ]
        for url in urls:
            try:
                LOGGER.info("Downloading Google Drive file %s via direct endpoint...", file_id)
                with session.get(url, headers=headers, stream=True, timeout=timeout, allow_redirects=True) as resp:
                    if resp.status_code == 403 or resp.status_code == 401:
                        errors.append(f"HTTP {resp.status_code} (Drive permission denied)")
                        continue
                    resp.raise_for_status()
                    with open(dest, "wb") as f:
                        for chunk in resp.iter_content(chunk_size=65536):
                            if chunk:
                                f.write(chunk)
                validate_pdf_file(str(dest))
                return str(dest)
            except (InvalidPDFDownloadError, PDFPermissionError) as exc:
                errors.append(str(exc))
            except Exception as exc:
                errors.append(f"Direct download error: {exc}")

        # Method 2: gdown library fallback (using id= directly, avoiding broken --fuzzy flags)
        if gdown is not None:
            try:
                LOGGER.info("Retrying download via gdown for Drive ID %s...", file_id)
                out = gdown.download(id=file_id, output=str(dest), quiet=True, fuzzy=False)
                if out and Path(out).exists():
                    validate_pdf_file(str(dest))
                    return str(dest)
            except Exception as exc:
                errors.append(f"gdown error: {exc}")

        raise InvalidPDFDownloadError(
            f"Could not download a valid PDF from Google Drive (ID: {file_id}). "
            f"Ensure sharing is set to 'Anyone with the link can view'. Details: {' | '.join(errors)}"
        )

    # Direct HTTP(S) PDF URL fallback
    if str(drive_url_or_id).lower().startswith(("http://", "https://")):
        try:
            with requests.get(drive_url_or_id, stream=True, timeout=timeout) as resp:
                resp.raise_for_status()
                with open(dest, "wb") as f:
                    for chunk in resp.iter_content(chunk_size=65536):
                        if chunk:
                            f.write(chunk)
            validate_pdf_file(str(dest))
            return str(dest)
        except (InvalidPDFDownloadError, PDFPermissionError):
            raise
        except Exception as exc:
            raise DriveDownloadError(f"Failed to download PDF from URL: {exc}") from exc

    raise DriveDownloadError("Invalid Google Drive PDF link or File ID.")


# =============================================================================
# HEADER RECOGNITION & COLUMN DETECTION
# =============================================================================
HEADER_SYNONYMS: Dict[str, List[str]] = {
    "official_rank": [
        "merit", "merit no", "merit no.", "merit rank", "overall rank", "rank",
        "मेरिट", "वरिष्ठता", "रैंक",
    ],
    "roll_no": [
        "roll number", "roll no", "roll_no", "rollno", "roll.no", "roll. no",
        "roll", "अनुक्रमांक", "रोल नंबर", "रोल नं", "रोल नं.", "क्रमांक",
    ],
    "candidate_name": [
        "candidate name", "name of candidate", "candidate's name", "student name",
        "applicant name", "name", "अभ्यर्थी का नाम", "उम्मीदवार का नाम", "नाम",
    ],
    "raw_marks": [
        "obtained marks", "marks obtained", "raw marks", "total marks",
        "final score", "marks", "score", "प्राप्तांक", "अंक", "कुल अंक",
    ],
    "normalized_marks": [
        "normalized marks", "normalised marks", "norm marks", "norm. marks",
        "scaled marks", "equated marks", "normalized score", "normalised score",
        "नॉर्मलाइज्ड अंक", "सामान्यीकृत अंक",
    ],
    "sub_category": [
        "subcat", "sub cat", "sub-cat", "sub category", "subcategory", "sub_category",
        "horizontal", "उपवर्ग", "विशेष श्रेणी",
    ],
    "category": [
        "category", "cat", "caste", "reservation category", "वर्ग", "श्रेणी",
    ],
    "gender": [
        "gender", "sex", "m/f", "male/female", "लिंग",
    ],
    "area": [
        "area", "tsp/non-tsp", "tsp / non-tsp", "tsp", "non-tsp", "region", "zone", "क्षेत्र",
    ],
}

IGNORED_HEADER_KEYWORDS: Tuple[str, ...] = (
    "sr no", "sr. no", "s.no", "s no", "sl no", "sl. no", "serial",
    "application", "app no", "reg no", "registration", "form no",
    "dob", "date of birth", "birth", "father", "mother", "husband",
    "remarks", "status", "page", "क्र.सं.", "पिता",
)

PAGE_NOISE_PATTERNS: Tuple[re.Pattern[str], ...] = (
    re.compile(r"^\s*page\s+\d+(\s*(of|/)\s*\d+)?\s*$", re.IGNORECASE),
    re.compile(r"^\s*-\s*\d+\s*-\s*$"),
    re.compile(r"^\s*\d+\s*/\s*\d+\s*$"),
    re.compile(r"^\s*पृष्ठ\s*\d+.*$"),
)

DATE_PATTERN = re.compile(r"^\d{1,2}[-/.]\d{1,2}[-/.]\d{2,4}$|^\d{4}[-/.]\d{1,2}[-/.]\d{1,2}$")


def normalize_header_text(text: str) -> str:
    t = re.sub(r"[\r\n\t]+", " ", str(text or "")).strip().lower()
    t = re.sub(r"[|:;,()\[\]{}]+", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t


def match_header_field(cell_text: str) -> Optional[str]:
    norm = normalize_header_text(cell_text)
    if not norm:
        return None
    # Check ignored headers first (unless it explicitly says roll no or marks)
    for ign in IGNORED_HEADER_KEYWORDS:
        if norm == ign or (ign in norm and "roll" not in norm and "mark" not in norm and "अनुक्रमांक" not in norm):
            return None
    # Check normalized_marks BEFORE raw_marks so "Normalized Marks" doesn't match "Marks"
    check_order = [
        "normalized_marks",
        "official_rank",
        "roll_no",
        "candidate_name",
        "raw_marks",
        "sub_category",
        "category",
        "gender",
        "area",
    ]
    for field_name in check_order:
        for syn in HEADER_SYNONYMS[field_name]:
            if norm == syn or re.search(rf"(?:^|\s){re.escape(syn)}(?:$|\s)", norm):
                return field_name
    return None


def is_page_noise_line(line_text: str) -> bool:
    s = line_text.strip()
    if not s:
        return True
    for pat in PAGE_NOISE_PATTERNS:
        if pat.match(s):
            return True
    return False


# =============================================================================
# OCR ENGINE WITH OPENCV PREPROCESSING & LOW-CONFIDENCE RETRY
# =============================================================================
class OCREngineV241:
    """Renders scanned PDF pages and extracts word bounding boxes using OpenCV + Tesseract."""

    def __init__(self, dpi: int = 240, retry_dpi: int = 320, retry_threshold: float = 70.0):
        self.dpi = dpi
        self.retry_dpi = retry_dpi
        self.retry_threshold = retry_threshold
        self.lang = self._detect_tesseract_lang()

    @staticmethod
    def _detect_tesseract_lang() -> str:
        if pytesseract is None:
            return "eng"
        try:
            langs = pytesseract.get_languages(config="")
            if "hin" in langs and "eng" in langs:
                return "hin+eng"
            if "eng" in langs:
                return "eng"
        except Exception:
            pass
        return "eng"

    @staticmethod
    def render_page_to_pil(pdf_path: str, page_index: int, dpi: int) -> Any:
        if Image is None:
            raise RKGBuildError("Pillow (PIL) is required for OCR rendering.")
        if fitz is not None:
            doc = fitz.open(pdf_path)
            try:
                page = doc[page_index]
                pix = page.get_pixmap(dpi=dpi, alpha=False)
                img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
                return img
            finally:
                doc.close()
        if pypdfium2 is not None:
            pdf = pypdfium2.PdfDocument(pdf_path)
            try:
                page = pdf[page_index]
                scale = dpi / 72.0
                bitmap = page.render(scale=scale)
                return bitmap.to_pil()
            finally:
                pdf.close()
        # Fallback to pdftoppm CLI
        with tempfile.TemporaryDirectory() as tmpdir:
            out_prefix = os.path.join(tmpdir, "page")
            subprocess.run(
                [
                    "pdftoppm",
                    "-png",
                    "-r",
                    str(dpi),
                    "-f",
                    str(page_index + 1),
                    "-l",
                    str(page_index + 1),
                    pdf_path,
                    out_prefix,
                ],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            pngs = sorted(Path(tmpdir).glob("page*.png"))
            if not pngs:
                raise RKGBuildError(f"pdftoppm failed to render page {page_index + 1}")
            return Image.open(pngs[0]).convert("RGB")

    @staticmethod
    def preprocess_image(pil_img: Any, enhanced: bool = False) -> Any:
        """
        Applies grayscale, denoise, contrast enhancement (CLAHE), deskew, and thresholding.
        `enhanced=True` is used on low-confidence retries.
        """
        if cv2 is None or np is None:
            return pil_img.convert("L")

        arr = np.array(pil_img.convert("RGB"))
        gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)

        # Denoise
        if enhanced:
            gray = cv2.fastNlMeansDenoising(gray, None, h=12, templateWindowSize=7, searchWindowSize=21)
        else:
            gray = cv2.medianBlur(gray, 3)

        # Contrast enhancement (CLAHE)
        clahe = cv2.createCLAHE(clipLimit=2.5 if enhanced else 1.8, tileGridSize=(8, 8))
        gray = clahe.apply(gray)

        # Deskew using text foreground coordinates
        try:
            inv = cv2.bitwise_not(gray)
            _, bw = cv2.threshold(inv, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
            coords = np.column_stack(np.where(bw > 0))
            if len(coords) > 200:
                angle = cv2.minAreaRect(coords)[-1]
                if angle < -45:
                    angle = -(90 + angle)
                else:
                    angle = -angle
                # Only deskew realistic small skew angles (0.4 to 12 degrees)
                if 0.4 <= abs(angle) <= 12.0:
                    h, w = gray.shape[:2]
                    m = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
                    gray = cv2.warpAffine(
                        gray, m, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
                    )
        except Exception:
            pass

        # Thresholding
        if enhanced:
            # Sharpen + adaptive threshold for faded/noisy scans
            kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], dtype=np.float32)
            sharp = cv2.filter2D(gray, -1, kernel)
            thresh = cv2.adaptiveThreshold(
                sharp, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 11
            )
        else:
            _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        return Image.fromarray(thresh)

    def extract_words(self, pdf_path: str, page_index: int) -> Tuple[List[WordBox], float, bool]:
        """
        Extracts OCR word boxes and mean confidence. Retries with higher DPI & enhanced
        preprocessing if confidence falls below `retry_threshold`.
        """
        if pytesseract is None:
            raise RKGBuildError("pytesseract is required for scanned PDF OCR.")

        img1 = self.render_page_to_pil(pdf_path, page_index, self.dpi)
        proc1 = self.preprocess_image(img1, enhanced=False)
        words1, conf1 = self._run_tesseract(proc1, page_index + 1, self.dpi)

        retried = False
        if conf1 < self.retry_threshold or len(words1) < 6:
            retried = True
            img2 = self.render_page_to_pil(pdf_path, page_index, self.retry_dpi)
            proc2 = self.preprocess_image(img2, enhanced=True)
            words2, conf2 = self._run_tesseract(proc2, page_index + 1, self.retry_dpi)
            if conf2 >= conf1 or len(words2) > len(words1):
                return words2, conf2, retried
        return words1, conf1, retried

    def _run_tesseract(self, pil_img: Any, page_num: int, dpi: int) -> Tuple[List[WordBox], float]:
        # Scale pixel coordinates back to PDF points (72 DPI) so coordinate math is uniform
        scale = 72.0 / float(dpi)
        config = "--oem 3 --psm 6"
        data = pytesseract.image_to_data(
            pil_img, lang=self.lang, config=config, output_type=pytesseract.Output.DICT
        )
        words: List[WordBox] = []
        confs: List[float] = []
        n = len(data.get("text", []))
        for i in range(n):
            txt = str(data["text"][i] or "").strip()
            if not txt:
                continue
            try:
                conf = float(data["conf"][i])
            except Exception:
                conf = -1.0
            if conf < 0:
                continue
            x0 = float(data["left"][i]) * scale
            y0 = float(data["top"][i]) * scale
            w = float(data["width"][i]) * scale
            h = float(data["height"][i]) * scale
            words.append(WordBox(text=txt, x0=x0, y0=y0, x1=x0 + w, y1=y0 + h, conf=conf, page_num=page_num))
            confs.append(conf)
        avg_conf = round(sum(confs) / len(confs), 2) if confs else 0.0
        return words, avg_conf


# =============================================================================
# COORDINATE-BASED TABLE, PANEL & ROW RECONSTRUCTION
# =============================================================================
def cluster_words_into_lines(words: List[WordBox]) -> List[List[WordBox]]:
    """Groups WordBoxes into horizontal visual lines using Y-coordinate clustering."""
    if not words:
        return []
    heights = [w.height for w in words if w.height > 1.0]
    med_h = statistics.median(heights) if heights else 10.0
    y_tol = max(3.0, med_h * 0.55)

    sorted_words = sorted(words, key=lambda w: (w.yc, w.x0))
    lines: List[List[WordBox]] = []
    current_line: List[WordBox] = [sorted_words[0]]
    current_y = sorted_words[0].yc

    for w in sorted_words[1:]:
        if abs(w.yc - current_y) <= y_tol:
            current_line.append(w)
            current_y = sum(item.yc for item in current_line) / len(current_line)
        else:
            lines.append(sorted(current_line, key=lambda item: item.x0))
            current_line = [w]
            current_y = w.yc
    if current_line:
        lines.append(sorted(current_line, key=lambda item: item.x0))
    return lines


def group_line_into_cells(line: List[WordBox], gap_multiplier: float = 1.35) -> List[Tuple[str, float, float, float]]:
    """
    Merges adjacent words on the same line into column cells based on horizontal gaps.
    Returns list of (cell_text, x0, x1, avg_conf).
    """
    if not line:
        return []
    heights = [w.height for w in line]
    med_h = statistics.median(heights) if heights else 10.0
    # A cell gap is larger than normal inter-word space (~0.35-0.6 * font height)
    min_cell_gap = max(4.8, med_h * min(gap_multiplier, 0.75))

    cells: List[Tuple[str, float, float, float]] = []
    cur_words = [line[0]]
    for w in line[1:]:
        gap = w.x0 - cur_words[-1].x1
        if gap > min_cell_gap:
            txt = " ".join(cw.text for cw in cur_words).strip()
            avg_c = sum(cw.conf for cw in cur_words) / len(cur_words)
            cells.append((txt, cur_words[0].x0, cur_words[-1].x1, avg_c))
            cur_words = [w]
        else:
            cur_words.append(w)
    txt = " ".join(cw.text for cw in cur_words).strip()
    avg_c = sum(cw.conf for cw in cur_words) / len(cur_words)
    cells.append((txt, cur_words[0].x0, cur_words[-1].x1, avg_c))
    return cells


def detect_side_by_side_panels(lines: List[List[WordBox]], page_width: float) -> List[Tuple[float, float]]:
    """
    Detects if a page contains multiple side-by-side tables (multi-column result sheets)
    by checking if a header row repeats 'roll_no' (e.g., Roll No | Marks | Roll No | Marks).
    Returns list of (x_min, x_max) panel bounds.
    """
    for line in lines[:12]:
        cells = group_line_into_cells(line, gap_multiplier=1.1)
        roll_xs: List[float] = []
        for txt, x0, x1, _ in cells:
            if match_header_field(txt) == "roll_no":
                roll_xs.append(x0)
        if len(roll_xs) >= 2:
            roll_xs.sort()
            panels: List[Tuple[float, float]] = []
            for idx, rx in enumerate(roll_xs):
                x_start = 0.0 if idx == 0 else max(0.0, rx - 12.0)
                x_end = page_width + 50.0 if idx == len(roll_xs) - 1 else max(x_start + 10.0, roll_xs[idx + 1] - 12.0)
                panels.append((x_start, x_end))
            return panels
    return [(0.0, page_width + 50.0)]


@dataclass
class DetectedTableSchema:
    header_line_index: int
    columns: Dict[str, Tuple[float, float]]  # field_name -> (x_min, x_max)
    all_column_bounds: List[Tuple[float, float]]  # ordered column intervals
    header_labels: List[str]
    field_to_col_idx: Dict[str, int]


def detect_table_schema(
    lines: List[List[WordBox]],
    panel_x0: float,
    panel_x1: float,
    custom_mapping: Optional[Dict[str, int]] = None,
) -> Optional[DetectedTableSchema]:
    """
    Identifies the header row and builds X-coordinate column boundaries.
    Never guesses column roles by numeric position unless `custom_mapping` is explicitly provided.
    """
    # Search first 15 lines of the panel for a recognized header row
    best_match: Optional[DetectedTableSchema] = None
    best_score = 0

    for idx, line in enumerate(lines[:15]):
        cells = group_line_into_cells(line, gap_multiplier=1.15)
        if len(cells) < 2:
            continue

        matched_fields: Dict[str, int] = {}
        labels = [c[0] for c in cells]
        for c_idx, (txt, cx0, cx1, _) in enumerate(cells):
            field_name = match_header_field(txt)
            if field_name and field_name not in matched_fields:
                matched_fields[field_name] = c_idx

        # Also check 2-line wrapped headers (e.g. "Roll" on line idx, "Number" on line idx+1)
        if ("roll_no" not in matched_fields or ("raw_marks" not in matched_fields and "normalized_marks" not in matched_fields)) and idx + 1 < len(lines):
            next_cells = group_line_into_cells(lines[idx + 1], gap_multiplier=1.15)
            merged_labels = list(labels)
            for c_idx, (txt, cx0, cx1, _) in enumerate(cells):
                xc = (cx0 + cx1) / 2.0
                for ntxt, nx0, nx1, _ in next_cells:
                    nxc = (nx0 + nx1) / 2.0
                    if abs(xc - nxc) <= max(25.0, (cx1 - cx0) * 0.8):
                        combined = f"{txt} {ntxt}".strip()
                        merged_labels[c_idx] = combined
                        f2 = match_header_field(combined)
                        if f2 and f2 not in matched_fields:
                            matched_fields[f2] = c_idx
            labels = merged_labels

        # Apply explicit admin custom column mapping if provided
        if custom_mapping:
            for field_name, col_idx in custom_mapping.items():
                if isinstance(col_idx, int) and 0 <= col_idx < len(cells):
                    matched_fields[field_name] = col_idx

        has_roll = "roll_no" in matched_fields
        has_marks = ("raw_marks" in matched_fields) or ("normalized_marks" in matched_fields)
        score = len(matched_fields) + (5 if has_roll else 0) + (5 if has_marks else 0)

        if has_roll and has_marks and score > best_score:
            # Build X boundaries using midpoints between adjacent header cells
            bounds: List[Tuple[float, float]] = []
            for c_idx, (_, cx0, cx1, _) in enumerate(cells):
                left = panel_x0 if c_idx == 0 else (cells[c_idx - 1][2] + cx0) / 2.0
                right = panel_x1 if c_idx == len(cells) - 1 else (cx1 + cells[c_idx + 1][1]) / 2.0
                bounds.append((left, right))

            col_map = {fname: bounds[c_idx] for fname, c_idx in matched_fields.items()}
            best_score = score
            best_match = DetectedTableSchema(
                header_line_index=idx,
                columns=col_map,
                all_column_bounds=bounds,
                header_labels=labels,
                field_to_col_idx=matched_fields,
            )

    # If custom_mapping is supplied even on a headerless PDF, build bounds from first dense data row
    if best_match is None and custom_mapping:
        for idx, line in enumerate(lines[:10]):
            cells = group_line_into_cells(line, gap_multiplier=1.15)
            max_idx = max(custom_mapping.values()) if custom_mapping else 0
            if len(cells) > max_idx:
                bounds = []
                for c_idx, (_, cx0, cx1, _) in enumerate(cells):
                    left = panel_x0 if c_idx == 0 else (cells[c_idx - 1][2] + cx0) / 2.0
                    right = panel_x1 if c_idx == len(cells) - 1 else (cx1 + cells[c_idx + 1][1]) / 2.0
                    bounds.append((left, right))
                col_map = {fname: bounds[c_idx] for fname, c_idx in custom_mapping.items() if 0 <= c_idx < len(bounds)}
                return DetectedTableSchema(
                    header_line_index=-1,
                    columns=col_map,
                    all_column_bounds=bounds,
                    header_labels=[f"Column {i}" for i in range(len(cells))],
                    field_to_col_idx=dict(custom_mapping),
                )

    return best_match


def assign_line_to_schema(line: List[WordBox], schema: DetectedTableSchema) -> Tuple[Dict[str, str], float]:
    """Maps words in a visual line into their corresponding schema columns by X-center."""
    buckets: Dict[str, List[WordBox]] = defaultdict(list)
    confs: List[float] = []
    for w in line:
        xc = w.xc
        assigned = False
        for fname, (bx0, bx1) in schema.columns.items():
            if bx0 <= xc <= bx1:
                buckets[fname].append(w)
                confs.append(w.conf)
                assigned = True
                break
        if not assigned:
            # Nearest column fallback only if within 8pt of column edge
            best_f = None
            best_d = 8.0
            for fname, (bx0, bx1) in schema.columns.items():
                d = min(abs(xc - bx0), abs(xc - bx1))
                if d < best_d:
                    best_d = d
                    best_f = fname
            if best_f:
                buckets[best_f].append(w)
                confs.append(w.conf)

    row = {fname: " ".join(w.text for w in sorted(ws, key=lambda x: x.x0)).strip() for fname, ws in buckets.items()}
    avg_conf = (sum(confs) / len(confs)) if confs else 0.0
    return row, avg_conf


# =============================================================================
# STRICT ROLL NUMBER, MARKS & OCR DISAMBIGUATION VALIDATOR
# =============================================================================
OCR_DIGIT_MAP = str.maketrans({
    "O": "0", "o": "0", "Q": "0", "D": "0",
    "I": "1", "l": "1", "|": "1", "!": "1",
    "S": "5", "s": "5",
    "B": "8",
    "Z": "2", "z": "2",
    "G": "6",
})

CATEGORY_MAP = {
    "GEN": "GEN", "GENERAL": "GEN", "UR": "GEN", "UNRESERVED": "GEN",
    "OBC": "OBC", "OBC-NCL": "OBC", "OBC-CL": "OBC", "BC": "OBC",
    "EWS": "EWS",
    "MBC": "MBC", "SBC": "MBC",
    "SC": "SC",
    "ST": "ST",
    "SAH": "SAHARIYA", "SAHARIYA": "SAHARIYA",
}

GENDER_MAP = {
    "M": "M", "MALE": "M", "BOY": "M", "पुरुष": "M",
    "F": "F", "FEMALE": "F", "GIRL": "F", "महिला": "F",
    "T": "T", "TRANSGENDER": "T", "OTHER": "T",
}


def disambiguate_ocr_numeric(raw_text: str, allow_decimal: bool = True, allow_negative: bool = True) -> Tuple[str, bool]:
    """
    Fixes common OCR confusions (0/O, 1/I/l, 5/S, 8/B) ONLY when the token is predominantly numeric
    or inside a validated numeric/roll column. Returns (cleaned_text, was_corrected).
    """
    s = str(raw_text or "").strip()
    if not s:
        return "", False

    # Reject obvious dates immediately before any OCR substitution
    if DATE_PATTERN.match(s):
        return s, False

    # Count digits vs OCR-confusable letters vs other letters
    confusable = set("OoQDIl|!SsBZzG")
    digits = sum(1 for c in s if c.isdigit())
    conf_chars = sum(1 for c in s if c in confusable)
    other_alpha = sum(1 for c in s if c.isalpha() and c not in confusable)

    # If it contains unrelated alphabetic words (e.g. "ABSENT", "GEN", "PASS"), do NOT coerce
    if other_alpha > 0:
        return s, False
    if digits == 0 and conf_chars > 0:
        return s, False

    translated = s.translate(OCR_DIGIT_MAP)
    was_corrected = translated != s

    # Clean stray spaces/commas inside numbers
    translated = translated.replace(",", "").replace(" ", "")
    if not allow_decimal:
        translated = translated.replace(".", "")
    if not allow_negative and translated.startswith("-"):
        return s, False
    return translated, was_corrected


def validate_roll_number(raw_roll: str, is_ocr: bool, min_len: int = 4, max_len: int = 22) -> Tuple[Optional[str], bool, Optional[str]]:
    """
    Validates a Roll Number strictly as a string (preserving leading zeros and >10 digits).
    Returns (roll_no_or_None, ocr_corrected, error_reason).
    """
    s = str(raw_roll or "").strip()
    if not s:
        return None, False, "EMPTY_ROLL_NO"
    if DATE_PATTERN.match(s):
        return None, False, "DATE_IN_ROLL_COLUMN"
    if is_page_noise_line(s):
        return None, False, "PAGE_NOISE_IN_ROLL"

    # Reject if header text leaked into data row
    if match_header_field(s) is not None:
        return None, False, "HEADER_ROW_LEAK"

    ocr_corrected = False
    if is_ocr:
        cleaned, ocr_corrected = disambiguate_ocr_numeric(s, allow_decimal=False, allow_negative=False)
    else:
        cleaned = re.sub(r"\s+", "", s)

    # Allow alphanumeric roll numbers like "RJ0012345" or pure numeric with leading zeros "000123456789"
    if not re.fullmatch(r"[A-Za-z0-9/-]+", cleaned):
        return None, ocr_corrected, f"INVALID_ROLL_CHARS:{s}"

    digit_count = sum(1 for c in cleaned if c.isdigit())
    if digit_count < min_len:
        return None, ocr_corrected, f"ROLL_TOO_SHORT:{cleaned}"
    if len(cleaned) > max_len:
        return None, ocr_corrected, f"ROLL_TOO_LONG:{cleaned}"

    return cleaned, ocr_corrected, None


def validate_marks_value(
    raw_val: str,
    is_ocr: bool,
    min_marks: float = -50.0,
    max_marks: Optional[float] = None,
    allow_empty: bool = False,
) -> Tuple[Optional[float], bool, Optional[str]]:
    """
    Validates a marks field strictly. Never assigns a default value on failure.
    Rejects dates, category codes, strings like ABSENT/NA, and out-of-range numbers.
    """
    s = str(raw_val or "").strip()
    if not s or s.upper() in {"-", "--", "NA", "N/A", "NULL", "NONE"}:
        return (None, False, None) if allow_empty else (None, False, "MISSING_MARKS")

    if s.upper() in {"AB", "ABS", "ABSENT", "DQ", "DISQUALIFIED", "WITHHELD"}:
        return None, False, f"NON_NUMERIC_STATUS:{s.upper()}"

    if DATE_PATTERN.match(s):
        return None, False, f"DATE_IN_MARKS:{s}"

    if s.upper() in CATEGORY_MAP or s.upper() in GENDER_MAP:
        return None, False, f"CATEGORY_OR_GENDER_IN_MARKS:{s}"

    ocr_corrected = False
    if is_ocr:
        cleaned, ocr_corrected = disambiguate_ocr_numeric(s, allow_decimal=True, allow_negative=True)
    else:
        cleaned = s.replace(",", "").strip()

    if not re.fullmatch(r"-?\d+(?:\.\d{1,6})?", cleaned):
        return None, ocr_corrected, f"INVALID_MARKS_FORMAT:{s}"

    try:
        val = float(cleaned)
    except ValueError:
        return None, ocr_corrected, f"FLOAT_PARSE_FAILED:{s}"

    if not math.isfinite(val):
        return None, ocr_corrected, "NON_FINITE_MARKS"

    # Guard against roll number / application number leaking into marks column
    upper_bound = max_marks if max_marks is not None else 5000.0
    if val < min_marks or val > upper_bound:
        return None, ocr_corrected, f"MARKS_OUT_OF_RANGE:{val} (allowed {min_marks}..{upper_bound})"

    return round(val, 4), ocr_corrected, None


def normalize_category(raw: str) -> str:
    s = re.sub(r"\s+", " ", str(raw or "").strip().upper())
    if not s:
        return "UNKNOWN"
    for k, v in CATEGORY_MAP.items():
        if s == k or s.startswith(k + " ") or s.startswith(k + "/"):
            return v
    return s[:16]


def normalize_gender(raw: str) -> str:
    s = re.sub(r"\s+", " ", str(raw or "").strip().upper())
    if not s:
        return "UNKNOWN"
    return GENDER_MAP.get(s, GENDER_MAP.get(s[:1], "UNKNOWN"))


def normalize_area(raw: str) -> str:
    s = re.sub(r"\s+", " ", str(raw or "").strip().upper())
    if not s:
        return "NON-TSP"
    if "NON" in s and "TSP" in s:
        return "NON-TSP"
    if s in ("NO", "N", "NT", "NTSP", "FALSE", "0", "-") or "NTSP" in s:
        return "NON-TSP"
    if s in ("YES", "Y", "TRUE", "1") or "TSP" in s:
        return "TSP"
    return "NON-TSP"


def normalize_sub_category(raw: str) -> str:
    s = re.sub(r"\s+", " ", str(raw or "").strip().upper())
    if not s or s in ("-", "--", "NA", "N/A", "NONE", "NIL", "NO", "NULL"):
        return ""
    if "WIDOW" in s or s == "WD":
        return "WD"
    if "DIVORCE" in s or s in ("DV", "DIV"):
        return "DV"
    if "EX" in s and ("SER" in s or s in ("EX", "EXS", "EX-S", "EXM")):
        return "EX"
    if "SPORT" in s or s in ("SP", "MSP"):
        return "SPORTS"
    if any(k in s for k in ("PH", "PWD", "LD", "CP", "VI", "HI", "BL", "LV", "OH", "HANDICAP")):
        return "PH"
    return s[:16]


def parse_official_rank(raw: str) -> Optional[int]:
    s = re.sub(r"[^0-9]", "", str(raw or "").strip())
    if not s or len(s) > 8:
        return None
    try:
        val = int(s)
        return val if val >= 1 else None
    except ValueError:
        return None


# =============================================================================
# PDF ANALYZER & MULTI-ENGINE EXTRACTOR
# =============================================================================
class PDFExtractorV241:
    """
    Analyzes PDF structure (NATIVE_TEXT / SCANNED_IMAGE / HYBRID), detects headers,
    extracts candidates across single/multi-column/multi-page tables with OCR fallback,
    and validates every field.
    """

    def __init__(self, config: BuildConfig):
        self.config = config
        self.ocr_engine = OCREngineV241(
            dpi=config.ocr_dpi,
            retry_dpi=config.ocr_retry_dpi,
            retry_threshold=config.ocr_retry_threshold,
        )

    def _get_native_page_words(self, pdf_path: str, page_index: int) -> Tuple[List[WordBox], float, float]:
        """Extracts native word bounding boxes using PyMuPDF (primary) or pdfplumber (fallback)."""
        if fitz is not None:
            doc = fitz.open(pdf_path)
            try:
                page = doc[page_index]
                w_pt, h_pt = float(page.rect.width), float(page.rect.height)
                raw_words = page.get_text("words")  # (x0, y0, x1, y1, word, block, line, word_no)
                boxes = [
                    WordBox(
                        text=str(rw[4]).strip(),
                        x0=float(rw[0]),
                        y0=float(rw[1]),
                        x1=float(rw[2]),
                        y1=float(rw[3]),
                        conf=100.0,
                        page_num=page_index + 1,
                    )
                    for rw in raw_words
                    if str(rw[4]).strip()
                ]
                return boxes, w_pt, h_pt
            finally:
                doc.close()

        if pdfplumber is not None:
            with pdfplumber.open(pdf_path) as pdf:
                page = pdf.pages[page_index]
                w_pt, h_pt = float(page.width), float(page.height)
                raw_words = page.extract_words(keep_blank_chars=False, use_text_flow=False) or []
                boxes = [
                    WordBox(
                        text=str(rw["text"]).strip(),
                        x0=float(rw["x0"]),
                        y0=float(rw["top"]),
                        x1=float(rw["x1"]),
                        y1=float(rw["bottom"]),
                        conf=100.0,
                        page_num=page_index + 1,
                    )
                    for rw in raw_words
                    if str(rw.get("text", "")).strip()
                ]
                return boxes, w_pt, h_pt

        raise RKGBuildError("Neither PyMuPDF (fitz) nor pdfplumber is installed for native PDF extraction.")

    def _get_page_count(self, pdf_path: str) -> int:
        if fitz is not None:
            doc = fitz.open(pdf_path)
            try:
                return len(doc)
            finally:
                doc.close()
        if pdfplumber is not None:
            with pdfplumber.open(pdf_path) as pdf:
                return len(pdf.pages)
        if pypdf is not None:
            return len(pypdf.PdfReader(pdf_path).pages)
        raise RKGBuildError("No PDF engine available.")

    def analyze_pdf(self, pdf_path: str) -> PDFAnalysisReport:
        """
        Inspects PDF to classify NATIVE_TEXT / SCANNED_IMAGE / HYBRID, detect repeated
        headers/footers, table structure, and column headers.
        """
        validate_pdf_file(pdf_path)
        total_pages = self._get_page_count(pdf_path)
        engine_name = "PyMuPDF" if fitz is not None else "pdfplumber"

        page_types: Dict[int, str] = {}
        native_pages = 0
        scanned_pages = 0
        top_bottom_lines: Counter[str] = Counter()
        sample_page_words: Optional[Tuple[List[WordBox], float]] = None

        # Classify every page (native word extraction is very fast)
        for p_idx in range(total_pages):
            words, w_pt, h_pt = self._get_native_page_words(pdf_path, p_idx)
            alnum_chars = sum(len(re.sub(r"\W+", "", w.text)) for w in words)
            if alnum_chars >= 35:
                page_types[p_idx + 1] = "NATIVE_TEXT"
                native_pages += 1
                if sample_page_words is None:
                    sample_page_words = (words, w_pt)
                # Track top/bottom 10% lines for repeated header/footer detection
                if total_pages >= 2:
                    edge_words = [w for w in words if w.y0 <= h_pt * 0.08 or w.y1 >= h_pt * 0.92]
                    for ln in cluster_words_into_lines(edge_words):
                        txt = " ".join(w.text for w in ln).strip()
                        # Never classify data rows (containing 5+ digit roll numbers) as repeated headers/footers
                        if txt and not match_header_field(txt) and not re.search(r"\b\d{5,}\b", txt):
                            norm_txt = re.sub(r"\d+", "#", txt).strip()
                            top_bottom_lines[norm_txt] += 1
            else:
                page_types[p_idx + 1] = "SCANNED_IMAGE"
                scanned_pages += 1

        if native_pages > 0 and scanned_pages == 0:
            pdf_type = "NATIVE_TEXT"
        elif scanned_pages > 0 and native_pages == 0:
            pdf_type = "SCANNED_IMAGE"
        else:
            pdf_type = "HYBRID"

        repeated_hf = [
            txt for txt, cnt in top_bottom_lines.items()
            if total_pages >= 2 and cnt >= max(2, int(native_pages * 0.6))
        ]

        # If scanned-only, OCR page 1 for header/structure preview
        if sample_page_words is None and total_pages > 0:
            ocr_words, _, _ = self.ocr_engine.extract_words(pdf_path, 0)
            sample_page_words = (ocr_words, 595.0)

        detected_headers: List[str] = []
        possible_columns: Dict[str, Optional[int]] = {}
        table_structure = "UNKNOWN"
        sample_rows: List[List[str]] = []

        if sample_page_words:
            words, w_pt = sample_page_words
            lines = cluster_words_into_lines(words)
            panels = detect_side_by_side_panels(lines, w_pt)
            table_structure = "MULTI_COLUMN" if len(panels) > 1 else "SINGLE_COLUMN"

            p0_x0, p0_x1 = panels[0]
            p0_words = [w for w in words if p0_x0 <= w.xc <= p0_x1]
            p0_lines = cluster_words_into_lines(p0_words)
            schema = detect_table_schema(p0_lines, p0_x0, p0_x1, self.config.column_mapping)
            if schema:
                detected_headers = schema.header_labels
                possible_columns = dict(schema.field_to_col_idx)
            for ln in p0_lines[:8]:
                sample_rows.append([c[0] for c in group_line_into_cells(ln, gap_multiplier=1.15)])

        return PDFAnalysisReport(
            pdf_type=pdf_type,
            total_pages=total_pages,
            native_pages=native_pages,
            scanned_pages=scanned_pages,
            detected_headers=detected_headers,
            table_structure=table_structure,
            possible_columns=possible_columns,
            repeated_headers_footers=repeated_hf,
            page_types=page_types,
            sample_rows=sample_rows,
            engine_available=engine_name,
        )

    def _is_repeated_hf(self, line_text: str, repeated_patterns: List[str]) -> bool:
        if is_page_noise_line(line_text):
            return True
        if not repeated_patterns or re.search(r"\b\d{5,}\b", line_text):
            return False
        norm_txt = re.sub(r"\d+", "#", line_text).strip()
        return norm_txt in repeated_patterns

    def _extract_single_page(
        self,
        pdf_path: str,
        page_index: int,
        page_type: str,
        repeated_hf: List[str],
        inherited_schemas: Optional[List[Tuple[Tuple[float, float], DetectedTableSchema]]],
    ) -> Tuple[List[CandidateRecord], List[Dict[str, Any]], PageExtractionStats, Optional[List[Tuple[Tuple[float, float], DetectedTableSchema]]]]:
        t0 = time.perf_counter()
        page_num = page_index + 1
        is_ocr = page_type == "SCANNED_IMAGE"
        ocr_conf: Optional[float] = None
        retried_ocr = False

        if is_ocr:
            words, ocr_conf, retried_ocr = self.ocr_engine.extract_words(pdf_path, page_index)
            w_pt = max((w.x1 for w in words), default=595.0) + 20.0
            engine_used = f"Tesseract({self.ocr_engine.lang})"
            extraction_method = "OCR_RETRY" if retried_ocr else "OCR"
        else:
            words, w_pt, _ = self._get_native_page_words(pdf_path, page_index)
            engine_used = "PyMuPDF" if fitz is not None else "pdfplumber"
            extraction_method = "NATIVE_TEXT"

        lines = cluster_words_into_lines(words)
        panels = detect_side_by_side_panels(lines, w_pt)

        # If current page has no header row (e.g. continuation page 2..N), reuse inherited panels & schemas
        if len(panels) == 1 and inherited_schemas and len(inherited_schemas) > 1:
            # Verify if page 2+ doesn't have its own header; if not, reuse multi-panel layout
            test_schema = detect_table_schema(lines, panels[0][0], panels[0][1], self.config.column_mapping)
            if test_schema is None:
                panels = [p_bounds for p_bounds, _ in inherited_schemas]

        records: List[CandidateRecord] = []
        invalid_rows: List[Dict[str, Any]] = []
        active_schemas: List[Tuple[Tuple[float, float], DetectedTableSchema]] = []
        total_rows_detected = 0

        for p_idx, (px0, px1) in enumerate(panels):
            p_words = [w for w in words if px0 <= w.xc <= px1]
            p_lines = cluster_words_into_lines(p_words)
            if not p_lines:
                continue

            schema = detect_table_schema(p_lines, px0, px1, self.config.column_mapping)
            start_line = 0
            if schema is not None:
                start_line = schema.header_line_index + 1
                active_schemas.append(((px0, px1), schema))
            elif inherited_schemas and p_idx < len(inherited_schemas):
                schema = inherited_schemas[p_idx][1]
                start_line = 0
                active_schemas.append(((px0, px1), schema))
            else:
                continue

            last_record: Optional[CandidateRecord] = None
            for ln in p_lines[start_line:]:
                full_line_text = " ".join(w.text for w in ln).strip()
                if self._is_repeated_hf(full_line_text, repeated_hf):
                    continue

                row_dict, line_conf = assign_line_to_schema(ln, schema)
                raw_roll = row_dict.get("roll_no", "").strip()
                raw_name = row_dict.get("candidate_name", "").strip()
                raw_m_str = row_dict.get("raw_marks", "").strip()
                norm_m_str = row_dict.get("normalized_marks", "").strip()

                # Skip repeated header rows mid-page
                if raw_roll and match_header_field(raw_roll) == "roll_no":
                    continue

                # Handle wrapped candidate names: line has ONLY candidate_name (no roll, no marks)
                if not raw_roll and not raw_m_str and not norm_m_str and raw_name and last_record is not None:
                    # Ensure it's alphabetic name continuation, not stray numbers
                    if re.search(r"[A-Za-z\u0900-\u097F]", raw_name) and not re.search(r"\d{4,}", raw_name):
                        last_record.candidate_name = f"{last_record.candidate_name} {raw_name}".strip()
                        continue

                # Skip completely empty or non-data footer lines
                if not raw_roll and not raw_m_str and not norm_m_str:
                    continue

                total_rows_detected += 1

                roll_no, roll_ocr_fix, roll_err = validate_roll_number(
                    raw_roll, is_ocr=is_ocr, min_len=self.config.min_roll_length, max_len=self.config.max_roll_length
                )
                if roll_err or not roll_no:
                    invalid_rows.append({
                        "page": page_num,
                        "reason": roll_err or "INVALID_ROLL",
                        "raw_line": full_line_text[:180],
                    })
                    last_record = None
                    continue

                # Validate raw_marks and normalized_marks independently (NEVER invent normalized_marks)
                has_raw_col = "raw_marks" in schema.columns
                has_norm_col = "normalized_marks" in schema.columns

                raw_marks: Optional[float] = None
                norm_marks: Optional[float] = None
                marks_ocr_fix = False
                marks_err: Optional[str] = None

                if has_raw_col:
                    raw_marks, r_fix, r_err = validate_marks_value(
                        raw_m_str,
                        is_ocr=is_ocr,
                        min_marks=self.config.min_marks,
                        max_marks=self.config.max_marks,
                        allow_empty=has_norm_col,
                    )
                    marks_ocr_fix = marks_ocr_fix or r_fix
                    if r_err:
                        marks_err = r_err

                if has_norm_col:
                    norm_marks, n_fix, n_err = validate_marks_value(
                        norm_m_str,
                        is_ocr=is_ocr,
                        min_marks=self.config.min_marks,
                        max_marks=self.config.max_marks,
                        allow_empty=True,
                    )
                    marks_ocr_fix = marks_ocr_fix or n_fix
                    if n_err and raw_marks is None:
                        marks_err = n_err

                if raw_marks is None and norm_marks is None:
                    invalid_rows.append({
                        "page": page_num,
                        "roll_no": roll_no,
                        "reason": marks_err or "MISSING_MARKS",
                        "raw_line": full_line_text[:180],
                    })
                    last_record = None
                    continue

                # Confidence score calculation (0.0 to 1.0)
                if is_ocr:
                    base_conf = max(0.0, min(1.0, (line_conf / 100.0) if line_conf > 0 else ((ocr_conf or 60.0) / 100.0)))
                    if roll_ocr_fix or marks_ocr_fix:
                        base_conf = max(0.55, base_conf - 0.04)
                else:
                    base_conf = 0.99

                rec = CandidateRecord(
                    roll_no=roll_no,
                    candidate_name=re.sub(r"\s+", " ", raw_name).strip(),
                    raw_marks=raw_marks,
                    normalized_marks=norm_marks,  # Strictly None if absent
                    category=normalize_category(row_dict.get("category", "")),
                    gender=normalize_gender(row_dict.get("gender", "")),
                    area=normalize_area(row_dict.get("area", "")),
                    source_page=page_num,
                    extraction_method=extraction_method,
                    confidence_score=round(base_conf, 4),
                    official_rank=parse_official_rank(row_dict.get("official_rank", "")),
                    sub_category=normalize_sub_category(row_dict.get("sub_category", "")),
                    row_order=(page_num * 100000) + len(records),
                    ocr_corrected=(roll_ocr_fix or marks_ocr_fix),
                )
                records.append(rec)
                last_record = rec

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        stats = PageExtractionStats(
            page_num=page_num,
            page_type=page_type,
            engine_used=engine_used,
            ocr_confidence=ocr_conf,
            rows_detected=total_rows_detected,
            valid_records=len(records),
            invalid_records=len(invalid_rows),
            retried_ocr=retried_ocr,
            panels_detected=len(panels),
            duration_ms=elapsed_ms,
        )
        return records, invalid_rows, stats, (active_schemas or inherited_schemas)

    def extract_all(
        self, pdf_path: str, analysis: PDFAnalysisReport
    ) -> Tuple[List[CandidateRecord], List[Dict[str, Any]], List[Dict[str, Any]], List[PageExtractionStats]]:
        """
        Extracts and validates all candidate records across all pages in memory-safe batches.
        Handles deduplication and raises ColumnMappingRequiredError if no Roll/Marks schema exists.
        """
        if not analysis.possible_columns and not self.config.column_mapping:
            raise ColumnMappingRequiredError(
                "Could not detect clear Roll Number and Marks column headings in the PDF. "
                "Please provide manual column mapping in the Rank Manager dashboard.",
                detected_headers=analysis.detected_headers,
                sample_rows=analysis.sample_rows,
            )

        has_roll = ("roll_no" in analysis.possible_columns) or (
            self.config.column_mapping is not None and "roll_no" in self.config.column_mapping
        )
        has_marks = (
            "raw_marks" in analysis.possible_columns
            or "normalized_marks" in analysis.possible_columns
            or (
                self.config.column_mapping is not None
                and ("raw_marks" in self.config.column_mapping or "normalized_marks" in self.config.column_mapping)
            )
        )
        if not (has_roll and has_marks):
            raise ColumnMappingRequiredError(
                "PDF does not contain both a clear Roll Number column and a Marks column. Manual column mapping required.",
                detected_headers=analysis.detected_headers,
                sample_rows=analysis.sample_rows,
            )

        all_raw_records: List[CandidateRecord] = []
        all_invalid: List[Dict[str, Any]] = []
        all_page_stats: List[PageExtractionStats] = []
        inherited_schemas: Optional[List[Tuple[Tuple[float, float], DetectedTableSchema]]] = None

        # Process Page 1 first to establish inherited table schema for multi-page tables
        recs_0, inv_0, stats_0, inherited_schemas = self._extract_single_page(
            pdf_path, 0, analysis.page_types.get(1, "NATIVE_TEXT"), analysis.repeated_headers_footers, None
        )
        all_raw_records.extend(recs_0)
        all_invalid.extend(inv_0)
        all_page_stats.append(stats_0)

        # Process remaining pages in batches (parallelized safely for large PDFs)
        remaining = list(range(1, analysis.total_pages))
        for b_start in range(0, len(remaining), self.config.batch_size):
            batch = remaining[b_start : b_start + self.config.batch_size]
            if len(batch) > 1 and self.config.max_workers > 1:
                with concurrent.futures.ThreadPoolExecutor(max_workers=self.config.max_workers) as pool:
                    futures = {
                        pool.submit(
                            self._extract_single_page,
                            pdf_path,
                            p_idx,
                            analysis.page_types.get(p_idx + 1, "NATIVE_TEXT"),
                            analysis.repeated_headers_footers,
                            inherited_schemas,
                        ): p_idx
                        for p_idx in batch
                    }
                    page_results: Dict[int, Any] = {}
                    for fut in concurrent.futures.as_completed(futures):
                        p_idx = futures[fut]
                        page_results[p_idx] = fut.result()
                    for p_idx in batch:
                        r, inv, st, sch = page_results[p_idx]
                        all_raw_records.extend(r)
                        all_invalid.extend(inv)
                        all_page_stats.append(st)
                        if sch and not inherited_schemas:
                            inherited_schemas = sch
            else:
                for p_idx in batch:
                    r, inv, st, sch = self._extract_single_page(
                        pdf_path,
                        p_idx,
                        analysis.page_types.get(p_idx + 1, "NATIVE_TEXT"),
                        analysis.repeated_headers_footers,
                        inherited_schemas,
                    )
                    all_raw_records.extend(r)
                    all_invalid.extend(inv)
                    all_page_stats.append(st)
                    if sch and not inherited_schemas:
                        inherited_schemas = sch
            gc.collect()

        # Apply optional admin manual corrections before deduplication
        if self.config.manual_corrections:
            corr_map = {str(c["roll_no"]).strip(): c for c in self.config.manual_corrections if c.get("roll_no")}
            for rec in all_raw_records:
                if rec.roll_no in corr_map:
                    c = corr_map[rec.roll_no]
                    if "candidate_name" in c:
                        rec.candidate_name = str(c["candidate_name"]).strip()
                    if "raw_marks" in c and c["raw_marks"] is not None:
                        rec.raw_marks = float(c["raw_marks"])
                    if "normalized_marks" in c:
                        rec.normalized_marks = float(c["normalized_marks"]) if c["normalized_marks"] is not None else None
                    if "category" in c:
                        rec.category = normalize_category(c["category"])
                    if "gender" in c:
                        rec.gender = normalize_gender(c["gender"])
                    if "area" in c:
                        rec.area = normalize_area(c["area"])
                    rec.confidence_score = 1.0
                    rec.extraction_method = f"{rec.extraction_method}+ADMIN_VERIFIED"

        # Deduplicate Roll Numbers strictly, keeping highest-confidence record & logging duplicates
        dedup_map: Dict[str, CandidateRecord] = {}
        duplicates: List[Dict[str, Any]] = []
        for rec in all_raw_records:
            if rec.roll_no in dedup_map:
                existing = dedup_map[rec.roll_no]
                duplicates.append({
                    "roll_no": rec.roll_no,
                    "kept_page": existing.source_page,
                    "duplicate_page": rec.source_page,
                    "existing_marks": existing.raw_marks,
                    "duplicate_marks": rec.raw_marks,
                })
                if rec.confidence_score > existing.confidence_score:
                    dedup_map[rec.roll_no] = rec
            else:
                dedup_map[rec.roll_no] = rec

        return list(dedup_map.values()), duplicates, all_invalid, all_page_stats


# =============================================================================
# ADVANCED RANKING ENGINE (EXACT OFFICIAL PDF MERIT RANK + SEQUENTIAL GROUP RANKS)
# =============================================================================
class RankingEngineV241:
    """
    Preserves the EXACT Official Merit Rank from the PDF (no same-rank collapsing!)
    and computes exact sequential (1, 2, 3...) ranks in that official merit order for:
    - Overall Rank (exact PDF Merit Rank when present, else sequential PDF order)
    - Category Rank (e.g., SC, OBC, GEN, EWS, MBC, ST)
    - Total Male / Female Rank (across ALL candidates)
    - Category + Male / Female Rank (e.g., SC MALE, OBC FEMALE)
    - TSP Rank / Non-TSP Rank
    - Sub-Category Rank (WD, DV, PH, EX, SPORTS)
    - Normalized Marks Rank (ONLY when official normalized marks exist)
    - Tie-Group Info (count, start rank, end rank for equal marks — informational only)
    """

    @staticmethod
    def _assign_sequential_ranks(items: List[CandidateRecord], attr_name: str) -> None:
        """Assigns exact 1, 2, 3... sequential ranks following the already-sorted official merit order."""
        for idx, rec in enumerate(items, start=1):
            setattr(rec, attr_name, idx)

    @classmethod
    def compute_rankings(
        cls, records: List[CandidateRecord], ranking_policy: str = "AUTO"
    ) -> Tuple[List[CandidateRecord], Dict[str, Any]]:
        if not records:
            raise ValidationFailedError("Zero valid candidate records available for ranking.")

        norm_count = sum(1 for r in records if r.normalized_marks is not None)
        has_official_normalized = norm_count > 0 and (norm_count / len(records)) >= 0.95

        policy = (ranking_policy or "AUTO").upper()
        if policy == "NORMALIZED_MARKS":
            if not has_official_normalized:
                raise ValidationFailedError(
                    "Ranking policy is NORMALIZED_MARKS, but official normalized marks are absent in the PDF."
                )
            effective_basis = "NORMALIZED_MARKS"
        elif policy == "RAW_MARKS":
            effective_basis = "RAW_MARKS"
        else:
            effective_basis = "NORMALIZED_MARKS" if has_official_normalized else "RAW_MARKS"

        # Assign primary ranking_score
        for r in records:
            if effective_basis == "NORMALIZED_MARKS":
                r.ranking_score = r.normalized_marks if r.normalized_marks is not None else r.raw_marks
            else:
                r.ranking_score = r.raw_marks if r.raw_marks is not None else r.normalized_marks

        # 1. Exact Official PDF Merit Order (ZERO tie-collapsing!)
        official_present = sum(1 for r in records if r.official_rank is not None and r.official_rank >= 1)
        use_official_pdf_rank = official_present > 0 and (official_present / len(records)) >= 0.80

        if use_official_pdf_rank:
            records.sort(
                key=lambda r: (
                    r.official_rank if r.official_rank is not None else 10**9,
                    -float(r.ranking_score if r.ranking_score is not None else -10**9),
                    r.row_order,
                    r.roll_no,
                )
            )
            for idx, r in enumerate(records, start=1):
                r.overall_rank = r.official_rank if (r.official_rank is not None and r.official_rank >= 1) else idx
        else:
            # No Merit column in PDF -> sort by score descending, preserving exact PDF row order on ties
            records.sort(
                key=lambda r: (
                    -float(r.ranking_score if r.ranking_score is not None else -10**9),
                    r.row_order,
                    r.roll_no,
                )
            )
            cls._assign_sequential_ranks(records, "overall_rank")

        # 2. Category Rank (in exact official merit order)
        by_cat: Dict[str, List[CandidateRecord]] = defaultdict(list)
        for r in records:
            by_cat[r.category].append(r)
        for grp in by_cat.values():
            cls._assign_sequential_ranks(grp, "category_rank")

        # 3. Total Male / Female Rank (across ALL candidates, in exact official merit order)
        by_gen: Dict[str, List[CandidateRecord]] = defaultdict(list)
        for r in records:
            by_gen[r.gender].append(r)
        for grp in by_gen.values():
            cls._assign_sequential_ranks(grp, "gender_rank")

        # 4. Category + Male / Female Rank (in exact official merit order)
        by_cat_gen: Dict[Tuple[str, str], List[CandidateRecord]] = defaultdict(list)
        for r in records:
            by_cat_gen[(r.category, r.gender)].append(r)
        for grp in by_cat_gen.values():
            cls._assign_sequential_ranks(grp, "category_gender_rank")

        # 5. TSP Rank & Non-TSP Rank (in exact official merit order)
        tsp_recs = [r for r in records if r.area == "TSP"]
        non_tsp_recs = [r for r in records if r.area == "NON-TSP"]
        if tsp_recs:
            cls._assign_sequential_ranks(tsp_recs, "tsp_rank")
        if non_tsp_recs:
            cls._assign_sequential_ranks(non_tsp_recs, "non_tsp_rank")

        # 6. Sub-Category Rank (WD, DV, PH, EX, SPORTS)
        by_subcat: Dict[str, List[CandidateRecord]] = defaultdict(list)
        for r in records:
            if r.sub_category:
                by_subcat[r.sub_category].append(r)
        for grp in by_subcat.values():
            cls._assign_sequential_ranks(grp, "sub_category_rank")

        # 7. Official Normalized Marks Rank (STRICTLY ONLY when normalized_marks exists)
        norm_recs = [r for r in records if r.normalized_marks is not None]
        if norm_recs:
            norm_sorted = sorted(
                norm_recs,
                key=lambda r: (
                    -float(r.normalized_marks),
                    r.overall_rank or 10**9,
                    r.roll_no,
                ),
            )
            cls._assign_sequential_ranks(norm_sorted, "normalized_rank")

        # 8. Tie-Group Metadata (informational only: how many share exact marks & their rank range)
        by_score: Dict[float, List[CandidateRecord]] = defaultdict(list)
        for r in records:
            if r.ranking_score is not None:
                by_score[round(float(r.ranking_score), 4)].append(r)
        for grp in by_score.values():
            ranks_in_grp = [r.overall_rank for r in grp if r.overall_rank is not None]
            tgc = len(grp)
            tgs = min(ranks_in_grp) if ranks_in_grp else None
            tge = max(ranks_in_grp) if ranks_in_grp else None
            for r in grp:
                r.tie_group_count = tgc
                r.tie_group_start = tgs
                r.tie_group_end = tge

        # 9. Percentiles & Summary Statistics
        total = len(records)
        all_scores = [float(r.ranking_score) for r in records if r.ranking_score is not None]
        avg_marks = round(sum(all_scores) / len(all_scores), 2) if all_scores else 0.0
        top100_idx = min(99, total - 1)
        top100_marks = round(float(records[top100_idx].ranking_score or 0.0), 4) if records else 0.0

        for idx, r in enumerate(records, start=1):
            rank_for_pct = r.overall_rank if (r.overall_rank is not None and r.overall_rank <= total) else idx
            if total <= 1:
                r.percentile = 100.0
            else:
                r.percentile = round(max(0.0, min(100.0, ((total - rank_for_pct) / (total - 1)) * 100.0)), 2)

        topper = records[0]
        cat_stats: Dict[str, Dict[str, Any]] = {}
        for cat, grp in sorted(by_cat.items()):
            scores = [float(r.ranking_score) for r in grp if r.ranking_score is not None]
            cat_stats[cat] = {
                "count": len(grp),
                "max_marks": max(scores) if scores else None,
                "min_marks": min(scores) if scores else None,
                "avg_marks": round(sum(scores) / len(scores), 2) if scores else None,
            }

        gender_totals = {g: len(grp) for g, grp in sorted(by_gen.items())}
        cat_gen_totals = {f"{c}_{g}": len(grp) for (c, g), grp in sorted(by_cat_gen.items())}
        sub_cat_totals = {sc: len(grp) for sc, grp in sorted(by_subcat.items())}

        # 10-bucket Bell Curve Histogram
        histogram: List[Dict[str, Any]] = []
        if all_scores:
            min_s, max_s = min(all_scores), max(all_scores)
            span = max(1.0, max_s - min_s)
            buckets = 10
            step = span / buckets
            counts = [0] * buckets
            for s in all_scores:
                bi = min(buckets - 1, int((s - min_s) / step))
                counts[bi] += 1
            for bi in range(buckets):
                lo = round(min_s + bi * step, 1)
                hi = round(min_s + (bi + 1) * step, 1)
                histogram.append({"label": f"{lo}-{hi}", "count": counts[bi]})

        top5 = [
            {
                "roll": r.roll_no,
                "name": r.candidate_name,
                "marks": r.ranking_score,
                "cat": r.category,
                "gender": r.gender,
                "rank": r.overall_rank,
            }
            for r in records[:5]
        ]

        summary = {
            "total_candidates": total,
            "used_official_pdf_rank": use_official_pdf_rank,
            "effective_ranking_basis": effective_basis,
            "has_official_normalized_marks": has_official_normalized,
            "tsp_count": len(tsp_recs),
            "non_tsp_count": len(non_tsp_recs),
            "avg_marks": avg_marks,
            "top100_marks": top100_marks,
            "gender_totals": gender_totals,
            "cat_gen_totals": cat_gen_totals,
            "sub_cat_totals": sub_cat_totals,
            "histogram": histogram,
            "top5": top5,
            "topper": {
                "roll_no": topper.roll_no,
                "candidate_name": topper.candidate_name,
                "raw_marks": topper.raw_marks,
                "normalized_marks": topper.normalized_marks,
                "ranking_score": topper.ranking_score,
                "category": topper.category,
                "gender": topper.gender,
                "area": topper.area,
                "overall_rank": topper.overall_rank,
            },
            "category_stats": cat_stats,
        }
        return records, summary


# =============================================================================
# ATOMIC 1,000-SHARD BUILDER & STRICT JSON VALIDATOR
# =============================================================================
class ShardBuilderV241:
    """
    Builds 1,000 deterministic JSON shards + meta.json + preview.json into a staging
    directory, validates every single file, and atomically swaps into the target folder.
    """

    @staticmethod
    def build_and_validate(
        records: List[CandidateRecord],
        meta: Dict[str, Any],
        preview: Dict[str, Any],
        target_dir: str,
    ) -> Dict[str, Any]:
        target_path = Path(target_dir)
        target_path.parent.mkdir(parents=True, exist_ok=True)

        # Bucket into 1,000 shards
        shards: Dict[str, Dict[str, Dict[str, Any]]] = {f"{i:03d}": {} for i in range(SHARD_COUNT)}
        seen_rolls: set[str] = set()

        for rec in records:
            if rec.roll_no in seen_rolls:
                raise ValidationFailedError(f"Duplicate Roll Number detected before sharding: {rec.roll_no}")
            seen_rolls.add(rec.roll_no)
            key = compute_shard_key(rec.roll_no)
            shards[key][rec.roll_no] = rec.to_shard_dict()

        staging_dir = Path(tempfile.mkdtemp(prefix="rkg_shards_stage_", dir=str(target_path.parent)))
        try:
            # Write all 1,000 shard files compactly
            non_empty_shards = 0
            for key, bucket in shards.items():
                if bucket:
                    non_empty_shards += 1
                shard_file = staging_dir / f"{key}.json"
                with open(shard_file, "w", encoding="utf-8") as f:
                    json.dump(bucket, f, ensure_ascii=False, separators=(",", ":"))

            # Write meta.json and preview.json
            meta["shard_count"] = SHARD_COUNT
            meta["non_empty_shards"] = non_empty_shards
            meta["shard_key_algorithm"] = "digits_last3_else_poly31_mod1000"

            with open(staging_dir / "meta.json", "w", encoding="utf-8") as f:
                json.dump(meta, f, ensure_ascii=False, indent=2)

            with open(staging_dir / "preview.json", "w", encoding="utf-8") as f:
                json.dump(preview, f, ensure_ascii=False, indent=2)

            # Strict pre-publication verification of EVERY shard + meta.json
            verified_total = 0
            verified_rolls: set[str] = set()
            for i in range(SHARD_COUNT):
                key = f"{i:03d}"
                sf = staging_dir / f"{key}.json"
                if not sf.exists():
                    raise ValidationFailedError(f"Missing shard file: {key}.json")
                with open(sf, "r", encoding="utf-8") as f:
                    data = json.load(f)
                if not isinstance(data, dict):
                    raise ValidationFailedError(f"Shard {key}.json is not a JSON object.")
                for roll_no, rec_obj in data.items():
                    if compute_shard_key(roll_no) != key:
                        raise ValidationFailedError(f"Shard key mismatch for Roll {roll_no} inside {key}.json")
                    if roll_no in verified_rolls:
                        raise ValidationFailedError(f"Duplicate Roll {roll_no} across shards.")
                    if rec_obj.get("roll_no") != roll_no:
                        raise ValidationFailedError(f"Record roll_no mismatch for {roll_no}")
                    if rec_obj.get("overall_rank") is None or int(rec_obj["overall_rank"]) < 1:
                        raise ValidationFailedError(f"Invalid overall_rank for {roll_no}")
                    verified_rolls.add(roll_no)
                    verified_total += 1

            with open(staging_dir / "meta.json", "r", encoding="utf-8") as f:
                loaded_meta = json.load(f)

            if verified_total != len(records) or loaded_meta.get("total_candidates") != len(records):
                raise ValidationFailedError(
                    f"Candidate count mismatch: verified={verified_total}, expected={len(records)}, meta={loaded_meta.get('total_candidates')}"
                )

            # Atomic swap: preserve old directory as backup until swap succeeds
            backup_dir = None
            if target_path.exists():
                backup_dir = Path(f"{target_path}.bak_{int(time.time())}")
                shutil.move(str(target_path), str(backup_dir))
            try:
                shutil.move(str(staging_dir), str(target_path))
                if backup_dir and backup_dir.exists():
                    shutil.rmtree(backup_dir, ignore_errors=True)
            except Exception:
                # Rollback to previous LIVE directory on swap error
                if backup_dir and backup_dir.exists() and not target_path.exists():
                    shutil.move(str(backup_dir), str(target_path))
                raise

            return {
                "target_dir": str(target_path),
                "total_shards": SHARD_COUNT,
                "non_empty_shards": non_empty_shards,
                "verified_candidates": verified_total,
            }
        finally:
            if staging_dir.exists():
                shutil.rmtree(staging_dir, ignore_errors=True)


# =============================================================================
# SECURE CALLBACK CLIENT & COMMIT-PINNED CDN VERIFIER
# =============================================================================
class CallbackClientV241:
    """Sends authenticated status updates to Google Apps Script without ever logging secrets."""

    def __init__(self, callback_url: str, callback_secret: str, timeout: int = 25):
        self.callback_url = str(callback_url or "").strip()
        self.callback_secret = str(callback_secret or "").strip()
        self.timeout = timeout

    def send(self, payload: Dict[str, Any], max_retries: int = 3) -> Dict[str, Any]:
        if not self.callback_url:
            LOGGER.info("Callback URL not configured; skipping status callback (%s).", payload.get("status"))
            return {"skipped": True}

        body = dict(payload)
        body["action"] = "githubRankBuildCallback"
        body["callbackSecret"] = self.callback_secret
        body["timestamp"] = utc_now_iso()

        last_err = ""
        for attempt in range(1, max_retries + 1):
            try:
                resp = requests.post(
                    self.callback_url,
                    json=body,
                    timeout=self.timeout,
                    headers={"Content-Type": "application/json"},
                    allow_redirects=True,
                )
                if resp.status_code in (401, 403):
                    raise CallbackAuthError(f"Callback authentication failed (HTTP {resp.status_code}).")
                if resp.status_code >= 400:
                    last_err = f"HTTP {resp.status_code}"
                else:
                    try:
                        data = resp.json()
                    except Exception:
                        data = {"raw": resp.text[:300]}
                    if isinstance(data, dict) and data.get("status") == "error":
                        msg = str(data.get("message", ""))
                        if "secret" in msg.lower() or "unauthorized" in msg.lower() or "auth" in msg.lower():
                            raise CallbackAuthError(msg)
                        last_err = msg
                    else:
                        return data
            except CallbackAuthError:
                raise
            except Exception as exc:
                last_err = str(exc)

            if attempt < max_retries:
                time.sleep(1.5 * attempt)

        LOGGER.warning("Callback delivery failed after %d attempts (%s): %s", max_retries, payload.get("status"), last_err)
        return {"success": False, "error": last_err}


def verify_cdn_publication(
    cdn_base_url: str,
    expected_total: int,
    expected_job_id: str,
    sample_rolls: Sequence[str],
    retries: int = 6,
    delay_sec: float = 5.0,
) -> Dict[str, Any]:
    """
    Verifies commit-pinned jsDelivr CDN files (meta.json + sample shards) before activating LIVE.
    """
    base = str(cdn_base_url or "").strip().rstrip("/")
    if not base:
        raise CDNVerificationError("CDN base URL is empty.")

    meta_url = f"{base}/meta.json"
    last_error = ""
    meta_data: Optional[Dict[str, Any]] = None

    for attempt in range(1, retries + 1):
        try:
            r = requests.get(meta_url, timeout=20)
            if r.status_code == 200:
                meta_data = r.json()
                if meta_data.get("total_candidates") == expected_total:
                    if not expected_job_id or meta_data.get("job_id") == expected_job_id:
                        break
                    last_error = f"Job ID mismatch on CDN meta.json: {meta_data.get('job_id')} != {expected_job_id}"
                else:
                    last_error = f"Candidate count mismatch on CDN meta.json: {meta_data.get('total_candidates')} != {expected_total}"
            else:
                last_error = f"meta.json returned HTTP {r.status_code}"
        except Exception as exc:
            last_error = f"meta.json fetch error: {exc}"
        if attempt < retries:
            time.sleep(delay_sec)
    else:
        raise CDNVerificationError(f"CDN verification failed for {meta_url}: {last_error}")

    # Verify sample shards
    verified_samples = 0
    for roll in list(sample_rolls)[:5]:
        shard_key = compute_shard_key(roll)
        shard_url = f"{base}/{shard_key}.json"
        r = requests.get(shard_url, timeout=20)
        if r.status_code != 200:
            raise CDNVerificationError(f"Sample shard {shard_key}.json returned HTTP {r.status_code}")
        shard_json = r.json()
        if roll not in shard_json:
            raise CDNVerificationError(f"Sample Roll {roll} missing from CDN shard {shard_key}.json")
        verified_samples += 1

    return {
        "verified": True,
        "meta_url": meta_url,
        "verified_samples": verified_samples,
        "total_candidates": expected_total,
    }


# =============================================================================
# FULL PIPELINE ORCHESTRATOR
# =============================================================================
def run_pipeline(config: BuildConfig) -> Dict[str, Any]:
    t_start = time.perf_counter()
    cb = CallbackClientV241(config.callback_url, config.callback_secret)

    def report_status(status: str, extra: Optional[Dict[str, Any]] = None) -> None:
        payload: Dict[str, Any] = {
            "jobId": config.job_id,
            "rankListId": config.rank_list_id,
            "examName": config.exam_name,
            "folderName": config.folder_name,
            "status": status,
            "builderVersion": VERSION,
        }
        if extra:
            payload.update(extra)
        cb.send(payload)

    pdf_local_path = config.pdf_path
    tmp_pdf_dir: Optional[str] = None

    try:
        # 1. DOWNLOADING
        if not pdf_local_path:
            if not config.drive_pdf_url:
                raise DriveDownloadError("Neither --pdf-path nor --drive-pdf-url was provided.")
            report_status("DOWNLOADING", {"progress": 10, "message": "Downloading PDF from Google Drive..."})
            tmp_pdf_dir = tempfile.mkdtemp(prefix="rkg_pdf_")
            pdf_local_path = os.path.join(tmp_pdf_dir, f"{config.folder_name}.pdf")
            download_drive_pdf(config.drive_pdf_url, pdf_local_path)
        else:
            validate_pdf_file(pdf_local_path)

        # 2. EXTRACTING & FORMAT ANALYSIS
        report_status("EXTRACTING", {"progress": 25, "message": "Analyzing PDF structure and extracting candidates..."})
        extractor = PDFExtractorV241(config)
        analysis = extractor.analyze_pdf(pdf_local_path)
        LOGGER.info(
            "PDF Analyzed: type=%s pages=%d (native=%d, scanned=%d) structure=%s headers=%s",
            analysis.pdf_type,
            analysis.total_pages,
            analysis.native_pages,
            analysis.scanned_pages,
            analysis.table_structure,
            analysis.detected_headers,
        )

        records, duplicates, invalid_rows, page_stats = extractor.extract_all(pdf_local_path, analysis)

        # 3. VALIDATING
        report_status("VALIDATING", {"progress": 55, "message": f"Validating {len(records)} extracted records..."})
        if not records:
            raise ValidationFailedError(
                f"No valid candidate records extracted from {analysis.total_pages} pages "
                f"(invalid rows: {len(invalid_rows)})."
            )

        # Compute quality & OCR confidence metrics
        avg_record_conf = round(sum(r.confidence_score for r in records) / len(records), 4)
        ocr_page_confs = [ps.ocr_confidence for ps in page_stats if ps.ocr_confidence is not None]
        avg_ocr_conf = round(sum(ocr_page_confs) / len(ocr_page_confs), 2) if ocr_page_confs else None
        total_attempted = len(records) + len(invalid_rows)
        valid_ratio = round(len(records) / max(1, total_attempted), 4)
        build_confidence = round(min(1.0, avg_record_conf * (0.7 + 0.3 * valid_ratio)), 4)

        # 4. RANKING
        ranked_records, rank_summary = RankingEngineV241.compute_rankings(records, config.ranking_policy)

        # Prepare preview & metadata
        preview_payload = {
            "job_id": config.job_id,
            "exam_name": config.exam_name,
            "pdf_type": analysis.pdf_type,
            "total_pages": analysis.total_pages,
            "detected_headers": analysis.detected_headers,
            "possible_columns": analysis.possible_columns,
            "table_structure": analysis.table_structure,
            "build_confidence": build_confidence,
            "avg_ocr_confidence": avg_ocr_conf,
            "total_valid_candidates": len(ranked_records),
            "duplicate_count": len(duplicates),
            "invalid_count": len(invalid_rows),
            "sample_candidates": [r.to_shard_dict() for r in ranked_records[: config.preview_limit]],
            "sample_duplicates": duplicates[:20],
            "sample_invalid": invalid_rows[:20],
            "page_stats": [dataclasses.asdict(ps) for ps in page_stats],
        }

        requires_approval = (build_confidence < config.auto_publish_threshold) and (not config.force_publish)

        elapsed_sec = round(time.perf_counter() - t_start, 3)
        meta_payload = {
            "version": VERSION,
            "job_id": config.job_id,
            "rank_list_id": config.rank_list_id,
            "exam_name": config.exam_name,
            "folder_name": config.folder_name,
            "generated_at": utc_now_iso(),
            "build_duration_sec": elapsed_sec,
            "pdf_type": analysis.pdf_type,
            "total_pages": analysis.total_pages,
            "native_pages": analysis.native_pages,
            "scanned_pages": analysis.scanned_pages,
            "table_structure": analysis.table_structure,
            "detected_headers": analysis.detected_headers,
            "build_confidence": build_confidence,
            "avg_ocr_confidence": avg_ocr_conf,
            "duplicate_count": len(duplicates),
            "invalid_count": len(invalid_rows),
            "ranking_policy": config.ranking_policy,
            **rank_summary,
        }

        target_dir = os.path.join(config.output_root, config.folder_name)

        # If low-confidence & not force_publish -> write preview ONLY (do not publish LIVE shards)
        if requires_approval:
            Path(target_dir).mkdir(parents=True, exist_ok=True)
            preview_path = Path(target_dir) / "preview.json"
            with open(preview_path, "w", encoding="utf-8") as f:
                json.dump(preview_payload, f, ensure_ascii=False, indent=2)

            report_status(
                "AWAITING_APPROVAL",
                {
                    "progress": 80,
                    "totalCandidates": len(ranked_records),
                    "buildConfidence": build_confidence,
                    "avgOcrConfidence": avg_ocr_conf,
                    "duplicateCount": len(duplicates),
                    "invalidCount": len(invalid_rows),
                    "pdfType": analysis.pdf_type,
                    "totalPages": analysis.total_pages,
                    "preview": preview_payload,
                    "message": (
                        f"Build confidence ({build_confidence:.2%}) is below auto-publish threshold "
                        f"({config.auto_publish_threshold:.2%}). Admin review & approval required."
                    ),
                },
            )
            return {
                "status": "AWAITING_APPROVAL",
                "job_id": config.job_id,
                "folder_name": config.folder_name,
                "target_dir": target_dir,
                "build_confidence": build_confidence,
                "meta": meta_payload,
                "preview": preview_payload,
            }

        # 5. BUILDING 1,000 SHARDS (ATOMIC & VALIDATED)
        report_status("BUILDING", {"progress": 75, "message": "Building and validating 1,000 JSON shards..."})
        shard_report = ShardBuilderV241.build_and_validate(ranked_records, meta_payload, preview_payload, target_dir)

        sample_rolls = [r.roll_no for r in ranked_records[:5]]
        result = {
            "status": "BUILT",
            "job_id": config.job_id,
            "rank_list_id": config.rank_list_id,
            "exam_name": config.exam_name,
            "folder_name": config.folder_name,
            "target_dir": target_dir,
            "total_candidates": len(ranked_records),
            "build_confidence": build_confidence,
            "avg_ocr_confidence": avg_ocr_conf,
            "duplicate_count": len(duplicates),
            "invalid_count": len(invalid_rows),
            "sample_rolls": sample_rolls,
            "shard_report": shard_report,
            "meta": meta_payload,
            "preview": preview_payload,
        }

        report_status(
            "PUBLISHING",
            {
                "progress": 88,
                "totalCandidates": len(ranked_records),
                "buildConfidence": build_confidence,
                "avgOcrConfidence": avg_ocr_conf,
                "duplicateCount": len(duplicates),
                "invalidCount": len(invalid_rows),
                "pdfType": analysis.pdf_type,
                "totalPages": analysis.total_pages,
                "message": "Shards validated. Publishing to GitHub & verifying CDN...",
            },
        )
        return result

    except ColumnMappingRequiredError as exc:
        report_status(
            "AWAITING_APPROVAL",
            {
                "progress": 40,
                "errorCode": exc.code,
                "errorMessage": str(exc),
                "detectedHeaders": exc.detected_headers,
                "sampleRows": exc.sample_rows,
                "message": str(exc),
            },
        )
        raise
    except Exception as exc:
        err_code = getattr(exc, "code", "UNEXPECTED_ERROR")
        report_status(
            "FAILED",
            {
                "progress": 0,
                "errorCode": err_code,
                "errorMessage": str(exc),
                "message": f"Build failed ({err_code}): {exc}",
            },
        )
        raise
    finally:
        if tmp_pdf_dir and os.path.exists(tmp_pdf_dir):
            shutil.rmtree(tmp_pdf_dir, ignore_errors=True)


# =============================================================================
# CLI ENTRYPOINT (COMPATIBLE WITH GITHUB ACTIONS V241 & LOCAL TESTING)
# =============================================================================
def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Rajasthan GK Guru V241 Ultra Apex Rank Shard Builder")
    p.add_argument("--exam-name", default=os.environ.get("EXAM_NAME", ""))
    p.add_argument("--job-id", default=os.environ.get("JOB_ID", ""))
    p.add_argument("--rank-list-id", default=os.environ.get("RANK_LIST_ID", ""))
    p.add_argument("--drive-pdf-url", default=os.environ.get("DRIVE_PDF_URL", ""))
    p.add_argument("--pdf-path", default=os.environ.get("PDF_PATH", ""))
    p.add_argument("--folder-name", default=os.environ.get("FOLDER_NAME", ""))
    p.add_argument("--output-root", default=os.environ.get("OUTPUT_ROOT", "ranks"))
    p.add_argument("--max-marks", default=os.environ.get("MAX_MARKS", ""))
    p.add_argument("--min-marks", type=float, default=float(os.environ.get("MIN_MARKS", "-50.0")))
    p.add_argument("--ranking-policy", default=os.environ.get("RANKING_POLICY", "AUTO"))
    p.add_argument("--column-mapping-json", default=os.environ.get("COLUMN_MAPPING_JSON", ""))
    p.add_argument("--manual-corrections-json", default=os.environ.get("MANUAL_CORRECTIONS_JSON", ""))
    p.add_argument("--auto-publish-threshold", type=float, default=float(os.environ.get("AUTO_PUBLISH_THRESHOLD", "0.85")))
    p.add_argument("--force-publish", action="store_true", default=os.environ.get("FORCE_PUBLISH", "").lower() == "true")
    p.add_argument("--callback-url", default=os.environ.get("CALLBACK_URL", ""))
    p.add_argument("--callback-secret", default=os.environ.get("CALLBACK_SECRET", ""))
    p.add_argument("--result-json-out", default=os.environ.get("RESULT_JSON_OUT", "build_result.json"))
    p.add_argument("--verify-cdn-url", default="", help="Optional mode: verify published CDN URL and send COMPLETED callback.")
    p.add_argument("--commit-sha", default=os.environ.get("GITHUB_SHA", ""))
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)

    # Mode 2: Post-push CDN verification & final COMPLETED callback
    if args.verify_cdn_url:
        result_file = Path(args.result_json_out)
        if not result_file.exists():
            LOGGER.error("build_result.json not found for CDN verification.")
            return 2
        res_data = json.loads(result_file.read_text(encoding="utf-8"))
        cb = CallbackClientV241(args.callback_url, args.callback_secret)
        try:
            ver = verify_cdn_publication(
                cdn_base_url=args.verify_cdn_url,
                expected_total=int(res_data["total_candidates"]),
                expected_job_id=str(res_data["job_id"]),
                sample_rolls=res_data.get("sample_rolls", []),
            )
            cb.send({
                "jobId": res_data["job_id"],
                "rankListId": res_data.get("rank_list_id", ""),
                "examName": res_data["exam_name"],
                "folderName": res_data["folder_name"],
                "status": "COMPLETED",
                "progress": 100,
                "totalCandidates": res_data["total_candidates"],
                "cdnBaseUrl": args.verify_cdn_url.rstrip("/"),
                "commitSha": args.commit_sha,
                "buildConfidence": res_data.get("build_confidence", 1.0),
                "avgOcrConfidence": res_data.get("avg_ocr_confidence"),
                "duplicateCount": res_data.get("duplicate_count", 0),
                "invalidCount": res_data.get("invalid_count", 0),
                "meta": res_data.get("meta", {}),
                "preview": res_data.get("preview", {}),
                "cdnVerification": ver,
                "message": f"LIVE activated after CDN verification ({res_data['total_candidates']} candidates).",
            })
            LOGGER.info("CDN verified and COMPLETED callback sent successfully.")
            return 0
        except Exception as exc:
            LOGGER.error("CDN verification failed: %s", exc)
            cb.send({
                "jobId": res_data.get("job_id", args.job_id),
                "rankListId": res_data.get("rank_list_id", args.rank_list_id),
                "examName": res_data.get("exam_name", args.exam_name),
                "folderName": res_data.get("folder_name", args.folder_name),
                "status": "FAILED",
                "errorCode": getattr(exc, "code", "CDN_VERIFICATION_ERROR"),
                "errorMessage": str(exc),
                "message": f"CDN verification failed; previous LIVE rank list preserved. {exc}",
            })
            return 1

    # Mode 1: Main PDF extraction & shard build
    if not args.exam_name:
        LOGGER.error("--exam-name (or EXAM_NAME env var) is required.")
        return 2

    max_marks = None
    if str(args.max_marks).strip():
        try:
            max_marks = float(args.max_marks)
        except ValueError:
            LOGGER.warning("Ignoring invalid max_marks value: %s", args.max_marks)

    col_map = None
    if str(args.column_mapping_json).strip():
        col_map = json.loads(args.column_mapping_json)

    manual_corr = None
    if str(args.manual_corrections_json).strip():
        manual_corr = json.loads(args.manual_corrections_json)

    cfg = BuildConfig(
        exam_name=args.exam_name,
        job_id=args.job_id,
        rank_list_id=args.rank_list_id,
        drive_pdf_url=args.drive_pdf_url,
        pdf_path=args.pdf_path,
        folder_name=args.folder_name,
        output_root=args.output_root,
        max_marks=max_marks,
        min_marks=args.min_marks,
        ranking_policy=args.ranking_policy,
        column_mapping=col_map,
        manual_corrections=manual_corr,
        auto_publish_threshold=args.auto_publish_threshold,
        force_publish=args.force_publish,
        callback_url=args.callback_url,
        callback_secret=args.callback_secret,
    )

    try:
        result = run_pipeline(cfg)
        Path(args.result_json_out).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        # Write GitHub Actions outputs if running in Actions
        gh_out = os.environ.get("GITHUB_OUTPUT")
        if gh_out:
            with open(gh_out, "a", encoding="utf-8") as f:
                f.write(f"build_status={result['status']}\n")
                f.write(f"folder_name={result['folder_name']}\n")
                f.write(f"total_candidates={result.get('total_candidates', 0)}\n")
        LOGGER.info("Pipeline finished with status=%s candidates=%s", result["status"], result.get("total_candidates", 0))
        return 0
    except ColumnMappingRequiredError as exc:
        LOGGER.warning("Column mapping required: %s", exc)
        Path(args.result_json_out).write_text(
            json.dumps({"status": "AWAITING_APPROVAL", "error_code": exc.code, "message": str(exc)}, indent=2),
            encoding="utf-8",
        )
        gh_out = os.environ.get("GITHUB_OUTPUT")
        if gh_out:
            with open(gh_out, "a", encoding="utf-8") as f:
                f.write("build_status=AWAITING_APPROVAL\n")
        return 0
    except Exception as exc:
        LOGGER.error("Pipeline failed: %s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
