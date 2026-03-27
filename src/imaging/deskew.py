import io
import os
from dataclasses import dataclass
import datetime
from typing import List, Generator, Optional
from pathlib import Path
import cv2
from cv2.typing import MatLike
import numpy as np
import pdf2image
from PIL import Image
from docling_core.types.io import DocumentStream
from docling.datamodel.document import ConversionResult
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions, TableFormerMode
from docling.document_converter import DocumentConverter, PdfFormatOption
from docling.datamodel.pipeline_options import TableStructureOptions


# --- MAIN ENTRY POINT ---

FILES_ROOT = Path("C:/Users/msilberstein/Documents/aheramator")
POPPLER_PATH = "L:/SCAN/120/WPy64-31180/scripts/athenica/aheramator/lib/poppler-25.12.0/Library/bin"


@dataclass(frozen=True)
class DebugConfig:
    """
    Configuration for debugging specific steps of the pipeline.
    """

    enabled: bool = False
    base_dir: str = "debug"

    def get_path(self, filename: str) -> str:
        if not os.path.exists(self.base_dir):
            os.makedirs(self.base_dir, exist_ok=True)
        return os.path.join(self.base_dir, filename)


@dataclass(frozen=True)
class DeskewDebugConfig(DebugConfig):
    pass


@dataclass(frozen=True)
class SectioningDebugConfig(DebugConfig):
    preview_sections: bool = False


# --- HELPER FUNCTIONS ---
def get_pdf_pages_generator(
    pdf_path: str, dpi: int = 300
) -> Generator[Image.Image, None, None]:
    info = pdf2image.pdfinfo_from_path(pdf_path, poppler_path=POPPLER_PATH)
    total_pages = info["Pages"]
    for i in range(1, total_pages + 1):
        page_list = pdf2image.convert_from_path(
            pdf_path, dpi=dpi, first_page=i, last_page=i, poppler_path=POPPLER_PATH
        )
        if page_list:
            yield page_list[0]


def pdf_page_to_cv2(page: Image.Image) -> MatLike:
    return cv2.cvtColor(np.array(page), cv2.COLOR_RGB2BGR)


def preprocess_img(img: MatLike) -> MatLike:
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    denoised = cv2.bilateralFilter(gray, 9, 75, 75)
    binary = cv2.adaptiveThreshold(
        denoised, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 11, 2
    )
    kernel = np.ones((2, 2), np.uint8)
    return cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)


# --- CORE PIPELINE FUNCTIONS ---
def get_deskew_angle_constrained(
    cv_img: MatLike, debug: Optional[DeskewDebugConfig] = None, page_idx: int = 0
) -> float:
    """
    Forces OpenCV to see the document as vertical by erasing vertical structures
    and only calculating the angle based on long horizontal 'ink' trails.
    """
    gray = cv2.cvtColor(cv_img, cv2.COLOR_BGR2GRAY)

    # 1. Binarize (Text = White, Background = Black)
    thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]

    # 2. THE CONSTRAINT: Use a wide, flat 'comb' (150px wide)
    horizontal_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (150, 1))

    # Remove vertical noise and join horizontal dashes
    detected_lines = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, horizontal_kernel)
    detected_lines = cv2.morphologyEx(
        detected_lines, cv2.MORPH_CLOSE, horizontal_kernel
    )

    # Debug: Save the mask showing what OpenCV is using for the calculation
    if debug and debug.enabled:
        mask_filename = f"page_{page_idx}_deskew_mask.png"
        cv2.imwrite(debug.get_path(mask_filename), detected_lines)

    # 3. Calculate angle based on isolated horizontal bars
    coords = np.column_stack(np.where(detected_lines > 0))

    if len(coords) < 10:
        return 0.0

    rect = cv2.minAreaRect(coords)
    angle = rect[-1]

    # Standardize angle logic for rotation
    if angle < -45:
        angle = 90 + angle
    elif angle > 45:
        angle = -90 + angle
    else:
        angle = -angle

    return float(angle)


def deskew_image(
    color_img: MatLike, debug: Optional[DeskewDebugConfig] = None, page_idx: int = 0
) -> MatLike:
    """
    Applies the constrained deskewing logic and rotates the original color image.
    """
    # We calculate the angle using the constrained horizontal logic
    angle = get_deskew_angle_constrained(color_img, debug=debug, page_idx=page_idx)

    if abs(angle) < 0.01:  # Avoid rotating if it's already basically straight
        return color_img

    (h, w) = color_img.shape[:2]
    center = (w // 2, h // 2)
    M = cv2.getRotationMatrix2D(center, -angle, 1.0)

    # Apply rotation to the original high-quality BGR image
    rotated = cv2.warpAffine(
        color_img, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
    )

    if debug and debug.enabled:
        cv2.imwrite(debug.get_path(f"page_{page_idx}_deskew_final.png"), rotated)

    return rotated
