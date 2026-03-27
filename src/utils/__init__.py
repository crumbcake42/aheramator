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
POPPLER_PATH = (
    "L:/SCAN/120/WPy64-31180/scripts/athenica/aheramator/poppler-25.12.0/Library/bin"
)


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


def convert_cv2_to_docling_result(
    cv_img: MatLike, converter: DocumentConverter, page_index: int
) -> ConversionResult:
    padded_img = cv2.copyMakeBorder(
        cv_img, 40, 40, 40, 40, cv2.BORDER_CONSTANT, value=[255, 255, 255]
    )
    success, buffer = cv2.imencode(".png", padded_img)
    if not success:
        raise ValueError(f"Failed to encode page {page_index} to PNG.")

    image_stream = io.BytesIO(buffer.tobytes())
    doc_stream = DocumentStream(name=f"page_{page_index}.png", stream=image_stream)
    return converter.convert(doc_stream)


# --- Get configured document converter ---
def get_document_converter():
    # 1. Configure the pipeline for high-density tables
    pipeline_options = PdfPipelineOptions(
        # Ensure table logic is active
        do_table_structure=True,
        table_structure_options=TableStructureOptions(
            # Better for multi-line cells
            do_cell_matching=True,
            # Set to ACCURATE mode instead of default FAST
            mode=TableFormerMode.ACCURATE,
        ),
    )

    return DocumentConverter(
        format_options={
            InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options)
        }
    )


# def split_table_sections(
#     img: MatLike, debug: Optional[DebugConfig] = None, page_idx: int = 0
# ) -> List[MatLike]:
#     gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
#     _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

#     # 1. STRENGTHEN THE FILTER:
#     # Increase kernel width to 1/4 or 1/3 of the page to ignore short row lines
#     # Based on your image, 1/4 (width_div=4) is a good starting point.
#     width_div = 4
#     horizontal_kernel = cv2.getStructuringElement(
#         cv2.MORPH_RECT, (img.shape[1] // width_div, 1)
#     )

#     # 2. MORPHOLOGICAL "CLEANUP"
#     # Opening removes the text/short lines; Dilate makes the remaining lines 'thick'
#     # so they are easier to detect as single units.
#     detect_horizontal = cv2.morphologyEx(
#         binary, cv2.MORPH_OPEN, horizontal_kernel, iterations=2
#     )
#     detect_horizontal = cv2.dilate(
#         detect_horizontal, np.ones((3, 3), np.uint8), iterations=1
#     )

#     cnts = cv2.findContours(
#         detect_horizontal, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
#     )
#     cnts = cnts[0] if len(cnts) == 2 else cnts[1]

#     # 3. FILTER BY Y-COORDINATE PROXIMITY
#     # If two lines are within 100px of each other, they aren't separate "Spaces"
#     raw_y_coords = sorted([cv2.boundingRect(c)[1] for c in cnts])

#     filtered_y = []
#     if raw_y_coords:
#         filtered_y.append(raw_y_coords[0])
#         for y in raw_y_coords[1:]:
#             if y - filtered_y[-1] > 150:  # Minimum 150px height for a 'Space'
#                 filtered_y.append(y)

#     y_coords = [0] + filtered_y + [img.shape[0]]

#     sections: List[MatLike] = []
#     debug_viz = img.copy() if (debug and debug.enabled) else None

#     for i in range(len(y_coords) - 1):
#         y_start, y_end = y_coords[i], y_coords[i + 1]

#         # Final safety check on height
#         if (y_end - y_start) > 100:
#             section_crop = img[y_start:y_end, :]
#             sections.append(section_crop)

#             if debug and debug.enabled and debug_viz is not None:
#                 cv2.line(
#                     debug_viz, (0, y_start), (img.shape[1], y_start), (0, 0, 255), 5
#                 )
#                 cv2.imwrite(
#                     debug.get_path(f"page_{page_idx}_sec_{i}.png"), section_crop
#                 )

#     if debug and debug.enabled and debug_viz is not None:
#         cv2.imwrite(debug.get_path(f"page_{page_idx}_cuts_overview.png"), debug_viz)

#     return sections


def split_table_sections(
    img: MatLike, debug: Optional[SectioningDebugConfig] = None, page_idx: int = 0
) -> List[MatLike]:

    debug = debug or SectioningDebugConfig()

    # 1. PREPARATION
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Use a lighter adaptive threshold to preserve the faint 1-pixel lines
    # that standard Otsu might 'wash out'
    binary = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 15, 8
    )

    # 2. SENSITIVE KERNEL
    # We reduce the width requirement. Many of these divider lines
    # are slightly broken or faint at the edges.
    # width_div = 6 or 8 (approx 15-20% of page width) is safer for these scans.
    width_div = 8
    horizontal_kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT, (img.shape[1] // width_div, 1)
    )

    # Detect lines
    detect_horizontal = cv2.morphologyEx(
        binary, cv2.MORPH_OPEN, horizontal_kernel, iterations=1
    )

    # 3. THICKEN FOR CONTINUITY
    # Use a horizontal dilation to 'bridge' the gaps in faint/scanned lines
    detect_horizontal = cv2.dilate(
        detect_horizontal, np.ones((1, 10), np.uint8), iterations=2
    )

    cnts = cv2.findContours(
        detect_horizontal, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    cnts = cnts[0] if len(cnts) == 2 else cnts[1]

    # 4. REFINED Y-COORDINATE FILTERING
    # We sort them and remove duplicates/noise
    raw_y_coords = sorted([cv2.boundingRect(c)[1] for c in cnts])

    filtered_y = []
    if raw_y_coords:
        # Add a line only if it's at least 80px away from the previous one.
        # This is tight enough to catch 2001 vs 2001A, but loose enough to skip
        # double lines or smashed row borders.
        filtered_y.append(raw_y_coords[0])
        for y in raw_y_coords[1:]:
            if y - filtered_y[-1] > 80:
                filtered_y.append(y)

    # Wrap the page
    y_coords = [0] + filtered_y + [img.shape[0]]

    sections: List[MatLike] = []
    debug_viz = img.copy() if (debug.enabled) else None

    for i in range(len(y_coords) - 1):
        y_start, y_end = y_coords[i], y_coords[i + 1]

        # Lowered height threshold to 80px to accommodate smaller 'Space' entries
        if (y_end - y_start) > 80:
            section_crop = img[y_start:y_end, :]
            sections.append(section_crop)

            if debug.enabled and debug.preview_sections and debug_viz is not None:
                # Use a thinner line for debug so we can see exactly where it sits
                cv2.line(
                    debug_viz, (0, y_start), (img.shape[1], y_start), (0, 0, 255), 2
                )
                cv2.imwrite(
                    debug.get_path(f"page_{page_idx}_sec_{i}.png"), section_crop
                )

    if debug.enabled and debug_viz is not None:
        cv2.imwrite(debug.get_path(f"page_{page_idx}_cuts_overview.png"), debug_viz)

    return sections


def parse_tables_from_pdf(
    pdf_path: str,
    debug_deskew: Optional[DeskewDebugConfig] = None,
    debug_sectioning: Optional[SectioningDebugConfig] = None,
) -> List[ConversionResult]:

    converter = get_document_converter()
    pages = get_pdf_pages_generator(pdf_path)
    all_results: List[ConversionResult] = []

    for p_idx, page in enumerate(pages):
        raw_img = pdf_page_to_cv2(page)
        deskewed_full = deskew_image(raw_img, debug=debug_deskew, page_idx=p_idx)
        sections = split_table_sections(
            deskewed_full, debug=debug_sectioning, page_idx=p_idx
        )

        for s_idx, section in enumerate(sections):
            try:
                result = convert_cv2_to_docling_result(section, converter, p_idx)
                # all_results.append(result)
                for i, table in enumerate(result.document.tables):
                    print(f"\n--- Table {i+1} Found ---")
                    # Convert the table to a standard Pandas DataFrame
                    df = table.export_to_dataframe(doc=result.document)
                    # Save markdown for reference
                    suffix = ".".join(str(n + 1) for n in [p_idx, s_idx, i])
                    with open(FILES_ROOT / f"extracted/table_{suffix}.md", "w") as dest:
                        dest.write(
                            str(
                                table.export_to_markdown(doc=result.document).encode(
                                    errors="replace"
                                )
                            )
                        )

                    # df.apply(lambda col: col.apply(universal_clean_cell))

                    # Save to CSV for easy use in Excel
                    df.to_csv(FILES_ROOT / f"extracted/table_{suffix}.csv", index=False)
            except Exception as e:
                print(f"Error at Page {p_idx}, Section {s_idx}: {e}")

    return all_results


def get_debug_path(folder: str) -> str:
    return f"debug/{folder}/{datetime.datetime.today().timestamp()}"


pdfs = ["pages 2-6.pdf"]
parse_tables_from_pdf(
    str(FILES_ROOT / pdfs[0]),
    debug_deskew=DeskewDebugConfig(
        enabled=True,
        base_dir=str(FILES_ROOT / get_debug_path("deskew")),
    ),
    debug_sectioning=SectioningDebugConfig(
        enabled=True,
        base_dir=str(FILES_ROOT / get_debug_path("sectioning")),
    ),
)
