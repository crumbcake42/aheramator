from typing import Optional

import cv2
from cv2.typing import MatLike
import numpy as np

from ..settings import SectioningDebugConfig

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
) -> list[MatLike]:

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

    sections: list[MatLike] = []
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
                    str(debug.get_path(f"page_{page_idx}_sec_{i}.png")), section_crop
                )

    if debug.enabled and debug_viz is not None:
        cv2.imwrite(
            str(debug.get_path(f"page_{page_idx}_cuts_overview.png")), debug_viz
        )

    return sections
