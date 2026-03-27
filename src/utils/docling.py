import io
import cv2
from cv2.typing import MatLike
from docling_core.types.io import DocumentStream
from docling.datamodel.document import ConversionResult
from docling.document_converter import DocumentConverter, PdfFormatOption

from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions, TableFormerMode
from docling.datamodel.pipeline_options import TableStructureOptions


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
