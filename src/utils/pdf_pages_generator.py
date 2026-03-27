from PIL import Image
from typing import Generator
import pdf2image


from ..settings import get_settings


def pdf_pages_generator(
    pdf_path: str, dpi: int = 300
) -> Generator[Image.Image, None, None]:
    """
    Yields PIL images one by one to prevent OOM errors on large PDFs.
    """
    cfg = get_settings()
    POPPLER_PATH = str(cfg.paths.poppler_path)

    info = pdf2image.pdfinfo_from_path(pdf_path, poppler_path=POPPLER_PATH)
    total_pages = info["Pages"]

    for i in range(1, total_pages + 1):
        # Convert only the specific page we need
        page_list = pdf2image.convert_from_path(
            pdf_path, dpi=dpi, first_page=i, last_page=i, poppler_path=POPPLER_PATH
        )
        if page_list:
            yield page_list[0]
