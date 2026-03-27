from pathlib import Path
import pandas as pd

from .settings import get_settings
from .imaging.deskew import deskew_image
from .imaging.sectioning import split_table_sections
from .imaging.pil_to_cv2 import pil_to_cv2

from .utils.pdf_pages_generator import pdf_pages_generator
from .utils.docling import get_document_converter, convert_cv2_to_docling_result

from .validation.knowledge import AHERAKnowledgeBase
from .validation.validator import TableValidator
from .validation.terminal import TerminalInterface

FILES_ROOT = Path(".")


def run_pipeline(pdf_path: str) -> list:
    cfg = get_settings()

    # Initialize the Knowledge Base and Validator
    kb = AHERAKnowledgeBase(filepath=cfg.paths.knowledge_base)
    validator = TableValidator(kb_manager=kb)
    ui = TerminalInterface(validator=validator)

    converter = get_document_converter()
    all_results = []

    pages = pdf_pages_generator(pdf_path)

    for p_idx, page in enumerate(pages):
        raw_img = pil_to_cv2(page)
        deskewed = deskew_image(raw_img)
        sections = split_table_sections(deskewed)

        for s_idx, section in enumerate(sections):
            try:
                result = convert_cv2_to_docling_result(section, converter, p_idx)

                for t_idx, table in enumerate(result.document.tables):
                    suffix = ".".join(str(n + 1) for n in [p_idx, s_idx, t_idx])
                    print(f"\n--- Processing Table {suffix} ---")

                    # 1. Export Docling table to DataFrame
                    df_raw = table.export_to_dataframe(doc=result.document)

                    # 2. Interactive Correction Loop
                    cleaned_rows: list[list] = []
                    for r_idx, (_, row) in enumerate(df_raw.iterrows()):
                        row_list = list(row)

                        # Analyze for shifts, smushes, or unknown codes
                        status, meta = validator.analyze_row(row_list)

                        if status == "VALID":
                            cleaned_rows.append(row_list)
                        else:
                            # Prompt user via terminal
                            fixed_row = ui.prompt_for_fix(row_list, status, meta, r_idx)
                            if fixed_row:  # Filter out skipped rows
                                cleaned_rows.append(fixed_row)

                    # 3. Reconstruct Cleaned DataFrame
                    if cleaned_rows:
                        df_cleaned = pd.DataFrame(
                            cleaned_rows, columns=validator.expected_cols
                        )

                        # Save Cleaned CSV
                        output_csv = (
                            FILES_ROOT / f"extracted/table_{suffix}_CLEANED.csv"
                        )
                        output_csv.parent.mkdir(parents=True, exist_ok=True)
                        df_cleaned.to_csv(output_csv, index=False)

                        # Save to Master Record (using the pathlib-enabled save_to_master)
                        ui.save_to_master(df_cleaned, cfg.paths.master_output)

                    # Optional: Still save the markdown for visual audit
                    with open(
                        FILES_ROOT / f"extracted/table_{suffix}.md", "wb"
                    ) as dest:
                        md_content = table.export_to_markdown(doc=result.document)
                        dest.write(md_content.encode("utf-8", errors="replace"))

            except Exception as e:
                print(f"Error at Page {p_idx}, Section {s_idx}: {e}")

    return all_results
