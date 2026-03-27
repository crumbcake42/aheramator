import argparse
from pathlib import Path
from typing import List, Any
import pandas as pd

from src.settings.loader import get_settings
from src.validation.knowledge import AHERAKnowledgeBase
from src.validation.validator import TableValidator
from src.validation.terminal import TerminalInterface


def main() -> None:
    # 1. Setup CLI Arguments
    parser = argparse.ArgumentParser(description="AHERA Table Cleanup CLI")
    parser.add_argument("input", type=str, help="Path to the raw Docling CSV file")
    parser.add_argument(
        "--output", "-o", type=str, help="Path to save the cleaned CSV (optional)"
    )
    args = parser.parse_args()

    # 2. Initialize Environment
    cfg = get_settings()
    input_path = Path(args.input)

    if not input_path.exists():
        print(f"Error: Input file '{input_path}' not found.")
        return

    # Initialize Validation Stack
    kb = AHERAKnowledgeBase(filepath=cfg.paths.knowledge_base)
    validator = TableValidator(kb_manager=kb)
    ui = TerminalInterface(validator=validator)

    # 3. Load Data
    # Note: Docling CSVs often don't have headers or have messy ones
    # Adjust header=0 or header=None based on your specific Docling export util
    df = pd.read_csv(input_path)

    print(f"\n>>> Starting interactive cleanup for: {input_path.name}")
    print(f">>> Using Knowledge Base: {kb.filepath}")

    cleaned_rows: List[List[Any]] = []

    # 4. Processing Loop
    # enumerate solves the 'Hashable' type hinting error
    for i, (_, row) in enumerate(df.iterrows()):
        row_list = list(row)

        status, meta = validator.analyze_row(row_list)

        if status == "VALID":
            cleaned_rows.append(row_list)
        else:
            # Triggers terminal prompts for Shift, New Codes, or Smushes
            fixed = ui.prompt_for_fix(row_list, status, meta, i)
            if fixed:
                cleaned_rows.append(fixed)

    # 5. Export Results
    if cleaned_rows:
        result_df = pd.DataFrame(cleaned_rows, columns=validator.expected_cols)

        # Determine output path: User provided > Default extracted folder
        if args.output:
            out_path = Path(args.output)
        else:
            out_path = input_path.parent / f"{input_path.stem}_CLEANED.csv"

        out_path.parent.mkdir(parents=True, exist_ok=True)
        result_df.to_csv(out_path, index=False, encoding="utf-8")

        print(f"\n✔ Cleanup Complete.")
        print(f"✔ Saved {len(result_df)} rows to: {out_path}")

        # Also append to the Master CSV defined in your yaml
        ui.save_to_master(result_df, cfg.paths.master_output)


if __name__ == "__main__":
    main()
