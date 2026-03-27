from typing import Any
from pathlib import Path
import pandas as pd
from validator import TableValidator


class TerminalInterface:
    def __init__(self, validator: TableValidator) -> None:
        self.validator: TableValidator = validator

    def prompt_for_fix(self, row: list, status: str, meta: Any, row_idx: int) -> list:
        """Handles the user interaction for a single problematic row."""
        print(f"\n--- [Row {row_idx}] {status} Detected ---")
        print(f"Current Data: {row}")

        if status == "SHIFT" and isinstance(meta, int):
            # Auto-align by inserting placeholders to push Material to index 11
            shift_needed = 11 - meta
            for _ in range(shift_needed):
                row.insert(meta, "")
            print(f"-> Auto-aligned: Material pushed from index {meta} to 11.")
            return row[:14]

        if status == "NEW_CODE":
            desc = input(f"Define material for HA code '{meta}' (or 's' to skip): ")
            if desc.lower() != "s":
                # Update the Knowledge Base (which auto-saves to JSON)
                self.validator.kb.add_mapping("HA", str(meta), desc)
            return row

        # Manual intervention for SMUSH or MISMATCH
        print(f"Issue detail: {status} at metadata: {meta}")
        choice = input(
            "[A]ccept as-is, [S]kip row, or [M]anual fix (csv string): "
        ).lower()

        if choice == "m":
            manual_input = input("Enter 14 comma-separated values: ")
            return [val.strip() for val in manual_input.split(",")]
        elif choice == "s":
            return []  # Returning empty list to signify a skipped row

        return row

    def save_to_master(self, df: pd.DataFrame, output_path: str | Path) -> None:
        """Appends the cleaned dataframe to the master CSV using pathlib."""
        out = Path(output_path)

        # Ensure the data directory exists
        out.parent.mkdir(parents=True, exist_ok=True)

        # Check if file exists to determine if we need a header
        write_header = not out.exists()

        df.to_csv(out, mode="a", index=False, header=write_header, encoding="utf-8")
        print(f"-> Successfully appended {len(df)} rows to {out.name}")
