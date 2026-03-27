from typing import Optional, Any
from .knowledge import AHERAKnowledgeBase


class TableValidator:
    def __init__(self, kb_manager: AHERAKnowledgeBase) -> None:
        self.kb: AHERAKnowledgeBase = kb_manager
        self.expected_cols: list[str] = [
            "Room#",
            "RoomDesc",
            "RoomName",
            "HA",
            "LVL",
            "Unit",
            "Mod",
            "Addn",
            "Col1",
            "Col2",
            "Ptn",
            "Material",
            "Qty",
            "ACM",
        ]

    def _is_description(self, val: Any) -> bool:
        """Heuristic to identify the Material Description column."""
        return isinstance(val, str) and len(val) > 15

    def analyze_row(self, row_data: list[Any]) -> tuple[str, Optional[int | str]]:
        """
        Returns a status string and meta information (index or code).
        Statuses: 'VALID', 'SHIFT', 'SMUSH', 'NEW_CODE'
        """
        # Ensure minimum structural integrity
        row: list[Any] = list(row_data)
        while len(row) < 14:
            row.append("")

        # 1. Detect Shift: Material found in narrow columns (8, 9, 10)
        for i in [8, 9, 10]:
            if self._is_description(row[i]):
                return "SHIFT", i

        # 2. Detect Smush: Alphanumeric strings > 3 chars in narrow slots
        for i in range(3, 11):
            val_str = str(row[i])
            if (
                len(val_str) > 3
                and val_str.lower() != "nan"
                and "nonacbm" not in val_str.lower()
            ):
                return "SMUSH", i

        # 3. Knowledge Base Validation
        ha_code: str = str(row[3])
        if ha_code.lower() != "nan" and "nonacbm" not in ha_code.lower():
            known_desc: Optional[str] = self.kb.get_description("HA", ha_code)
            if not known_desc:
                return "NEW_CODE", ha_code

        return "VALID", None
