from typing import Dict, Optional
import json
from pathlib import Path


class AHERAKnowledgeBase:
    def __init__(self, filepath: str | Path) -> None:
        """
        :param filepath: Path to the JSON knowledge base,
                         injected from settings/loader.py
        """
        self.filepath: Path = filepath if isinstance(filepath, Path) else Path(filepath)
        self.kb: Dict[str, Dict[str, str]] = self.load_kb()

    def load_kb(self) -> Dict[str, Dict[str, str]]:
        if self.filepath.exists():
            try:
                # Path.read_text() is a nice shortcut,
                # but for json.load, standard open is still standard
                with self.filepath.open("r", encoding="utf-8") as f:
                    return json.load(f)
            except (json.JSONDecodeError, IOError):
                # Handle empty/corrupt files or permission issues
                return {"HA": {}, "Mod": {}, "Unit": {}, "Col1": {}}
        return {"HA": {}, "Mod": {}, "Unit": {}, "Col1": {}}

    def save_kb(self) -> None:
        # .parent gets the directory, .mkdir(parents=True) handles the nesting
        self.filepath.parent.mkdir(parents=True, exist_ok=True)

        with self.filepath.open("w", encoding="utf-8") as f:
            json.dump(self.kb, f, indent=4)

    def get_description(self, category: str, code: str) -> Optional[str]:
        return self.kb.get(category, {}).get(str(code))

    def add_mapping(self, category: str, code: str, description: str) -> None:
        if category not in self.kb:
            self.kb[category] = {}
        self.kb[category][str(code)] = description
        self.save_kb()
