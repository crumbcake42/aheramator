from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


@dataclass(frozen=True)
class DebugConfig:
    """
    Configuration for debugging specific steps of the pipeline.
    """

    enabled: bool = False
    base_dir: Path = Path("debug")

    def get_path(self, filename: str) -> Path:
        self.base_dir.mkdir(parents=True, exist_ok=True)
        return self.base_dir / filename


@dataclass(frozen=True)
class DeskewDebugConfig(DebugConfig):
    pass


@dataclass(frozen=True)
class SectioningDebugConfig(DebugConfig):
    preview_sections: bool = False


@dataclass(frozen=True)
class SectioningConfig:
    width_div: int = 8
    min_height: int = 80
    proximity_thresh: int = 100
    debug: SectioningDebugConfig = field(default_factory=SectioningDebugConfig)


@dataclass(frozen=True)
class DeskewConfig:
    kernel_width: int = 150
    active: bool = True
    debug: DeskewDebugConfig = field(default_factory=DeskewDebugConfig)


@dataclass(frozen=True)
class PathsConfig:
    poppler_path: Path = PROJECT_ROOT / "/lib/poppler-25.12.0/Library/bin"
    knowledge_base: Path = PROJECT_ROOT / "configs/knowledge_base.json"
    master_output: Path = PROJECT_ROOT / "output/master_ahera_data.csv"


@dataclass(frozen=True)
class AppConfig:
    sectioning: SectioningConfig = field(default_factory=SectioningConfig)
    deskew: DeskewConfig = field(default_factory=DeskewConfig)
    test_path: str = str(Path.cwd())
    paths: PathsConfig = field(default_factory=PathsConfig)
