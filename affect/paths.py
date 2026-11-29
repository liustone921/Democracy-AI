"""Where the package reads and writes: the competition data, clean.duckdb, the trained artifacts, the public ratings.

The data folder and the database are the preprocessing skill's own settings (HICKATHON_DATA, default
~/Downloads/hackathon; HICKATHON_DB, default $HICKATHON_DATA/clean.duckdb), read from its lib.config, which this module
puts on the import path once for every module of the package. AFFECT_ARTIFACTS names the artifacts folder (default
the repository's `artifacts/`, the trained model it ships), AFFECT_PUBLIC the public rating sets (default
$HICKATHON_DATA/models/public).
"""

import os
import sys
from pathlib import Path

REPOSITORY = Path(__file__).resolve().parents[1]
PREPROCESSING = REPOSITORY / "skills" / "parliament-preprocessing"
if str(PREPROCESSING / "notebook") not in sys.path:
    sys.path.insert(0, str(PREPROCESSING / "notebook"))

from lib import config  # the skill's package, importable once its notebook folder is on the path

DATA = config.ROOT
DATABASE = config.DATABASE
ARTIFACTS = Path(os.environ.get("AFFECT_ARTIFACTS", REPOSITORY / "artifacts")).expanduser()
PUBLIC = Path(os.environ.get("AFFECT_PUBLIC", DATA / "models" / "public")).expanduser()


def moments_file(artifacts: Path) -> Path:
    """The file holding every raw column's z moments under an artifacts folder."""
    return artifacts / "moments.json"


def blend_file(artifacts: Path, model: str) -> Path:
    """The file holding one model's blend under an artifacts folder."""
    return artifacts / "blends" / f"{model}.json"
