"""Load and validate the archived continuous-cooling transformation tables."""

from pathlib import Path

import numpy as np
import pandas as pd

CHEMISTRY = ("C", "Si", "Mn", "Cr", "Mo", "Ni", "Al", "Cu", "ppmB")
PROCESS_FEATURES = (*CHEMISTRY, "Pa", "lnRc")
TARGET = "Texp"


def load_cct(path: Path) -> pd.DataFrame:
    """Return a validated table with a derived log rate and normalized steel IDs."""
    data = pd.read_csv(path, sep=r"\s+" if path.suffix.lower() == ".dat" else ",",
                       dtype={"Steel": "string"})
    numeric = [*CHEMISTRY, "Pa", "Rc", TARGET]
    missing = set(["Steel", *numeric]).difference(data.columns)
    if missing:
        raise ValueError(f"Missing CCT columns: {sorted(missing)}")
    data["Steel"] = data["Steel"].str.strip().str.upper()
    data[numeric] = data[numeric].apply(pd.to_numeric, errors="raise")
    if data["Steel"].isna().any() or data["Steel"].eq("").any():
        raise ValueError("Missing steel identifier")
    if not np.isfinite(data[numeric].to_numpy()).all() or data["Rc"].le(0).any():
        raise ValueError("CCT values must be finite and cooling rates positive")
    log_rate = np.log(data["Rc"])
    if "lnRc" in data and not np.allclose(log_rate, data["lnRc"], atol=1e-8, rtol=0):
        raise ValueError("Archived lnRc disagrees with log(Rc)")
    return data.assign(lnRc=log_rate)
