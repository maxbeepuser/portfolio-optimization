"""Read the value-weighted monthly panel in the French Data Library archive."""

from io import BytesIO, StringIO
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import pandas as pd

ROOT = Path(__file__).resolve().parent
URL = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/10_Industry_Portfolios_CSV.zip"
CACHE = ROOT / ".cache" / "industry.zip"
NAMES = "NoDur Durbl Manuf Enrgy HiTec Telcm Shops Hlth Utils Other".split()


def parse(blob):
    with ZipFile(BytesIO(blob)) as archive:
        text = archive.read(archive.namelist()[0]).decode("latin1").replace("\r", "")
    marker = "Average Value Weighted Returns -- Monthly"
    table = text.split(marker, 1)[1].strip().split("\n\n", 1)[0]
    frame = pd.read_csv(StringIO(table), index_col=0, skipinitialspace=True)
    frame.index = pd.to_datetime(frame.index.astype(str), format="%Y%m").to_period("M")
    frame = frame.loc["1990-01":"2025-12"]
    if list(frame.columns) != NAMES or not frame.index.equals(pd.period_range("1990-01", "2025-12", freq="M")):
        raise ValueError("Unexpected industries or missing monthly observations")
    if frame.isna().any().any() or (frame <= -99.99).any().any():
        raise ValueError("Missing industry return")
    return frame / 100


def load():
    if CACHE.exists():
        return parse(CACHE.read_bytes())
    with urlopen(URL, timeout=45) as response:
        blob = response.read()
    frame = parse(blob)
    CACHE.parent.mkdir(exist_ok=True)
    CACHE.write_bytes(blob)
    return frame
