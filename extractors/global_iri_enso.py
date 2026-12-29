"""
ENSO forecast probabilities (El Nino / Neutral / La Nina) by 3-month season.

SOURCE NOTE (2026-08)
---------------------
This extractor used to scrape the CCSR/IRI model-based probability table from
the IRI ENSO Quick Look page
(https://iri.columbia.edu/our-expertise/climate/forecasts/enso/current/).

IRI redesigned that page with the June 22, 2026 publication: the HTML
probability table was removed and the same information is now published only as
a rendered image (wp-content/uploads/<yyyy>/<mm>/figure3.png).  The redesign was
applied retroactively to the archived monthly Quick Look pages too, so no
`<table>` with the probabilities exists anywhere on iri.columbia.edu any more.
The site's JSON API (ensoforecast.iri.columbia.edu) exposes only the prediction
plume (`/plumes_json/`, `/select_plumes/`), the model list and the strength SVG
- the derived category probabilities are not served, and the IRI Data Library
is now behind a login.

The equivalent machine-readable product is the *Official CPC/IRI consensus
probabilistic ENSO forecast* - which is Figure 1 on that same IRI page - and
NOAA CPC publishes it as a real HTML table (`#probabilities-table`) with the
identical shape: 9 overlapping 3-month seasons x La Nina / Neutral / El Nino.
That is what this extractor now reads.

Because the CPC table only ever shows the current issue, each run is merged
into the existing CSV so past forecast vintages (yearRun/MonthRun) are kept.
"""

import pandas as pd
import requests
import sys
import warnings
import logging
import re
from datetime import datetime
from pathlib import Path
from typing import Optional
import os
from bs4 import BeautifulSoup
from import_utils import save_dataset, ensure_datasets_dir

# Offline compatibility. `offline_io` is a top-level package at the repo root;
# we add the parent dir to sys.path so this works when run from extractors/.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from offline_io import track_run, record_series  # noqa: E402
OFFLINE_ENABLED = True

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

warnings.simplefilter(action='ignore', category=FutureWarning)
warnings.filterwarnings("ignore")

# 3-month season code -> the calendar month the season is centred on. This is
# the convention the historical CSV already uses (FMA -> March, AMJ -> May...).
SEASON_CENTER_MONTH = {
    'DJF': 1, 'JFM': 2, 'FMA': 3, 'MAM': 4, 'AMJ': 5, 'MJJ': 6,
    'JJA': 7, 'JAS': 8, 'ASO': 9, 'SON': 10, 'OND': 11, 'NDJ': 12,
}
MONTH_TO_SEASON = {v: k for k, v in SEASON_CENTER_MONTH.items()}

MONTH_NAMES = ['January', 'February', 'March', 'April', 'May', 'June', 'July',
               'August', 'September', 'October', 'November', 'December']

# Final column set / order - read by name by the dashboard and the parquet build.
OUTPUT_COLUMNS = ['yearRun', 'MonthRun', 'Season',
                  'LaNinaProb', 'NeutralProb', 'ElNinoProb', 'ForecastDate']


def ensure_updates_dir() -> Path:
    """Ensure the updates directory exists and return its path"""
    from dotenv import load_dotenv
    from import_utils import get_datasets_dir
    load_dotenv(__import__('pathlib').Path(__file__).resolve().parents[1] / '.env')
    assets_dir = os.getenv('ASSETS_DIR')
    if not assets_dir:
        # Default to datasets_dir/../assets if not set
        datasets_dir = get_datasets_dir()
        assets_dir = str(datasets_dir.parent / 'assets')
    updates_dir = Path(assets_dir)
    updates_dir.mkdir(parents=True, exist_ok=True)
    return updates_dir


class GlobalIRIENSOExtractor:
    def __init__(self):
        self.url = ("https://www.cpc.ncep.noaa.gov/products/analysis_monitoring/"
                    "enso/roni/probabilities/")
        self.filename = 'GLOBAL_CLIMATE_ENSO_FORECAST'
        self.headers = {
            "User-Agent": ("Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                           "AppleWebKit/537.36 (KHTML, like Gecko) "
                           "Chrome/124.0.0.0 Safari/537.36"),
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        }
        self.max_retries = 3
        self.timeout = 60

    # ------------------------------------------------------------------ fetch

    def _fetch_page(self) -> str:
        """Download the CPC ENSO probabilities page."""
        last_error = None
        for attempt in range(1, self.max_retries + 1):
            try:
                logger.info(f"Attempt {attempt}: fetching {self.url}")
                response = requests.get(self.url, headers=self.headers,
                                        timeout=self.timeout)
                response.raise_for_status()
                if len(response.text) < 2000:
                    raise ValueError(
                        f"Suspiciously small response ({len(response.text)} bytes)")
                return response.text
            except Exception as e:  # noqa: BLE001 - retried below, re-raised at the end
                last_error = e
                logger.warning(f"Attempt {attempt} failed: {e}")
        raise RuntimeError(f"Could not fetch {self.url}: {last_error}")

    # ------------------------------------------------------------------ parse

    @staticmethod
    def _parse_issue_date(html: str) -> tuple:
        """Return (year, month) of the forecast issue from 'Issued <Month> <Year>'."""
        match = re.search(r'Issued\s+([A-Z][a-z]+)\s+(\d{4})', html)
        if not match:
            raise ValueError("Could not find the 'Issued <Month> <Year>' heading")
        month_name, year = match.group(1), int(match.group(2))
        if month_name not in MONTH_NAMES:
            raise ValueError(f"Unrecognised issue month: {month_name}")
        return year, MONTH_NAMES.index(month_name) + 1

    @staticmethod
    def _parse_probability_table(html: str) -> list:
        """Return [(season_code, la_nina, neutral, el_nino), ...] from the page."""
        soup = BeautifulSoup(html, 'html.parser')

        table = soup.find('table', id='probabilities-table')
        if table is None:
            # Fall back to locating the table by its header cells, in case CPC
            # renames the id.
            for candidate in soup.find_all('table'):
                head = ' '.join(th.get_text(" ", strip=True).lower()
                                for th in candidate.find_all('th'))
                if 'season' in head and 'neutral' in head and \
                        ('nina' in head or 'niña' in head):
                    table = candidate
                    break
        if table is None:
            raise ValueError("ENSO probability table not found on the CPC page")

        rows = []
        for tr in table.find_all('tr'):
            cells = tr.find_all(['th', 'td'])
            if len(cells) < 4:
                continue
            label = cells[0].get_text(" ", strip=True)
            code = label.split()[0].upper() if label.split() else ''
            if code not in SEASON_CENTER_MONTH:
                continue  # header row
            values = []
            for cell in cells[1:4]:
                text = cell.get_text(" ", strip=True)
                text = text.replace('~', '').replace('%', '').strip()
                if text in ('', '-', 'N/A'):
                    raise ValueError(f"Blank probability for season {code}")
                values.append(int(round(float(text))))
            rows.append((code, values[0], values[1], values[2]))

        if not rows:
            raise ValueError("ENSO probability table contained no season rows")
        return rows

    def _build_dataframe(self, rows: list, issue_year: int, issue_month: int) -> pd.DataFrame:
        """Attach the forecast (season-centre) dates and the run vintage."""
        first_code = rows[0][0]
        issue_index = issue_year * 12 + issue_month

        # Anchor the first season on the year that puts its centre month
        # closest to the issue month (CPC's first season is the current one).
        best_year, best_gap = None, None
        for candidate in (issue_year - 1, issue_year, issue_year + 1):
            gap = abs((candidate * 12 + SEASON_CENTER_MONTH[first_code]) - issue_index)
            if best_gap is None or gap < best_gap:
                best_year, best_gap = candidate, gap
        if best_gap > 2:
            raise ValueError(
                f"First season {first_code} is {best_gap} months away from the "
                f"{MONTH_NAMES[issue_month - 1]} {issue_year} issue date")

        start_index = best_year * 12 + SEASON_CENTER_MONTH[first_code]

        records = []
        for offset, (code, la_nina, neutral, el_nino) in enumerate(rows):
            index = start_index + offset
            year, month = divmod(index - 1, 12)
            month += 1
            if MONTH_TO_SEASON[month] != code:
                raise ValueError(
                    f"Season sequence broke at position {offset}: expected "
                    f"{MONTH_TO_SEASON[month]}, got {code}")
            total = la_nina + neutral + el_nino
            if not 95 <= total <= 105:
                raise ValueError(
                    f"Probabilities for {code} sum to {total}, not ~100")
            records.append({
                'yearRun': issue_year,
                'MonthRun': issue_month,
                'Season': code,
                'LaNinaProb': la_nina,
                'NeutralProb': neutral,
                'ElNinoProb': el_nino,
                'ForecastDate': pd.Timestamp(year=year, month=month, day=1),
            })

        df = pd.DataFrame(records)[OUTPUT_COLUMNS]
        logger.info(
            f"Parsed {len(df)} seasons from the "
            f"{MONTH_NAMES[issue_month - 1]} {issue_year} issue "
            f"({df.ForecastDate.min().date()} to {df.ForecastDate.max().date()})")
        return df

    # ------------------------------------------------------------------- save

    def _existing_data(self) -> Optional[pd.DataFrame]:
        """Load the CSV already on disk so past vintages are never dropped."""
        path = ensure_datasets_dir() / f"{self.filename}.csv"
        if not path.exists():
            return None
        try:
            previous = pd.read_csv(path, parse_dates=['ForecastDate'])
        except Exception as e:  # noqa: BLE001
            logger.warning(f"Could not read the existing CSV at {path}: {e}")
            return None
        missing = [c for c in OUTPUT_COLUMNS if c not in previous.columns]
        if missing:
            logger.warning(f"Existing CSV is missing columns {missing}; ignoring it")
            return None
        logger.info(f"Loaded {len(previous)} existing rows from {path}")
        return previous[OUTPUT_COLUMNS]

    def _update_metadata(self, max_date: pd.Timestamp) -> None:
        """Update the metadata file with the latest data information"""
        try:
            updates_path = ensure_updates_dir() / 'updates.xlsx'

            if updates_path.exists():
                updates = pd.read_excel(updates_path)
                updates_f = updates[updates.filename == self.filename]

                if not updates_f.empty:
                    ind_num = updates_f.index.tolist()
                    if max_date > updates.max_date[ind_num].iloc[0]:
                        updates.at[ind_num[0], 'Change'] = 'YES'
                        updates.at[ind_num[0], 'max_date'] = max_date
                        updates.to_excel(updates_path, index=False)
                        logger.info(f"Updated metadata with new max date: {max_date}")
                    else:
                        logger.info("No updates needed in metadata")
                else:
                    logger.warning(f"No entry found for {self.filename} in updates.xlsx")
            else:
                logger.warning("updates.xlsx not found")

        except Exception as e:  # noqa: BLE001
            logger.error(f"Error updating metadata: {str(e)}")

    def _save_data(self, df: pd.DataFrame) -> None:
        """Save the DataFrame to a CSV file"""
        output_dir = ensure_datasets_dir()
        output_path = output_dir / f"{self.filename}.csv"
        save_dataset(df, output_path, index=False)
        logger.info(f"Data saved to {output_path}")

    # ---------------------------------------------------------------- extract

    def extract(self) -> pd.DataFrame:
        logger.info("Starting ENSO forecast probability extraction")

        html = self._fetch_page()
        issue_year, issue_month = self._parse_issue_date(html)
        rows = self._parse_probability_table(html)
        fresh = self._build_dataframe(rows, issue_year, issue_month)

        if len(fresh) < 5:
            raise ValueError(
                f"Only {len(fresh)} forecast seasons parsed; the page normally "
                "carries 9 - refusing to write a truncated dataset")

        previous = self._existing_data()
        if previous is not None and not previous.empty:
            data = pd.concat([previous, fresh], ignore_index=True)
        else:
            data = fresh.copy()

        before = len(data)
        data = data.drop_duplicates(
            subset=['ForecastDate', 'yearRun', 'MonthRun'], keep='last')
        if before != len(data):
            logger.info(f"Removed {before - len(data)} duplicate rows")

        data = data.sort_values(['ForecastDate', 'yearRun', 'MonthRun'])
        data = data.reset_index(drop=True)[OUTPUT_COLUMNS]

        if previous is not None and len(data) < len(previous):
            raise ValueError(
                f"Refusing to save: merged dataset has {len(data)} rows but the "
                f"existing CSV had {len(previous)}")

        self._update_metadata(data.ForecastDate.max())
        self._save_data(data)

        logger.info(f"Final dataset contains {len(data)} records "
                    f"up to {data.ForecastDate.max().date()}")
        return data


def run():
    """Entry point for the extractor"""
    with track_run("global_iri_enso") as stats:
        try:
            extractor = GlobalIRIENSOExtractor()
            df = extractor.extract()
            logger.info(f"Extraction completed successfully")
            logger.info(f"Latest data point: {df.ForecastDate.max()}")
            logger.info(f"Dataset shape: {df.shape}")

            # Offline compatibility: one row per (ForecastDate, yearRun, MonthRun,
            # metric). Each probability column becomes a separate long-format
            # row with dims distinguishing the publication run + metric.
            metric_cols = [c for c in ["LaNinaProb", "NeutralProb", "ElNinoProb"]
                           if c in df.columns]
            if metric_cols:
                long = (
                    df[["ForecastDate", "yearRun", "MonthRun", *metric_cols]]
                    .melt(
                        id_vars=["ForecastDate", "yearRun", "MonthRun"],
                        value_vars=metric_cols,
                        var_name="metric",
                        value_name="value",
                    )
                    .dropna(subset=["value"])
                    .assign(value=lambda d: pd.to_numeric(d["value"], errors="coerce"))
                    .dropna(subset=["value"])
                )
                long["dims"] = long.apply(
                    lambda r: {
                        "metric": str(r["metric"]),
                        "year_run": int(r["yearRun"]),
                        "month_run": int(r["MonthRun"]),
                    },
                    axis=1,
                )
                long = long.rename(columns={"ForecastDate": "date"})[
                    ["date", "value", "dims"]
                ]
                result = record_series(
                    long,
                    series_id="GLOBAL_CLIMATE_ENSO_FORECAST",
                    run_id=stats["run_id"],
                )
                stats["rows_written"] += result.rows_written
                stats["rows_added"]   += result.rows_added
                stats["rows_revised"] += result.rows_revised
                logger.info(
                    f"Compatibility hook: processed {result.rows_written}, "
                    f"added {result.rows_added}, revised {result.rows_revised}"
                )
            return df

        except Exception as e:
            logger.error(f"Error running IRI ENSO extractor: {str(e)}")
            raise


if __name__ == "__main__":
    run()
