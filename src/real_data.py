"""Open-data helpers for a provenance-preserving India rice validation set.

This module deliberately keeps source acquisition separate from model fitting:
APY labels, NASA POWER weather summaries, SoilGrids soil layers, and Sentinel-2
L2A assets must be joined by region and crop year before a manifest is written.
No source is replaced with synthetic values when a download is unavailable.
"""

from __future__ import annotations

import argparse
from html.parser import HTMLParser
import json
import re
import shutil
import subprocess
import tempfile
import urllib.error
import urllib.parse
import urllib.request
from datetime import date, datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


APY_DATASET_URL = "https://dataful.in/datasets/21167/"
APY_PRIMARY_SOURCE_URL = "https://data.desagri.gov.in/website/crops-apy-report-web"
NASA_POWER_URL = "https://power.larc.nasa.gov/api/temporal/daily/point"
SOILGRIDS_WCS_URL = "https://maps.isric.org/mapserv"
PLANETARY_COMPUTER_STAC_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"
PLANETARY_COMPUTER_TOKEN_URL = "https://planetarycomputer.microsoft.com/api/sas/v1/token/sentinel-2-l2a"
GEBOUNDARIES_API = "https://www.geoboundaries.org/api/current/gbOpen/IND"
SENTINEL_BANDS = ("B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B11", "B12")
APY_REQUIRED_COLUMNS = {
    "fiscal_year",
    "state",
    "district_as_per_source",
    "district_as_per_lgd",
    "crop",
    "season",
    "area",
    "production",
    "crop_yield",
    "unit",
}
APY_QUERY_PAGE = "https://data.desagri.gov.in/website/apy-query-report-web"
APY_QUERY_ENDPOINT = "https://data.desagri.gov.in/report/crop/apy-query-report-show"
APY_LOOKUP_ENDPOINT = "https://data.desagri.gov.in/postReq"
SOILGRIDS_CONVERSION_FACTORS = {
    "bdod": 100.0,
    "cec": 10.0,
    "cfvo": 10.0,
    "clay": 10.0,
    "nitrogen": 100.0,
    "ocd": 10.0,
    "ocs": 10.0,
    "phh2o": 10.0,
    "sand": 10.0,
    "silt": 10.0,
    "soc": 10.0,
}


def _urlopen(request, timeout=60):
    try:
        return urllib.request.urlopen(request, timeout=timeout)
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Could not reach public data source: {request.full_url}: {exc}") from exc


def _des_curl(url, cookie_path, timeout, form_data=None, initial=False):
    """Use the system trust store for TLS when querying the DES website."""
    curl = shutil.which("curl")
    if not curl:
        raise RuntimeError("curl is required for the official DES APY query interface.")
    args = [
        curl,
        "-fsSL",
        "--max-time",
        str(int(timeout)),
        "--user-agent",
        "YieldFusionAI/real-data-validation",
    ]
    if not initial:
        args += ["--cookie", str(cookie_path)]
    args += ["--cookie-jar", str(cookie_path)]
    if form_data:
        for key, value in form_data:
            args += ["--data-urlencode", f"{key}={value}"]
    args.append(url)
    result = subprocess.run(args, capture_output=True, text=True, check=False)
    if result.returncode:
        raise RuntimeError(
            f"Official DES request failed ({result.returncode}): {result.stderr.strip()[:400]}"
        )
    return result.stdout


def fiscal_year_to_crop_year(value):
    """Return the first year in APY's ``YYYY-YY`` label for crop season alignment."""
    match = re.fullmatch(r"\s*(\d{4})\s*[-–/]\s*(?:\d{2}|\d{4})\s*", str(value))
    if not match:
        raise ValueError(f"Unrecognized APY fiscal_year value: {value!r}")
    return int(match.group(1))


class _APYTableParser(HTMLParser):
    """Read the single APY result table without depending on a dataframe HTML engine."""

    def __init__(self):
        super().__init__()
        self.rows = []
        self._in_table = False
        self._in_row = False
        self._in_cell = False
        self._cell = []
        self._row = []
        self._cell_tag = None

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == "table" and attrs.get("id") == "apyreport":
            self._in_table = True
        elif self._in_table and tag == "tr":
            self._in_row = True
            self._row = []
        elif self._in_table and self._in_row and tag in {"th", "td"}:
            self._in_cell = True
            self._cell_tag = tag
            self._cell = []

    def handle_data(self, data):
        if self._in_table and self._in_cell:
            self._cell.append(data)

    def handle_endtag(self, tag):
        if self._in_table and self._in_cell and tag == self._cell_tag:
            self._row.append(" ".join(" ".join(self._cell).split()))
            self._cell = []
            self._in_cell = False
            self._cell_tag = None
        elif self._in_table and self._in_row and tag == "tr":
            if self._row:
                self.rows.append(self._row)
            self._row = []
            self._in_row = False
        elif self._in_table and tag == "table":
            self._in_table = False


def _parse_official_apy_html(html, state_name, district_codes, year_min, year_max):
    parser = _APYTableParser()
    parser.feed(html)
    if len(parser.rows) < 3:
        raise ValueError(f"Official APY query returned no usable table for {state_name}.")
    headers = parser.rows[0]
    year_headers = [re.sub(r"\s+", "", value) for value in headers[3:]]
    records = []
    code_by_name = {str(value).casefold(): str(key) for key, value in district_codes.items()}
    for row in parser.rows[2:]:
        if len(row) < 4:
            continue
        row_state, district = row[1].strip(), row[2].strip()
        if not district or district.casefold() in {"all districts", "state total", "total"}:
            continue
        region = code_by_name.get(district.casefold())
        if region is None:
            region = re.sub(r"[^A-Z0-9]+", "-", district.upper()).strip("-")
        for year_label, value in zip(year_headers, row[3:]):
            match = re.search(r"(\d{4})", year_label)
            if not match:
                continue
            year = int(match.group(1))
            if year < year_min or year > year_max:
                continue
            try:
                yield_t_ha = float(value.replace(",", ""))
            except (TypeError, ValueError):
                continue
            if not np.isfinite(yield_t_ha) or yield_t_ha < 0:
                continue
            records.append(
                {
                    "sample_id": f"IN:{state_name.upper().replace(' ', '-') }:{region}:{year}:kharif",
                    "crop": "rice",
                    "season": "kharif",
                    "region": f"{state_name}:{region}",
                    "year": year,
                    "yield_t_ha": yield_t_ha,
                    "state": row_state or state_name,
                    "district_name_lgd": district,
                    "district_lgd_code": region if str(region).isdigit() else "",
                    "fiscal_year": f"{year}-{(year + 1) % 100:02d}",
                    "yield_source": "Directorate of Economics and Statistics, Ministry of Agriculture and Farmers Welfare",
                    "yield_source_url": APY_QUERY_PAGE,
                    "data_source": "real_official_apy",
                }
            )
    return records


def download_official_apy_rice(output_path, year_min=2017, year_max=2022, states=None, timeout=60):
    """Download official state/district Kharif rice yields from the DES APY form.

    The DES interface provides a public query form with CSRF protection and
    session cookies. System curl is used so the host's trust store is respected.
    Its HTML response is parsed without modifying yield values in tonnes per
    hectare, and every row retains its official source attribution.
    """
    with tempfile.TemporaryDirectory(prefix="yieldfusion-apy-") as temp_dir:
        cookie_path = Path(temp_dir) / "cookies.txt"
        page_text = _des_curl(APY_QUERY_PAGE, cookie_path, timeout, initial=True)
        token_match = re.search(r'id="hdnrltoken"[^>]+value="([^"]+)', page_text)
        if not token_match:
            raise ValueError("The official APY page did not return its request token.")
        token = token_match.group(1)
        states_block = re.search(
            r'<select[^>]+id="fltrstates"[^>]*>(.*?)</select>',
            page_text,
            flags=re.DOTALL,
        )
        if not states_block:
            raise ValueError("Could not find the state selector in the official APY page.")
        state_options = re.findall(
            r'<option value="(\d+)"[^>]*>\s*([^<]+?)\s*</option>',
            states_block.group(1),
        )
        if states:
            state_names = {str(name).casefold() for name in states}
            state_options = [row for row in state_options if row[1].strip().casefold() in state_names]
            missing_states = state_names - {name.strip().casefold() for _, name in state_options}
            if missing_states:
                raise ValueError(f"DES APY form does not list the requested states: {sorted(missing_states)}")

        all_records = []
        for state_code, state_name in state_options:
            lookup_text = _des_curl(
                APY_LOOKUP_ENDPOINT,
                cookie_path,
                timeout,
                form_data=[
                    ("type", "getsubBycode"),
                    ("codetype", "fltrstates"),
                    ("code", state_code),
                    ("page", "report"),
                    ("_token", token),
                ],
            )
            try:
                districts = json.loads(lookup_text).get("dtlist", [])
            except json.JSONDecodeError as exc:
                raise ValueError(f"Official DES district lookup failed for {state_name}.") from exc
            if not districts:
                continue
            district_codes = {
                str(item.get("districtcode")): item.get("districtname", "")
                for item in districts
                if item.get("districtcode") is not None
            }
            payload = [
                ("fltrstates[]", state_code),
                *(("fltrdistricts[]", district_code) for district_code in district_codes),
                ("fltrcrops[]", "1"),
                ("fltrseason[]", "K"),
                ("fltrstartyear", str(year_min)),
                ("fltrendyear", str(year_max)),
                ("fltrrptformat", "scrview"),
                ("fltrcontribut", "yield"),
                ("_token", token),
            ]
            response_text = _des_curl(
                APY_QUERY_ENDPOINT,
                cookie_path,
                timeout,
                form_data=payload,
            )
            all_records.extend(
                _parse_official_apy_html(
                    response_text,
                    state_name.strip(),
                    district_codes,
                    int(year_min),
                    int(year_max),
                )
            )
    if not all_records:
        raise ValueError("The official APY query returned no rice yield records for the requested filters.")
    frame = pd.DataFrame(all_records).drop_duplicates("sample_id", keep="last")
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    frame.sort_values(["year", "state", "district_name_lgd"]).to_csv(output_path, index=False)
    return frame.reset_index(drop=True)


def normalize_apy_rice_csv(source_path, output_path=None, state=None, season="kharif", year_min=2017, year_max=None):
    """Normalize district-season rice APY records to tonnes per hectare.

    The source file may be the India APY district CSV distributed by DES/UPAg
    or its Dataful mirror. Region identifiers prefer LGD district codes, while
    the source district name is preserved. The function does not infer missing
    yields from production and area.
    """
    frame = pd.read_csv(source_path)
    missing = APY_REQUIRED_COLUMNS - set(frame.columns)
    if missing:
        raise ValueError(f"APY source is missing required columns: {sorted(missing)}")

    frame = frame.copy()
    frame["crop"] = frame["crop"].astype(str).str.strip().str.lower()
    frame["season"] = frame["season"].astype(str).str.strip().str.lower()
    frame["state"] = frame["state"].astype(str).str.strip()
    frame = frame.loc[(frame["crop"] == "rice") & (frame["season"] == season.lower())]
    if state:
        frame = frame.loc[frame["state"].str.casefold() == state.casefold()]
    frame["year"] = frame["fiscal_year"].map(fiscal_year_to_crop_year)
    if year_min is not None:
        frame = frame.loc[frame["year"] >= int(year_min)]
    if year_max is not None:
        frame = frame.loc[frame["year"] <= int(year_max)]

    frame["crop_yield"] = pd.to_numeric(frame["crop_yield"], errors="coerce")
    frame["area"] = pd.to_numeric(frame["area"], errors="coerce")
    frame["production"] = pd.to_numeric(frame["production"], errors="coerce")
    frame = frame.loc[
        frame["crop_yield"].notna()
        & frame["area"].gt(0)
        & frame["production"].notna()
        & frame["crop_yield"].ge(0)
    ].copy()
    if frame.empty:
        raise ValueError("No rice APY rows remain after the requested state, season, and year filters.")

    if "district_lgd_code" not in frame:
        frame["district_lgd_code"] = np.nan
    frame["sample_id"] = frame.apply(
        lambda row: "IN:{}:{}:{}:{}".format(
            re.sub(r"[^A-Z0-9]+", "-", row["state"].upper()).strip("-"),
            str(row.get("district_lgd_code", "") or "").replace(".0", ""),
            row["year"],
            season.lower(),
        ),
        axis=1,
    )
    missing_code = frame["district_lgd_code"].isna()
    frame.loc[missing_code, "sample_id"] = frame.loc[missing_code].apply(
        lambda row: "IN:{}:{}:{}:{}".format(
            re.sub(r"[^A-Z0-9]+", "-", row["state"].upper()).strip("-"),
            re.sub(r"[^A-Z0-9]+", "-", str(row["district_as_per_lgd"]).upper()).strip("-"),
            row["year"],
            season.lower(),
        ),
        axis=1,
    )
    if frame["sample_id"].duplicated().any():
        duplicates = frame.loc[frame["sample_id"].duplicated(False), "sample_id"].tolist()[:5]
        raise ValueError(f"APY source has duplicate region-season-year labels: {duplicates}")

    frame["crop"] = "rice"
    frame["season"] = season.lower()
    frame["region"] = frame["district_lgd_code"].astype("Int64").astype(str)
    no_region_code = frame["region"].isin(["<NA>", "nan"])
    frame.loc[no_region_code, "region"] = frame.loc[no_region_code].apply(
        lambda row: re.sub(r"[^A-Z0-9]+", "-", row["district_name_lgd"].upper()).strip("-"), axis=1
    )
    frame["yield_t_ha"] = frame["crop_yield"] / 1000.0
    frame["yield_source"] = "DES / Ministry of Agriculture and Farmers Welfare via UPAg"
    frame["yield_source_url"] = APY_PRIMARY_SOURCE_URL
    frame["data_source"] = "real_open_data"
    frame["unit_source"] = frame["unit"].astype(str)
    normalized = frame.rename(
        columns={
            "district_as_per_source": "district_name_source",
            "district_as_per_lgd": "district_name_lgd",
            "district_lgd_code": "district_lgd_code",
        }
    )
    columns = [
        "sample_id",
        "crop",
        "season",
        "region",
        "year",
        "yield_t_ha",
        "state",
        "district_name_source",
        "district_name_lgd",
        "district_lgd_code",
        "fiscal_year",
        "area",
        "production",
        "crop_yield",
        "unit_source",
        "yield_source",
        "yield_source_url",
        "data_source",
    ]
    normalized = normalized[columns].sort_values(["year", "region"]).reset_index(drop=True)
    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        normalized.to_csv(output_path, index=False)
    return normalized


def fetch_nasa_power_season(latitude, longitude, year, season="kharif", timeout=60):
    """Fetch observed gridded daily NASA POWER weather and return season summaries."""
    if season.lower() == "kharif":
        start, end = date(int(year), 6, 1), date(int(year), 11, 30)
    elif season.lower() == "rabi":
        start, end = date(int(year), 10, 1), date(int(year) + 1, 4, 30)
    else:
        raise ValueError("NASA POWER growing-season aggregation supports kharif or rabi.")
    params = {
        "parameters": "PRECTOTCORR,T2M,RH2M,ALLSKY_SFC_SW_DWN",
        "community": "AG",
        "longitude": f"{float(longitude):.6f}",
        "latitude": f"{float(latitude):.6f}",
        "start": start.strftime("%Y%m%d"),
        "end": end.strftime("%Y%m%d"),
        "format": "JSON",
    }
    request = urllib.request.Request(
        f"{NASA_POWER_URL}?{urllib.parse.urlencode(params)}",
        headers={"User-Agent": "YieldFusionAI/real-data-validation"},
    )
    with _urlopen(request, timeout=timeout) as response:
        payload = json.load(response)
    data = payload.get("properties", {}).get("parameter", {})
    required = ("PRECTOTCORR", "T2M", "RH2M", "ALLSKY_SFC_SW_DWN")
    if any(parameter not in data for parameter in required):
        raise ValueError("NASA POWER response does not contain all requested weather variables.")

    def valid_values(parameter):
        values = np.asarray(list(data[parameter].values()), dtype=np.float64)
        values = values[np.isfinite(values) & (values > -900)]
        if not values.size:
            raise ValueError(f"NASA POWER returned no valid values for {parameter}.")
        return values

    return {
        "weather_rainfall_mm": float(valid_values("PRECTOTCORR").sum()),
        "weather_temperature_mean_c": float(valid_values("T2M").mean()),
        "weather_humidity_pct": float(valid_values("RH2M").mean()),
        "weather_solar_radiation_mj": float(valid_values("ALLSKY_SFC_SW_DWN").mean()),
        "weather_source": "NASA POWER daily point, agricultural community",
        "weather_source_url": NASA_POWER_URL,
    }


def fetch_nasa_power_yearly_kharif(latitude, longitude, year_min, year_max, timeout=120):
    """Fetch one NASA POWER daily series and aggregate each June-November season."""
    year_min, year_max = int(year_min), int(year_max)
    if year_max < year_min:
        raise ValueError("year_max must be greater than or equal to year_min.")
    params = {
        "parameters": "PRECTOTCORR,T2M,RH2M,ALLSKY_SFC_SW_DWN",
        "community": "AG",
        "longitude": f"{float(longitude):.6f}",
        "latitude": f"{float(latitude):.6f}",
        "start": f"{year_min}0101",
        "end": f"{year_max}1231",
        "format": "JSON",
    }
    request = urllib.request.Request(
        f"{NASA_POWER_URL}?{urllib.parse.urlencode(params)}",
        headers={"User-Agent": "YieldFusionAI/real-data-validation"},
    )
    with _urlopen(request, timeout=timeout) as response:
        payload = json.load(response)
    data = payload.get("properties", {}).get("parameter", {})
    expected = ("PRECTOTCORR", "T2M", "RH2M", "ALLSKY_SFC_SW_DWN")
    if any(name not in data for name in expected):
        raise ValueError("NASA POWER response is missing one or more requested parameters.")
    date_keys = sorted(set.intersection(*(set(data[name]) for name in expected)))
    rows = []
    for year in range(year_min, year_max + 1):
        values_by_name = {name: [] for name in expected}
        for date_key in date_keys:
            if not date_key.startswith(str(year)):
                continue
            month = int(date_key[4:6])
            if not 6 <= month <= 11:
                continue
            for name in expected:
                value = float(data[name][date_key])
                if np.isfinite(value) and value > -900:
                    values_by_name[name].append(value)
        if not values_by_name["PRECTOTCORR"]:
            continue
        rows.append(
            {
                "year": year,
                "weather_rainfall_mm": float(sum(values_by_name["PRECTOTCORR"])),
                "weather_temperature_mean_c": float(np.mean(values_by_name["T2M"])),
                "weather_humidity_pct": float(np.mean(values_by_name["RH2M"])),
                "weather_solar_radiation_mj": float(
                    np.mean(values_by_name["ALLSKY_SFC_SW_DWN"])
                ),
                "weather_source": "NASA POWER daily point, agricultural community",
                "weather_source_url": NASA_POWER_URL,
                "weather_period": "June-November; daily values aggregated by crop year",
            }
        )
    if len(rows) != year_max - year_min + 1:
        raise ValueError("NASA POWER returned incomplete growing-season coverage for the requested years.")
    return pd.DataFrame(rows)


def build_soilgrids_wcs_url(property_name, west, south, east, north, depth="0-5cm"):
    """Build a bounded SoilGrids WCS request for a 0-5 cm median property layer."""
    allowed = {"bdod", "cec", "cfvo", "clay", "nitrogen", "ocd", "ocs", "phh2o", "sand", "silt", "soc"}
    prop = str(property_name).lower()
    if prop not in allowed:
        raise ValueError(f"Unsupported SoilGrids property: {property_name}")
    if not (-180 <= west < east <= 180 and -90 <= south < north <= 90):
        raise ValueError("WCS bounds must be valid longitude/latitude bounds.")
    params = [
        ("map", f"/map/{prop}.map"),
        ("SERVICE", "WCS"),
        ("VERSION", "2.0.1"),
        ("REQUEST", "GetCoverage"),
        ("COVERAGEID", f"{prop}_{depth}_mean"),
        ("FORMAT", "image/tiff"),
        ("SUBSET", f"long({west},{east})"),
        ("SUBSET", f"lat({south},{north})"),
        ("SUBSETTINGCRS", "http://www.opengis.net/def/crs/EPSG/0/4326"),
        ("OUTPUTCRS", "http://www.opengis.net/def/crs/EPSG/0/4326"),
    ]
    return f"{SOILGRIDS_WCS_URL}?{urllib.parse.urlencode(params)}"


def fetch_soilgrids_bbox_means(bounds, properties=("phh2o", "soc", "clay", "sand"), timeout=120):
    """Fetch SoilGrids WCS subsets and return scale-aware bbox means.

    Values are averaged over the returned bounding box, so provide tight
    district bounds; no REST point API is used because ISRIC currently reports
    that service paused.
    """
    try:
        import rasterio
        from rasterio.io import MemoryFile
    except ImportError as exc:  # pragma: no cover
        raise ImportError("Rasterio is required for SoilGrids WCS GeoTIFF responses.") from exc
    west, south, east, north = map(float, bounds)
    result = {}
    for prop in properties:
        request = urllib.request.Request(
            build_soilgrids_wcs_url(prop, west, south, east, north),
            headers={"User-Agent": "YieldFusionAI/real-data-validation"},
        )
        with _urlopen(request, timeout=timeout) as response:
            body = response.read()
        with MemoryFile(body) as memory_file:
            with memory_file.open() as dataset:
                values = dataset.read(1, masked=True).astype(np.float64)
                scale = dataset.scales[0] if dataset.scales else 1.0
                values = np.asarray(values.filled(np.nan), dtype=np.float64) * float(scale or 1.0)
        values = values[np.isfinite(values) & (values > 0)]
        if not values.size:
            raise ValueError(f"SoilGrids returned no valid {prop} cells for bounds {bounds}.")
        result[f"soil_{prop}_0_5cm"] = float(np.mean(values) / SOILGRIDS_CONVERSION_FACTORS[prop])
    result["soil_source"] = "ISRIC SoilGrids 250 m WCS, 0-5 cm mean prediction"
    result["soil_source_url"] = "https://docs.isric.org/globaldata/soilgrids/wcs.html"
    return result


def fetch_soilgrids_point_values(points, bounds, properties=("phh2o", "soc", "clay", "sand"), timeout=180):
    """Fetch SoilGrids WCS layers once per property and sample district centroids.

    `points` maps a region identifier to `(longitude, latitude)`. `bounds` is
    one encompassing WGS84 bbox. SoilGrids pixels are 250 m spatial model
    predictions, not field measurements; the source year is static.
    """
    try:
        import rasterio
        from rasterio.io import MemoryFile
    except ImportError as exc:  # pragma: no cover
        raise ImportError("Rasterio is required for SoilGrids WCS GeoTIFF responses.") from exc
    if not points:
        raise ValueError("At least one district centroid is required.")
    coordinates = [tuple(map(float, points[key])) for key in points]
    records = {key: {"region": key} for key in points}
    for prop in properties:
        request = urllib.request.Request(
            build_soilgrids_wcs_url(prop, *map(float, bounds)),
            headers={"User-Agent": "YieldFusionAI/real-data-validation"},
        )
        with _urlopen(request, timeout=timeout) as response:
            body = response.read()
        with MemoryFile(body) as memory_file:
            with memory_file.open() as dataset:
                scale = float(dataset.scales[0] if dataset.scales else 1.0)
                # Read once, then take NumPy windows. Rasterio's boundless
                # masked window read on this remote WCS GeoTIFF can segfault
                # with some GDAL builds even when the requested window is
                # fully inside the raster.
                layer = dataset.read(1, masked=True)
                for key, (longitude, latitude) in zip(points, coordinates):
                    row, col = dataset.index(longitude, latitude)
                    raw_values = np.asarray([], dtype=np.float64)
                    for radius in (1, 3, 6):
                        row_start, row_end = max(row - radius, 0), min(row + radius + 1, dataset.height)
                        col_start, col_end = max(col - radius, 0), min(col + radius + 1, dataset.width)
                        neighborhood = layer[row_start:row_end, col_start:col_end]
                        candidate = np.asarray(neighborhood.filled(np.nan), dtype=np.float64)
                        candidate = candidate[np.isfinite(candidate) & (candidate > 0)]
                        if candidate.size:
                            raw_values = candidate
                            break
                    if not raw_values.size:
                        result = float("nan")
                    else:
                        result = float(np.median(raw_values) * scale / SOILGRIDS_CONVERSION_FACTORS[prop])
                    records[key][f"soil_{prop}_0_5cm"] = result
    for record in records.values():
        record["soil_source"] = "ISRIC SoilGrids 250 m WCS, 0-5 cm mean prediction"
        record["soil_source_url"] = "https://docs.isric.org/globaldata/soilgrids/wcs.html"
    return pd.DataFrame(records.values())


def attach_district_centroids(apy_frame, districts_geojson, states_geojson, state="Punjab"):
    """Join current APY district names to dated open boundary centroids.

    Centroids are calculated after projecting to UTM zone 43N for Punjab.
    A boundary that does not match is left unassigned and must be excluded from
    a geospatial model build; the function never substitutes a neighboring
    district centroid.
    """
    try:
        import geopandas as gpd
    except ImportError as exc:  # pragma: no cover
        raise ImportError("GeoPandas is required to join APY records to boundaries.") from exc
    if not {"state", "district_name_lgd"}.issubset(apy_frame.columns):
        raise ValueError("APY records need state and district_name_lgd columns.")
    if state.casefold() in {"punjab", "haryana"}:
        projected_crs = "EPSG:32643"
    else:
        raise ValueError("A local projected centroid CRS must be configured for states outside Punjab/Haryana.")
    districts = gpd.read_file(districts_geojson)
    states = gpd.read_file(states_geojson)
    if districts.crs is None or states.crs is None:
        raise ValueError("Both boundary files must have a declared CRS.")
    state_rows = states.loc[states["shapeName"].astype(str).str.casefold() == state.casefold()]
    if state_rows.empty:
        raise ValueError(f"State boundary '{state}' was not found in {states_geojson}.")
    state_geometry = state_rows.to_crs(projected_crs).geometry.union_all()
    projected = districts.to_crs(projected_crs).copy()
    projected["_centroid"] = projected.geometry.centroid
    projected = projected.loc[projected["_centroid"].within(state_geometry)].copy()
    projected["latitude"] = projected["_centroid"].to_crs("EPSG:4326").y
    projected["longitude"] = projected["_centroid"].to_crs("EPSG:4326").x

    aliases = {
        "firozepur": "firozpur",
        "nawanshahr": "shahid bhagat singh nagar",
        "s.a.s nagar": "sahibzada ajit singh nagar",
        "gurugram": "gurgaon",
        "nuh": "mewat",
    }

    def canonical(value):
        text = " ".join(str(value).casefold().replace("&", "and").split())
        text = aliases.get(text, text)
        return re.sub(r"[^a-z0-9]+", "", text)

    coordinate_lookup = {
        canonical(row.shapeName): (float(row.longitude), float(row.latitude))
        for row in projected.itertuples()
    }
    result = apy_frame.copy()
    result["_district_key"] = result["district_name_lgd"].map(canonical)
    result["longitude"] = result["_district_key"].map(
        lambda key: coordinate_lookup.get(key, (np.nan, np.nan))[0]
    )
    result["latitude"] = result["_district_key"].map(
        lambda key: coordinate_lookup.get(key, (np.nan, np.nan))[1]
    )
    result["geometry_source"] = "geoBoundaries gbOpen India ADM2"
    result["geometry_source_url"] = "https://www.geoboundaries.org/api/current/gbOpen/IND/ADM2/"
    result["geometry_year"] = 2021
    result["geometry_match"] = result["latitude"].notna() & result["longitude"].notna()
    return result.drop(columns=["_district_key"])


def download_geoboundaries_india(output_dir="data/raw/sources", timeout=120):
    """Download current open India ADM1/ADM2 GeoJSON files and record licenses."""
    curl = shutil.which("curl")
    if not curl:
        raise RuntimeError("curl is required to download public geoBoundaries files.")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    provenance = {}
    outputs = {}
    for level in ("ADM1", "ADM2"):
        metadata_url = f"{GEBOUNDARIES_API}/{level}/"
        metadata = json.loads(
            subprocess.check_output(
                [curl, "-fsSL", "--max-time", str(int(timeout)), metadata_url],
                text=True,
            )
        )
        geometry_url = metadata.get("simplifiedGeometryGeoJSON") or metadata.get("gjDownloadURL")
        if not geometry_url:
            raise ValueError(f"geoBoundaries metadata has no GeoJSON URL for India {level}.")
        year = str(metadata.get("boundaryYearRepresented", metadata.get("boundaryYear", "undated")))
        path = output_dir / f"india_{'state' if level == 'ADM1' else 'district'}_boundaries_geoBoundaries_{year}.geojson"
        subprocess.run(
            [curl, "-fsSL", "--max-time", str(int(timeout)), geometry_url, "-o", str(path)],
            check=True,
            capture_output=True,
            text=True,
        )
        outputs[level] = path
        provenance[level] = {
            "metadata_url": metadata_url,
            "geometry_url": geometry_url,
            "boundary_year_represented": metadata.get("boundaryYearRepresented"),
            "source": metadata.get("boundarySource"),
            "license": metadata.get("boundaryLicense"),
            "license_url": metadata.get("licenseSource"),
            "feature_count_metadata": metadata.get("admUnitCount"),
            "saved_file": str(path),
        }
    provenance_path = output_dir / "geoboundaries_provenance.json"
    provenance_path.write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    return outputs, provenance


def search_sentinel2_l2a(geometry, start, end, max_cloud_cover=60, limit=100, max_items=1000, timeout=60):
    """Search public Sentinel-2 L2A STAC items intersecting a GeoJSON geometry."""
    if not isinstance(geometry, dict) or geometry.get("type") not in {"Polygon", "MultiPolygon"}:
        raise ValueError("geometry must be a GeoJSON Polygon or MultiPolygon.")
    body = {
        "collections": ["sentinel-2-l2a"],
        "intersects": geometry,
        "datetime": f"{start}/{end}",
        "limit": int(limit),
        "query": {"eo:cloud_cover": {"lt": float(max_cloud_cover)}},
    }
    page_url = f"{PLANETARY_COMPUTER_STAC_URL}/search"
    page_method = "POST"
    page_body = body
    features, seen = [], set()
    while page_url and len(features) < int(max_items):
        headers = {"User-Agent": "YieldFusionAI/real-data-validation"}
        if page_method == "GET":
            request = urllib.request.Request(page_url, headers=headers)
        else:
            headers["Content-Type"] = "application/json"
            request = urllib.request.Request(
                page_url,
                data=json.dumps(page_body).encode("utf-8"),
                headers=headers,
                method="POST",
            )
        with _urlopen(request, timeout=timeout) as response:
            payload = json.load(response)
        for item in payload.get("features", []):
            if item.get("id") not in seen and all(
                band in item.get("assets", {}) for band in (*SENTINEL_BANDS, "SCL")
            ):
                features.append(item)
                seen.add(item.get("id"))
                if len(features) >= int(max_items):
                    break
        next_link = next((link for link in payload.get("links", []) if link.get("rel") == "next"), None)
        if not next_link or not next_link.get("href"):
            break
        page_url = next_link["href"]
        page_method = str(next_link.get("method", "GET")).upper()
        page_body = next_link.get("body", body) if page_method != "GET" else None
    return features


def select_temporal_sentinel_items(items, start, end, n_steps=12, longitude=None, latitude=None):
    """Pick the clearest unique L2A item near each evenly spaced season date."""
    if n_steps < 2:
        raise ValueError("n_steps must be at least two.")
    start_time = datetime.fromisoformat(str(start).replace("Z", "+00:00"))
    end_time = datetime.fromisoformat(str(end).replace("Z", "+00:00"))
    if start_time.tzinfo is None:
        start_time = start_time.replace(tzinfo=timezone.utc)
    if end_time.tzinfo is None:
        end_time = end_time.replace(tzinfo=timezone.utc)
    candidates = []
    point = None
    if longitude is not None and latitude is not None:
        try:
            from shapely.geometry import Point, shape
            point = Point(float(longitude), float(latitude))
        except ImportError as exc:  # pragma: no cover
            raise ImportError("Shapely is required to select scenes covering district centroids.") from exc
    for item in items:
        acquired = datetime.fromisoformat(item["properties"]["datetime"].replace("Z", "+00:00"))
        if acquired.tzinfo is None:
            acquired = acquired.replace(tzinfo=timezone.utc)
        if start_time <= acquired <= end_time:
            if point is not None:
                geometry = item.get("geometry")
                if not geometry or not shape(geometry).covers(point):
                    continue
            cloud = float(item.get("properties", {}).get("eo:cloud_cover", 100.0))
            candidates.append((item, acquired, cloud))
    if not candidates:
        return []
    targets = np.linspace(start_time.timestamp(), end_time.timestamp(), n_steps)
    span_seconds = (end_time - start_time).total_seconds()
    half_window = span_seconds / max(2 * (n_steps - 1), 1)
    selected = []
    selected_ids = set()
    for target in targets:
        ranked = sorted(candidates, key=lambda row: (abs(row[1].timestamp() - target), row[2]))
        for item, acquired, _ in ranked:
            if item["id"] in selected_ids or abs(acquired.timestamp() - target) > half_window:
                continue
            selected.append(item)
            selected_ids.add(item["id"])
            break
    return sorted(selected, key=lambda item: item["properties"]["datetime"])


def get_planetary_computer_token(timeout=30):
    """Get a temporary public SAS token for Sentinel-2 L2A assets."""
    request = urllib.request.Request(
        PLANETARY_COMPUTER_TOKEN_URL,
        headers={"User-Agent": "YieldFusionAI/real-data-validation"},
    )
    with _urlopen(request, timeout=timeout) as response:
        token = json.load(response).get("token")
    if not token:
        raise ValueError("Planetary Computer token response did not include a SAS token.")
    return token


def sign_planetary_computer_asset(href, token=None, timeout=30):
    """Append a public SAS token to a Planetary Computer blob asset URL."""
    token = token or get_planetary_computer_token(timeout=timeout)
    separator = "&" if "?" in href else "?"
    return f"{href}{separator}{token}"


def read_sentinel2_item_patches(item, points, token, patch_size=32, processing_level="L2A"):
    """Read small, harmonized reflectance/SCL patches from one L2A COG item.

    `points` maps sample IDs to `(longitude, latitude)`. The source COGs remain
    remote; Rasterio reads only source windows intersecting those patches.
    B05 defines the 20 m target grid, 10 m bands are area-averaged, and SCL is
    nearest-neighbour resampled.
    """
    if str(processing_level).upper() not in {"L2A", "S2MSI2A"}:
        raise ValueError("Only L2A surface-reflectance items may enter the pipeline.")
    if not points:
        return {}
    try:
        import rasterio
        from rasterio.enums import Resampling
        from rasterio.transform import Affine
        from rasterio.warp import reproject, transform
        from rasterio.windows import Window
        from contextlib import ExitStack
    except ImportError as exc:  # pragma: no cover
        raise ImportError("Rasterio is required to read Sentinel-2 COG assets.") from exc

    assets = item.get("assets", {})
    required = (*SENTINEL_BANDS, "SCL")
    if any(name not in assets for name in required):
        raise ValueError(f"STAC item {item.get('id')} is missing required L2A assets.")
    half = int(patch_size) // 2
    if patch_size < 4 or patch_size % 2:
        raise ValueError("patch_size must be an even integer of at least four pixels.")
    results = {}
    with ExitStack() as stack:
        sources = {}
        for band in required:
            href = sign_planetary_computer_asset(assets[band]["href"], token=token)
            sources[band] = stack.enter_context(rasterio.open(href))
            if sources[band].transform == Affine.identity():
                raise ValueError(
                    f"STAC item {item.get('id')} asset {band} has no usable geotransform."
                )
            if sources[band].transform == Affine.identity():
                raise ValueError(
                    f"STAC item {item.get('id')} asset {band} has no usable geotransform."
                )
        reference = sources["B05"]
        if reference.crs is None:
            raise ValueError("Sentinel-2 B05 COG must include its CRS.")
        target_specs = {}
        for sample_id, (longitude, latitude) in points.items():
            x, y = transform("EPSG:4326", reference.crs, [float(longitude)], [float(latitude)])
            row, col = reference.index(x[0], y[0])
            window = Window(col - half, row - half, patch_size, patch_size)
            target_specs[sample_id] = {
                "window": window,
                "transform": reference.window_transform(window),
                "crs": reference.crs,
                "bands": np.zeros((patch_size, patch_size, len(SENTINEL_BANDS)), dtype=np.uint16),
                "scl": np.zeros((patch_size, patch_size), dtype=np.uint8),
            }
        for band_index, band in enumerate(SENTINEL_BANDS):
            source = sources[band]
            for spec in target_specs.values():
                destination = np.zeros((patch_size, patch_size), dtype=np.float32)
                reproject(
                    source=rasterio.band(source, 1),
                    destination=destination,
                    src_transform=source.transform,
                    src_crs=source.crs,
                    src_nodata=source.nodata,
                    dst_transform=spec["transform"],
                    dst_crs=spec["crs"],
                    dst_nodata=0,
                    resampling=Resampling.average,
                    init_dest_nodata=True,
                )
                spec["bands"][..., band_index] = np.clip(
                    np.rint(destination), 0, np.iinfo(np.uint16).max
                ).astype(np.uint16)
        scl_source = sources["SCL"]
        for spec in target_specs.values():
            reproject(
                source=rasterio.band(scl_source, 1),
                destination=spec["scl"],
                src_transform=scl_source.transform,
                src_crs=scl_source.crs,
                src_nodata=scl_source.nodata,
                dst_transform=spec["transform"],
                dst_crs=spec["crs"],
                dst_nodata=0,
                resampling=Resampling.nearest,
                init_dest_nodata=True,
            )
        for sample_id, spec in target_specs.items():
            clear = np.isin(spec["scl"], (4, 5, 6))
            results[sample_id] = {
                "reflectance": spec["bands"],
                "scl": spec["scl"],
                "clear_fraction": float(clear.mean()),
                "acquisition_datetime": item.get("properties", {}).get("datetime"),
                "item_id": item.get("id"),
                "processing_level": "L2A",
            }
    return results


def _save_sentinel2_stack(path, acquisitions, reflectance_scale=10000.0):
    """Save sorted point patches in the NPZ format consumed by dataset_builder."""
    path = Path(path)
    acquisitions = sorted(acquisitions, key=lambda row: row["acquisition_datetime"])
    if len(acquisitions) < 2:
        raise ValueError("At least two clear L2A acquisitions are required per sample.")
    reflectance = np.stack([row["reflectance"] for row in acquisitions])
    scl = np.stack([row["scl"] for row in acquisitions])
    dates = [row["acquisition_datetime"] for row in acquisitions]
    item_ids = [row["item_id"] for row in acquisitions]
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        reflectance=reflectance,
        scl=scl,
        dates=np.asarray(dates),
        item_ids=np.asarray(item_ids),
        reflectance_scale=np.asarray(reflectance_scale),
    )
    return {
        "satellite_path": path,
        "satellite_acquisition_count": int(len(acquisitions)),
        "satellite_acquisition_dates": json.dumps(dates),
        "satellite_item_ids": json.dumps(item_ids),
        "satellite_mean_clear_fraction": float(np.mean([row["clear_fraction"] for row in acquisitions])),
    }


def _load_existing_sentinel_stack(path):
    """Return provenance metadata for a valid real stack to make retries resumable."""
    try:
        with np.load(path, allow_pickle=False) as archive:
            reflectance = archive["reflectance"]
            scl = archive["scl"] if "scl" in archive else None
            dates = archive["dates"].astype(str).tolist() if "dates" in archive else []
            item_ids = archive["item_ids"].astype(str).tolist() if "item_ids" in archive else []
            scale = (
                float(np.asarray(archive["reflectance_scale"]).reshape(()))
                if "reflectance_scale" in archive
                else 10000.0
            )
    except Exception as exc:
        raise ValueError(f"Existing satellite stack is unreadable: {path}: {exc}") from exc
    if reflectance.ndim != 4 or reflectance.shape[-1] != len(SENTINEL_BANDS):
        raise ValueError(f"Existing satellite stack has an invalid reflectance shape: {path}")
    if reflectance.shape[0] < 2 or not np.isfinite(scale) or scale <= 0:
        raise ValueError(f"Existing satellite stack is incomplete or has an invalid scale: {path}")
    clear_fraction = (
        float(np.isin(scl, (4, 5, 6)).mean()) if scl is not None else float("nan")
    )
    return {
        "satellite_acquisition_count": int(reflectance.shape[0]),
        "satellite_acquisition_dates": json.dumps(dates),
        "satellite_item_ids": json.dumps(item_ids),
        "satellite_mean_clear_fraction": clear_fraction,
        "processing_level": "L2A",
        "reflectance_scale": scale,
        "satellite_source": "Sentinel-2 L2A via Microsoft Planetary Computer STAC",
    }


def acquire_state_rice_manifest(
    state="Punjab",
    raw_dir="data/raw",
    apy_csv=None,
    districts_geojson="data/raw/sources/india_district_boundaries_geoBoundaries_2021.geojson",
    states_geojson="data/raw/sources/india_state_boundaries_geoBoundaries_2021.geojson",
    year_min=2017,
    year_max=2022,
    patch_size=32,
    temporal_steps=6,
    workers=3,
    timeout=180,
):
    """Acquire and align official APY, Sentinel-2 L2A, NASA POWER weather, and SoilGrids for a state."""
    from concurrent.futures import ThreadPoolExecutor, as_completed
    from shapely.geometry import Polygon

    state_slug = re.sub(r"[^a-z0-9]+", "_", state.casefold()).strip("_")
    raw_dir = Path(raw_dir)
    source_dir = raw_dir / "sources"
    stack_dir = raw_dir / "stacks"
    raw_dir.mkdir(parents=True, exist_ok=True)
    source_dir.mkdir(parents=True, exist_ok=True)
    apy_path = Path(apy_csv) if apy_csv is not None else (source_dir / f"india_{state_slug}_rice_apy_{year_min}_{year_max}.csv")
    district_path = Path(districts_geojson)
    state_path = Path(states_geojson)
    if not apy_path.is_file():
        download_official_apy_rice(
            apy_path,
            year_min=year_min,
            year_max=year_max,
            states=[state],
            timeout=timeout,
        )
    if not district_path.is_file() or not state_path.is_file():
        boundary_paths, _ = download_geoboundaries_india(source_dir, timeout=timeout)
        if not district_path.is_file():
            district_path = boundary_paths["ADM2"]
        if not state_path.is_file():
            state_path = boundary_paths["ADM1"]

    apy = pd.read_csv(apy_path)
    labels = attach_district_centroids(apy, district_path, state_path, state=state)
    labels = labels.loc[
        labels["geometry_match"]
        & labels["year"].between(int(year_min), int(year_max))
    ].copy()
    if labels.empty:
        raise ValueError(f"No {state} rice labels with matching district boundaries were found.")
    region_points = (
        labels[["region", "longitude", "latitude", "district_name_lgd", "state"]]
        .drop_duplicates("region")
        .sort_values("region")
        .reset_index(drop=True)
    )
    points = {
        row.region: (float(row.longitude), float(row.latitude))
        for row in region_points.itertuples()
    }
    missing_region_count = int(apy["region"].nunique() - len(points))

    weather_tasks = {}
    with ThreadPoolExecutor(max_workers=max(1, min(int(workers), 4))) as executor:
        for row in region_points.itertuples():
            future = executor.submit(
                fetch_nasa_power_yearly_kharif,
                row.latitude,
                row.longitude,
                year_min,
                year_max,
                timeout,
            )
            weather_tasks[future] = row.region
        weather_rows = []
        for future in as_completed(weather_tasks):
            region = weather_tasks[future]
            district_weather = future.result()
            district_weather["region"] = region
            district_weather["latitude"] = points[region][1]
            district_weather["longitude"] = points[region][0]
            weather_rows.append(district_weather)
    weather = pd.concat(weather_rows, ignore_index=True)
    weather_path = source_dir / f"{state_slug}_rice_weather_nasa_power_{year_min}_{year_max}.csv"
    weather.to_csv(weather_path, index=False)

    import geopandas as gpd
    state_boundaries = gpd.read_file(state_path)
    selected_state = state_boundaries.loc[
        state_boundaries["shapeName"].astype(str).str.casefold().eq(state.casefold())
    ]
    bounds = tuple(map(float, selected_state.total_bounds))
    soil = fetch_soilgrids_point_values(points, bounds, timeout=timeout)
    soil_path = source_dir / f"{state_slug}_rice_soilgrids_centroids_0_5cm.csv"
    soil.to_csv(soil_path, index=False)

    min_lon, min_lat = region_points[["longitude", "latitude"]].min().tolist()
    max_lon, max_lat = region_points[["longitude", "latitude"]].max().tolist()
    pad = 0.08
    search_geometry = Polygon(
        [
            (min_lon - pad, min_lat - pad),
            (max_lon + pad, min_lat - pad),
            (max_lon + pad, max_lat + pad),
            (min_lon - pad, max_lat + pad),
            (min_lon - pad, min_lat - pad),
        ]
    ).__geo_interface__
    stack_metadata = {}
    scene_failures = []
    for year in range(int(year_min), int(year_max) + 1):
        token = get_planetary_computer_token(timeout=timeout)
        year_labels = labels.loc[labels["year"].eq(year)]
        year_region_points = region_points.loc[
            region_points["region"].isin(year_labels["region"])
        ]
        pending_points = []
        cached_count = 0
        sample_id_by_region = year_labels.set_index("region")["sample_id"].astype(str).to_dict()
        for point_row in year_region_points.itertuples():
            sample_id = sample_id_by_region[point_row.region]
            safe_id = re.sub(r"[^A-Za-z0-9_-]+", "_", sample_id)
            stack_path = stack_dir / f"{safe_id}.npz"
            if stack_path.is_file():
                stack_metadata[(point_row.region, year)] = _load_existing_sentinel_stack(
                    stack_path
                )
                cached_count += 1
            else:
                pending_points.append(point_row)
        if cached_count:
            print(
                f"Sentinel-2 {year}: reusing {cached_count} existing district stacks.",
                flush=True,
            )
        if not pending_points:
            print(f"Sentinel-2 {year}: all district stacks are already complete.", flush=True)
            continue

        print(f"Sentinel-2 {year}: searching L2A scenes...", flush=True)
        start = f"{year}-06-01T00:00:00Z"
        end = f"{year}-11-30T23:59:59Z"
        items = search_sentinel2_l2a(
            search_geometry,
            start,
            end,
            max_cloud_cover=60,
            limit=100,
            max_items=1000,
            timeout=timeout,
        )
        print(f"Sentinel-2 {year}: found {len(items)} candidate scenes.", flush=True)
        selections = {}
        for point_row in pending_points:
            selected = select_temporal_sentinel_items(
                items,
                start,
                end,
                n_steps=temporal_steps,
                longitude=point_row.longitude,
                latitude=point_row.latitude,
            )
            for item in selected:
                selections.setdefault(item["id"], {"item": item, "regions": {}})["regions"][
                    point_row.region
                ] = (point_row.longitude, point_row.latitude)

        yearly_acquisitions = {
            row.region: [] for row in pending_points
        }
        max_scene_workers = max(1, min(int(workers), 4))
        with ThreadPoolExecutor(max_workers=max_scene_workers) as executor:
            scene_futures = {
                executor.submit(
                    read_sentinel2_item_patches,
                    selected_scene["item"],
                    selected_scene["regions"],
                    token,
                    patch_size,
                    "L2A",
                ): item_id
                for item_id, selected_scene in selections.items()
            }
            for scene_index, future in enumerate(as_completed(scene_futures), start=1):
                item_id = scene_futures[future]
                if scene_index == 1 or scene_index % 10 == 0 or scene_index == len(scene_futures):
                    print(
                        f"Sentinel-2 {year}: completed scene read "
                        f"{scene_index}/{len(scene_futures)}.",
                        flush=True,
                    )
                try:
                    patches = future.result()
                except Exception as exc:
                    scene_failures.append(
                        {"year": year, "item_id": item_id, "error": str(exc)[:500]}
                    )
                    print(
                        f"Sentinel-2 {year}: scene {item_id} failed: {str(exc)[:240]}",
                        flush=True,
                    )
                    continue
                for region, patch in patches.items():
                    yearly_acquisitions[region].append(patch)

        for region, acquisitions in yearly_acquisitions.items():
            usable = [row for row in acquisitions if row["clear_fraction"] >= 0.10]
            if len(usable) < 2:
                continue
            sample_row = labels.loc[(labels["region"] == region) & (labels["year"] == year)]
            if sample_row.empty:
                continue
            sample_id = str(sample_row.iloc[0]["sample_id"])
            safe_id = re.sub(r"[^A-Za-z0-9_-]+", "_", sample_id)
            info = _save_sentinel2_stack(
                stack_dir / f"{safe_id}.npz",
                usable,
                reflectance_scale=10000.0,
            )
            stack_metadata[(region, year)] = {
                **{key: value for key, value in info.items() if key != "satellite_path"},
                "processing_level": "L2A",
                "reflectance_scale": 10000.0,
                "satellite_source": "Sentinel-2 L2A via Microsoft Planetary Computer STAC",
            }
        print(
            f"Sentinel-2 {year}: wrote stacks for "
            f"{sum(stack_year == year for _, stack_year in stack_metadata)} districts.",
            flush=True,
        )
        (source_dir / "sentinel_scene_failures.json").write_text(
            json.dumps(scene_failures, indent=2), encoding="utf-8"
        )
        (source_dir / "sentinel_stack_counts_by_year.json").write_text(
            json.dumps(
                {
                    str(int(stack_year)): int(
                        sum(year_key == stack_year for _, year_key in stack_metadata)
                    )
                    for stack_year in sorted({year_key for _, year_key in stack_metadata})
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    weather_cols = [
        "region",
        "year",
        "weather_rainfall_mm",
        "weather_temperature_mean_c",
        "weather_humidity_pct",
        "weather_solar_radiation_mj",
        "weather_source",
        "weather_source_url",
        "weather_period",
    ]
    soil_cols = [
        "region",
        "soil_phh2o_0_5cm",
        "soil_soc_0_5cm",
        "soil_clay_0_5cm",
        "soil_sand_0_5cm",
        "soil_source",
        "soil_source_url",
    ]
    frame = labels.merge(weather[weather_cols], on=["region", "year"], how="left")
    frame = frame.merge(soil[soil_cols], on="region", how="left")
    safe_sample_ids = frame["sample_id"].map(lambda value: re.sub(r"[^A-Za-z0-9_-]+", "_", str(value)))
    frame["satellite_path"] = "stacks/" + safe_sample_ids + ".npz"
    frame = frame.join(
        pd.DataFrame(
            [stack_metadata.get((row.region, int(row.year)), {}) for row in frame.itertuples()],
            index=frame.index,
        )
    )
    frame = frame.loc[frame["processing_level"].eq("L2A")].copy()
    if frame.empty:
        raise RuntimeError(
            "No real samples have aligned yield, weather, soil, geometry, and at least two clear L2A scenes."
        )
    if frame["processing_level"].isna().any() or frame["satellite_path"].isna().any():
        raise ValueError("The real-data manifest is incomplete after source alignment.")
    manifest_columns = [
        "sample_id",
        "crop",
        "season",
        "region",
        "year",
        "yield_t_ha",
        "satellite_path",
        "processing_level",
        "reflectance_scale",
        "data_source",
        "yield_source",
        "yield_source_url",
        "district_name_lgd",
        "district_lgd_code",
        "latitude",
        "longitude",
        "geometry_source",
        "geometry_source_url",
        "geometry_year",
        "weather_rainfall_mm",
        "weather_temperature_mean_c",
        "weather_humidity_pct",
        "weather_solar_radiation_mj",
        "weather_source",
        "weather_source_url",
        "weather_period",
        "soil_phh2o_0_5cm",
        "soil_soc_0_5cm",
        "soil_clay_0_5cm",
        "soil_sand_0_5cm",
        "soil_source",
        "soil_source_url",
        "satellite_acquisition_count",
        "satellite_acquisition_dates",
        "satellite_item_ids",
        "satellite_mean_clear_fraction",
        "satellite_source",
    ]
    manifest = frame[manifest_columns].sort_values(["year", "region"]).reset_index(drop=True)
    if manifest[["sample_id", "region", "year", "yield_t_ha", "satellite_path"]].isna().any().any():
        raise ValueError("Real-data manifest has missing required sample identifiers or labels.")
    if manifest["year"].nunique() < 4:
        raise ValueError("At least four distinct crop years with real satellite stacks are required for evaluation.")
    manifest_path = raw_dir / "manifest.csv"
    manifest.to_csv(manifest_path, index=False)
    manifest.to_csv(source_dir / f"{state_slug}_rice_real_manifest_{year_min}_{year_max}.csv", index=False)
    source_report = {
        "study_area": f"{state}, India",
        "crop": "rice",
        "season": "kharif",
        "years_requested": [int(year_min), int(year_max)],
        "years_in_manifest": sorted(manifest["year"].unique().astype(int).tolist()),
        "samples": int(len(manifest)),
        "districts": int(manifest["region"].nunique()),
        "samples_by_year": {
            str(int(year)): int(count)
            for year, count in manifest.groupby("year").size().items()
        },
        "expected_matched_label_samples": int(len(labels)),
        "excluded_incomplete_satellite_samples": int(len(labels) - len(manifest)),
        "excluded_unmatched_boundary_regions": missing_region_count,
        "average_l2a_acquisitions_per_sample": float(manifest["satellite_acquisition_count"].mean()),
        "yield_source": APY_QUERY_PAGE,
        "boundary_source": "geoBoundaries current gbOpen India ADM2, boundary year 2021, ODbL 1.0",
        "weather_source": NASA_POWER_URL,
        "soil_source": "https://docs.isric.org/globaldata/soilgrids/wcs.html",
        "satellite_source": PLANETARY_COMPUTER_STAC_URL,
        "satellite_item_failures": scene_failures,
        "satellite_item_failure_count": int(len(scene_failures)),
        "forecast_timing_note": (
            "The June-November input window overlaps Punjab paddy harvesting; this is a "
            "season-end yield-estimation pilot, not a pre-harvest forecast evaluation."
        ),
        "district_level_label_note": (
            "Official district yield labels are paired with district-centroid patches; "
            "they are not parcel-level yield labels or a crop-mask-verified district mean."
        ),
    }
    (source_dir / "real_data_provenance.json").write_text(
        json.dumps(source_report, indent=2), encoding="utf-8"
    )
    return manifest, source_report


def acquire_punjab_rice_manifest(
    raw_dir="data/raw",
    apy_csv="data/raw/sources/india_punjab_rice_apy_2017_2022.csv",
    districts_geojson="data/raw/sources/india_district_boundaries_geoBoundaries_2021.geojson",
    states_geojson="data/raw/sources/india_state_boundaries_geoBoundaries_2021.geojson",
    year_min=2017,
    year_max=2022,
    patch_size=32,
    temporal_steps=6,
    workers=3,
    timeout=180,
):
    """Backward-compatible wrapper for acquiring the Punjab rice pilot."""
    return acquire_state_rice_manifest(
        state="Punjab",
        raw_dir=raw_dir,
        apy_csv=apy_csv,
        districts_geojson=districts_geojson,
        states_geojson=states_geojson,
        year_min=year_min,
        year_max=year_max,
        patch_size=patch_size,
        temporal_steps=temporal_steps,
        workers=workers,
        timeout=timeout,
    )


def normalize_apy_cli():
    parser = argparse.ArgumentParser(description="Normalize a downloaded India rice APY CSV.")
    parser.add_argument("source_csv", type=Path)
    parser.add_argument("output_csv", type=Path)
    parser.add_argument("--state", help="Optional state filter (e.g., Punjab).")
    parser.add_argument("--season", default="kharif", choices=("kharif", "rabi"))
    parser.add_argument("--year-min", type=int, default=2017)
    parser.add_argument("--year-max", type=int)
    args = parser.parse_args()
    frame = normalize_apy_rice_csv(
        args.source_csv,
        args.output_csv,
        state=args.state,
        season=args.season,
        year_min=args.year_min,
        year_max=args.year_max,
    )
    print(f"Wrote {len(frame)} real APY rice labels to {args.output_csv}")


if __name__ == "__main__":
    normalize_apy_cli()
