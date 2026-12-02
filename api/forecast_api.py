from __future__ import annotations

import os
import json
from typing import Dict, List
from zoneinfo import ZoneInfo

import pandas as pd
from fastapi import FastAPI, Query, Response, Depends, Header, HTTPException
from fastapi.responses import JSONResponse, FileResponse
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import create_engine, text, Connection

# Import class for managing local DB
from api.db_manager import (ForecastDB, 
                            SeriesProps, 
                            TVPoint, 
                            BatchUpsertPayload)

from external_apis.entsoe_simple_api import entsoeSimpleAPI
import datetime as dt

from dotenv import load_dotenv

# Load variables found in .env to current environment
load_dotenv()

DB_PATH    = os.getenv("DB_PATH", os.path.abspath("./db/forecasts.sqlite"))
DEFAULT_TZ = os.getenv("OUTPUT_TZ", "Europe/Helsinki")
API_KEY    = os.environ["FORECAST_API_KEY"] # A secret key to authenticate API POST request. Throws an error if not found

# Define paths to website files
base_path = os.path.dirname(os.path.abspath(__file__))
index_path = os.path.join(base_path, "../index.html")
statistics_js_path = os.path.join(base_path, "../statistics-dialog.js")

api = FastAPI(title="Flip Forecast API", version="0.5.0")

# CORS only affects browsers, not direct requests from backend, scripts, etc.
api.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "https://flaireemissionforecast.github.io",
        "https://flipapi.net",
        "http://localhost"
    ],
    allow_methods=["GET", "OPTIONS"],
    allow_headers=["*"],
)

engine = create_engine(f"sqlite:///{DB_PATH}", future=True, echo=False)

def _to_json(data):
    if isinstance(data, str):
        try:
            return json.loads(data)
        except json.JSONDecodeError:
            return data
    return data

def _verify_api_key(x_api_key: str = Header(None)):
    if x_api_key != API_KEY:
        raise HTTPException(status_code=401, detail="Unauthorized request")

def _check_db_exists():
    """Check whether the database file exists before any query."""
    if not os.path.exists(DB_PATH):
        return JSONResponse(
            status_code=503,
            content={
                "error": "Forecast database not found.",
                "message": (
                    "The forecast database does not exist yet. "
                    "It is created by the model when saving results. "
                    "Please run the forecast model or data writer first."
                ),
            },
        )
    return None

def _iso_map(rows, tz: ZoneInfo) -> Dict[str, float]:
    out = {}
    for ts, val in rows:
        # Parse UTC Naive DB timestamps as UTC aware
        ts_utc = pd.Timestamp(ts, tz="UTC")
        # Convert to requested timezone which shifts the times accordingly
        ts_tz = ts_utc.tz_convert(tz)
        out[ts_tz.isoformat()] = round(float(val), 2)
    return out

def _convert_local_ts_to_utc(ts_str : str, tzinfo : ZoneInfo) -> pd.Timestamp:
    # Parse UTC Naive DB timestamps as UTC aware
    ts = pd.Timestamp(ts_str, tz=tzinfo)
    return ts.tz_convert("UTC")

def _convert_utc_ts_to_local(ts_str : str, tzinfo : ZoneInfo) -> pd.Timestamp:
    # Parse UTC Naive DB timestamps as UTC aware
    ts = pd.Timestamp(ts_str, tz="UTC")
    return ts.tz_convert(tzinfo)

def _normalize_datetime_str(dt_value : str | dt.datetime, tz : ZoneInfo) -> dt.datetime:
    timestamp = pd.Timestamp(dt_value)

    if timestamp.tz is None:
        timestamp = timestamp.tz_localize(
            tz,
            ambiguous="raise",
            nonexistent="raise"
        )
    else:
        timestamp = timestamp.tz_convert(tz)

    return timestamp.to_pydatetime()


def _get_metrics(run_id : str, conn : Connection):
    m = conn.execute(text("SELECT metrics_json FROM metrics WHERE run_id=:r"), {"r": run_id}).mappings().first()
    metrics = {}
    if m:
        val = m["metrics_json"]
        # JSON data is stored as str in SQLite
        if isinstance(val, str):
            try:
                metrics = json.loads(val)
            except json.JSONDecodeError:
                metrics = {}
        # Other DBs such as PostgreSQL and MySQL support JSON natively
        elif isinstance(val, dict):
            metrics = val

    return metrics

def _parse_simple_delta(s : str):
    """
    Interprets many offset strings as Timedeltas. Not calendar aware and year and month are approximate:
    - in (str): "1Y", "6M", "90D", "48H", "30min", etc.
    - out (Timedelta): 365 days, 180 days, 90 days, 48 hours, 30 min, etc.

    It is also possible to use ISO 8601 duration strings (e.g. \"P2W2D3H\").

    https://pandas.pydata.org/docs/user_guide/timedeltas.html#parsing
    """
    YEARS  = 365
    MONTHS = 30

    s = s.strip().upper()

    if s.startswith("P"):
        # Parse as ISO8601 duration string
        return pd.Timedelta(s)

    if s.endswith("Y"):
        return pd.Timedelta(days=int(s[:-1]) * YEARS)

    if s.endswith("M") and not s.endswith("MS"):
        return pd.Timedelta(days=int(s[:-1]) * MONTHS)

    return pd.Timedelta(s)

def _get_history_data_by_datetime_range(conn, series_key, history_start, history_end):
    # Fetch historical observations for the requested history window
    return conn.execute(
            text("""
                SELECT timestamp, value FROM observations
                WHERE series_key=:k AND kind='history'
                AND timestamp >= :a AND timestamp < :b
                ORDER BY timestamp
                """),
            {"k": series_key, "a": history_start, "b": history_end},
        ).all()

def _get_forecast_data_by_run_id(conn, series_key, run_id):
    # Fetch forecast observations for the selected run
    return conn.execute(
            text("""
                SELECT timestamp, value FROM observations
                WHERE series_key=:k AND kind='forecast' AND run_id=:r
                ORDER BY timestamp
                """),
            {"k": series_key, "r": run_id},
        ).all()

def _get_forecast_payload(series, run, hist_rows, fc_rows, metrics, tzinfo, run_id=None):
    """
    Build the standard forecast payload dict used by the endpoints.
    """

    # Convert timestamps from UTC to requested timezone
    forecast_start_tz = _convert_utc_ts_to_local(run["forecast_start"], tzinfo).replace(microsecond=0)
    generated_at_tz   = _convert_utc_ts_to_local(run["created_at"],     tzinfo).replace(microsecond=0)

    return {
        "metadata": {
            "name"           : _to_json(series["name"]),
            "unit"           : _to_json(series["unit"]),
            "source"         : _to_json(series["source"]),
            "description"    : _to_json(series["description"]),
            "region"         : series["region"],
            "frequency"      : series["frequency"],
            "run_id"         : run_id or run.get("run_id"),
            "forecast_start" : forecast_start_tz.isoformat(),
            "generated_at"   : generated_at_tz.isoformat(),
        },
        "data": {
            "history"  : _iso_map(hist_rows, tzinfo),
            "forecast" : _iso_map(fc_rows,   tzinfo),
        },
        "metrics" : metrics or {},
    }

def _get_history_payload(series, hist_rows, tzinfo):
    """
    Build the standard history payload dict used by the endpoints.
    """

    return {
        "metadata": {
            "name"        : _to_json(series["name"]),
            "unit"        : _to_json(series["unit"]),
            "source"      : _to_json(series["source"]),
            "description" : _to_json(series["description"]),
            "region"      : series["region"],
            "frequency"   : series["frequency"],
        },
        "data": {
            "history"  : _iso_map(hist_rows, tzinfo),
        },
    }

def _df_to_tv_dict(df : pd.DataFrame) -> dict:
    """
    Convert DF to compact datetime-value dictionary (assumes values are in the first column)
    """
    return (
        {
            timestamp.isoformat(): float(value)
            for timestamp, value in df.iloc[:, 0].items()
        }
        if df is not None
        else {}
    )

############################
### API Endpoint Methods ###
############################
@api.get("/forecast")
def forecast(
    response    : Response,
    series_key  : str = Query(..., description="Always required, e.g. 'consumption_emissions'"),
    date        : str = Query(..., description="The date for which latest forecast is queried by creation date (e.g. '2025-06-15')"),
    history_len : str | None = Query(default="1W", description="Desired amount of history to query with the forecast in Pandas offset alias format (e.g. '1W' for one week)"),
    tz          : str = Query(default=DEFAULT_TZ,  description=f"Desired timezone of the query output, defaults to {DEFAULT_TZ}"),
    run_id      : str | None = Query(default=None, description="Forecast run UUID for requesting a specific run results")
    ):
    """
    Returns latest available forecast for a certain date with defined amount of historical data.
    """
    # Check that the database exists, inform user if it does not
    warn = _check_db_exists()
    if warn:
        return warn
    
    # Prepare timezone info
    tzinfo = ZoneInfo(tz)

    with engine.begin() as conn:
        series = conn.execute(text("SELECT * FROM series WHERE series_key=:k"), {"k": series_key}).mappings().first()
        if not series:
            return {"error": f"series_key '{series_key}' not found"}

        # Determine which run to use: explicit run_id > date cutoff
        if run_id:
            run = conn.execute(
                text("SELECT * FROM runs WHERE run_id=:r AND series_key=:k"),
                {"r": run_id, "k": series_key},
            ).mappings().first()
        elif date:
            # Convert timestamp to database compatible format
            utc_ts = _convert_local_ts_to_utc(date, tzinfo)

            # Use the whole day (00:00:00 .. < next day 00:00:00) in requested tz
            day_start = utc_ts.normalize()
            day_end   = day_start + pd.Timedelta(days=1)

            # Convert to UTC for DB comparison (DB stores timestamps in UTC ISO format)
            day_start_utc = ForecastDB._set_db_utc_ts(day_start)
            day_end_utc   = ForecastDB._set_db_utc_ts(day_end)

            run = conn.execute(
                text("""
                    SELECT *
                    FROM runs
                    WHERE series_key = :k
                      AND forecast_start >= :a
                      AND forecast_start <  :b
                    ORDER BY created_at DESC
                    LIMIT 1
                    """),
                {"k": series_key, "a": day_start_utc, "b": day_end_utc},
            ).mappings().first()

            if not run:
                return {"error": f"No forecast run found for date '{date}'"}

            run_id = run["run_id"]
        else:
            return {"error": "Either run_id or date parameter must be provided"}

        # Parse requested history length
        try:
            history_offset = _parse_simple_delta(history_len)
        except Exception as e:
            raise ValueError(f"Cannot parse history string '{history_len}' to Timedelta") from e

        # Calculate start datetimes for historical and forecast data
        forecast_start_utc = pd.Timestamp(run["forecast_start"])
        history_start_utc  = forecast_start_utc - history_offset

        # Convert timestamps to ISO format for DB queries
        forecast_start_utc = ForecastDB._set_db_utc_ts(forecast_start_utc)
        history_start_utc  = ForecastDB._set_db_utc_ts(history_start_utc)

        # Get historical and forecast data from the DB with date range and run ID
        hist_rows = _get_history_data_by_datetime_range(conn, series_key, history_start_utc, forecast_start_utc)        
        fc_rows   = _get_forecast_data_by_run_id(conn, series_key, run_id)

        metrics = {}
        if run_id:
            metrics = _get_metrics(run_id, conn)

    # Build forecast JSON payload
    payload = _get_forecast_payload(series, run, hist_rows, fc_rows, 
                                    metrics, tzinfo, run_id)
    
    # Add response header to indicate the payload should not be cached
    response.headers["Cache-Control"] = "no-store, no-cache, max-age=0"

    return payload

@api.get("/forecast/latest")
def latest_forecast(
    response    : Response,
    series_key : str = Query(..., description="Always required, e.g. 'consumption_emissions'"),
    history_len: str | None = Query(default="1W", description="Desired amount of history to query with the forecast in Pandas offset alias format (e.g. '1W' for one week)"),
    tz         : str = Query(default=DEFAULT_TZ,  description=f"Desired timezone of the query output, defaults to {DEFAULT_TZ}"),
    run_id     : str | None = Query(default=None, description="Forecast run UUID for requesting a specific run results")
    ):
    """
    Returns latest available forecast with defined amount of historical data.
    """

    # Check that the database exists, inform user if it does not
    warn = _check_db_exists()
    if warn:
        return warn
    
    # Prepare timezone info
    tzinfo = ZoneInfo(tz)

    # Find start date for the query i.e. the start date of the latest forecast run series
    with engine.begin() as conn:
        series = conn.execute(text("SELECT * FROM series WHERE series_key=:k"), {"k": series_key}).mappings().first()
        if not series:
            return {"error": f"series_key '{series_key}' not found"}
        
        # Fetch the latest run to determine forecast start time
        if run_id:
            run = conn.execute(
                text("""
                    SELECT *
                    FROM runs
                    WHERE run_id = :r AND series_key = :k
                    """),
                {"r": run_id, "k": series_key},
            ).mappings().first()
        else:
            run = conn.execute(
                # Always get the latest run, break ties with forecast start time and then creation time
                text("""
                    SELECT *
                    FROM runs
                    WHERE series_key = :k
                    ORDER BY forecast_start DESC,
                             created_at DESC
                    LIMIT 1
                    """),
                {"k": series_key},
            ).mappings().first()

            # Set run ID
            run_id = run["run_id"]

        # Determine history start time based on requested history duration
        try:
            history_offset = _parse_simple_delta(history_len)
        except Exception as e:
            raise ValueError(f"Cannot parse history string '{history_len}' to Timedelta: {e}")

        # Calculate start datetimes for historical and forecast data
        forecast_start_utc = pd.Timestamp(run["forecast_start"])
        history_start_utc  = forecast_start_utc - history_offset

        # Convert timestamps to ISO format for DB queries
        forecast_start_utc = ForecastDB._set_db_utc_ts(forecast_start_utc)
        history_start_utc  = ForecastDB._set_db_utc_ts(history_start_utc)

        # Get historical and forecast data from the DB with date range and run ID
        hist_rows = _get_history_data_by_datetime_range(conn, series_key, history_start_utc, forecast_start_utc)
        fc_rows   = _get_forecast_data_by_run_id(conn, series_key, run_id)

        metrics = {}
        if run_id:
            metrics = _get_metrics(run_id, conn)

    # Build forecast JSON payload
    payload = _get_forecast_payload(series, run, hist_rows, fc_rows, 
                                    metrics, tzinfo, run_id)
    
    # Add response header to indicate the payload should not be cached
    response.headers["Cache-Control"] = "no-store, no-cache, max-age=0"

    return payload

@api.get("/history")
def history(
    response    : Response,
    series_key  : str = Query(..., description="Always required, e.g. 'consumption_emissions'"),
    date_from   : str = Query(..., description="The date beginning form which to fetch historical data (e.g. '2026-01-02')"),
    date_to     : str = Query(..., description="The non-inclusive date until which historical data is fetched (e.g. '2025-06-15')"),
    tz          : str = Query(default=DEFAULT_TZ,  description=f"Desired timezone of the query output, defaults to {DEFAULT_TZ}"),
    ):
    """
    Returns historical observational data if available in the requested period.
    """
    # Check that the database exists, inform user if it does not
    warn = _check_db_exists()
    if warn:
        return warn
    
    # Prepare timezone info
    tzinfo = ZoneInfo(tz)

    # Convert input datetimes to timezone-aware Timestamps
    from_utc_ts = _convert_local_ts_to_utc(date_from, tzinfo)
    to_utc_ts   = _convert_local_ts_to_utc(date_to, tzinfo)

    # Convert timestamps to ISO UTC format for DB queries
    from_utc_str = ForecastDB._set_db_utc_ts(from_utc_ts)
    to_utc_str   = ForecastDB._set_db_utc_ts(to_utc_ts)

    with engine.begin() as conn:
        # Get series metadata
        series = conn.execute(text("SELECT * FROM series WHERE series_key=:k"), {"k": series_key}).mappings().first()
        if not series:
            return {"error": f"series_key '{series_key}' not found"}
        
        # Get historical data for the requested date range
        hist_rows = _get_history_data_by_datetime_range(conn, series_key, from_utc_str, to_utc_str)

    payload = _get_history_payload(series, hist_rows, tzinfo)

    # Add response header to indicate the payload should not be cached
    response.headers["Cache-Control"] = "no-store, no-cache, max-age=0"

    return payload

@api.get("/info")
def info(
    response : Response
    ):
    """
    Returns metadata about the available forecast series and database structure.
    """
    warn = _check_db_exists()
    if warn:
        return warn
    with engine.begin() as conn:
        # Get all available series
        raw_series = conn.execute(text("SELECT * FROM series")).mappings().all()

        series_list = []
        for s in raw_series:
            # Convert possible JSON fields to dicts
            series_list.append({
                "series_key":  s["series_key"],
                "name":        _to_json(s["name"]),
                "unit":        _to_json(s["unit"]),
                "source":      _to_json(s["source"]),
                "description": _to_json(s["description"]),
                "region":      s["region"],
                "frequency":   s["frequency"],
            })

        # Get number of runs per series
        runs_list = []
        hist_list = []
        for s in series_list:
            run_count = conn.execute(
                text("SELECT COUNT(*) AS run_count FROM runs WHERE series_key=:k"),
                {"k": s["series_key"]},
                ).mappings().first()
            
            runs_list.append({
                "series_key": s["series_key"],
                "run_count" : run_count["run_count"] if run_count else 0,
            })

            # Get historical data availability info per series
            hist_info = conn.execute(
                text("""
                    SELECT 
                        MIN(timestamp) AS start_time,
                        MAX(timestamp) AS end_time,
                        COUNT(*) AS observation_count
                    FROM observations
                    WHERE series_key=:k AND kind='history'
                    """),
                {"k": s["series_key"]},
            ).mappings().first()

            # Convert from iso format to local timezone for better readability
            if hist_info and hist_info["start_time"] and hist_info["end_time"]:
                hist_info_start_tz = _convert_utc_ts_to_local(hist_info["start_time"], ZoneInfo(DEFAULT_TZ))
                hist_info_end_tz   = _convert_utc_ts_to_local(hist_info["end_time"],   ZoneInfo(DEFAULT_TZ))

            hist_list.append({
                "series_key"    : s["series_key"],
                "history_start" : hist_info_start_tz.isoformat(),
                "history_end"   : hist_info_end_tz.isoformat(),
                "history_count" : hist_info["observation_count"],
            })

    payload = {
        "message": "Forecast database information",
        "series" : series_list,
        "runs"   : runs_list,
        "history": hist_list,
        }
    
    # Add response header to indicate the payload should not be cached
    response.headers["Cache-Control"] = "no-store, no-cache, max-age=0"

    return payload

@api.get("/status")
def status(
    response : Response
    ):
    """
    Check that the database exists, inform user if it does not
    """
    warn = _check_db_exists()
    if warn:
        return warn
    
    # Add response header to indicate the payload should not be cached
    response.headers["Cache-Control"] = "no-store, no-cache, max-age=0"
    
    return {"message" : f"Database OK, found from: {DB_PATH}"}

################################################
### Upsert incoming POST request to local DB ###
################################################
@api.post("/db/batch_upsert", 
          dependencies=[Depends(_verify_api_key)], 
          include_in_schema=False)
# Utilize pydantic data classes for data and type validation
def batch_upsert(payload: BatchUpsertPayload):
    # Recreate SeriesProps
    props = SeriesProps(
        series_key=payload.series.series_key,
        name=payload.series.name,
        unit=payload.series.unit,
        region=payload.series.region,
        source=payload.series.source,
        description=payload.series.description,
        frequency=payload.series.frequency,
    )

    db = ForecastDB(db_path=DB_PATH, props=props)

    # Recreate DataFrames
    def to_df(points: List[TVPoint]) -> pd.DataFrame:
        if not points:
            return pd.DataFrame(columns=["timestamp", "value"])
        return pd.DataFrame(
            {"timestamp" : ts,
             "value"     : val}
            for ts, val in ((p.timestamp, p.value) for p in points)
        )

    history_df  = to_df(payload.history)
    forecast_df = to_df(payload.forecast)

    # Upsert history + prune + forecast + metrics
    if not history_df.empty:
        db.write_history(history_df, input_tz="UTC")
        db.prune_history(payload.properties.get("history_prune_age", "1Y"))

    created_at = payload.properties.get("created_at")
    if created_at is not None:
        created_at = pd.Timestamp(created_at)

    if not forecast_df.empty:
        run_id = db.write_forecast(
            forecast_df,
            payload.properties.get("run_id", None),
            payload.metrics or {},
            payload.properties.get("forecast_horizon", len(forecast_df)),
            created_at # TODO: Include created_at in the payload?
        )

    return {"status": "ok", "run_id": run_id}

################################################
### Enpoints interacting with external APIs  ###
################################################
@api.get("/spotprice/latest")
def latest_spotprice(
    response     : Response,
    bidding_zone : str = Query(default='FI', description="Bidding zone for which to retrieve latest available spot prices, default is 'FI'"),
    query_hours  : int = Query(default=24, description="Define number of hours to query for the latest available day-ahead spot prices, defaults to 24 hours."),
    history_len  : str | None = Query(default=None, description="Desired amount of history to query with the prices in Pandas offset alias format (e.g. '1W' for one week)"),
    tz           : str = Query(default=DEFAULT_TZ,  description=f"Desired timezone of the query output, defaults to {DEFAULT_TZ}"),
    ):
    """
    Returns the N latest available day-ahead spot price values (default 24) for the specified bidding zone. 
    Can optionally be configured to include custom amount of historical values within the same response.
    """
    # Init timezone information object
    zoneinfo = ZoneInfo(tz)

    # Init the API to correct timezone
    API = entsoeSimpleAPI(tz)

    # Set datetime to current time and date
    now = dt.datetime.now(zoneinfo)

    # Init response to none for possible zero responses (ENTSO-E API issues etc.)
    spot_fc_df = None

    # Check if day-ahead spot prices are available i.e. is the current time past 14:30 (high chance they are)
    check = now.replace(hour=14, minute=30, second=0, microsecond=0)

    # Check if past 14:30 for today, if not, adjust query on day backwards 
    # for the latest available DA prices i.e. yesterdays prices for today
    if now < check:
        now     -= dt.timedelta(days=1)
        fallback = True
    else:
        fallback = False

    # Query day-ahead spot prices from the ENTSO-E API
    spot_fc_df = API.get_day_ahead_spot_prices(now, query_hours, bidding_zone)

    # BUG: With inclusive end, the query can result in 25 hours also!
    if spot_fc_df.empty or spot_fc_df is None:
        msg = "There was an issue fetching day-ahead spot prices, try again later (sleep 5 min)"
        spot_fc_df = None
    elif fallback:
        msg = f"Returning day-ahead spot prices from yesterday as tomorrow's prices are not yet available at query time: {now:%H:%M:%S}"
    else:
        msg = f"Day-ahead spot prices available for tomorrow at query time: {now:%H:%M:%S}"

    # Get historical data, if history length is not None
    spot_obs_df = None
    if history_len is not None:
        # Determine history start time based on requested history duration
        try:
            history_offset = _parse_simple_delta(history_len)
        except Exception as e:
            raise ValueError(f"Cannot parse history string '{history_len}' to Timedelta: {e}")

        # Calculate from and to dates for historical data, use date() to align day boundary with forecast
        end   = now.date() + dt.timedelta(days=1) # Make end date inclusive (ENTSO-E API is end exclusive)
        start = end - history_offset

        # Query historical spot prices
        spot_obs_df = API.get_range_spot_prices(start, end, bidding_zone)

        # Calculate expected query length in complete hours
        query_hours = int((end - start).total_seconds() // 3600)

        # Check response
        if spot_obs_df.empty or len(spot_obs_df) != query_hours:
            msg = "There was an issue fetching historical spot prices, try again later (sleep 5 min)"

    # Convert DF to compact datetime-value dictionary
    forecast = _df_to_tv_dict(spot_fc_df) 
    history  = _df_to_tv_dict(spot_obs_df)

    payload = {
                "metadata": {
                    "message"        : msg,
                    "bidding_zone"   : bidding_zone,
                    "forecast_avail" : bool(forecast),
                    "history_avail"  : bool(history),
                    "query_time"     : now.isoformat(),
                },
                "data": {
                    "history"  : history,
                    "forecast" : forecast
                }
            }

    # Add response header to indicate the payload should not be cached
    response.headers["Cache-Control"] = "no-store, no-cache, max-age=0"

    return payload

@api.get("/spotprice/range")
def spotprice_range(
    response     : Response,
    bidding_zone : str = Query(default='FI', description="Bidding zone for which to retrieve latest available spot prices, default is 'FI'"),
    date_from    : str = Query(..., description="Inclusive start from date for a specific spot-price range. Has to follow ISO 8601 format (e.g. '2026-11-05T12:00')."),
    date_to      : str = Query(..., description="Inclusive ending to date for a specific spot-price range. Has to follow ISO 8601 format (e.g. '2026-11-11T12:00')."),
    tz           : str = Query(default=DEFAULT_TZ,  description=f"Desired timezone of the query output, defaults to {DEFAULT_TZ}"),
    ):
    """
    Returns the latest available day-ahead spot prices for the requested bidding zone and date range. 
    If the requested range extends beyond currently published day-ahead prices, 
    data is returned up to the latest available date.
    """
    # Init timezone information object
    zoneinfo = ZoneInfo(tz)

    # Convert date strings to timezone aware datetime objects
    start_date = _normalize_datetime_str(date_from, zoneinfo)
    end_date   = _normalize_datetime_str(date_to,   zoneinfo)

    # Create a current time object in the same timezone
    now   = dt.datetime.now(zoneinfo)
    check = now.replace(hour=14, minute=30, second=0, microsecond=0)

    # Check date range validity
    if start_date is None or end_date is None or end_date <= start_date:
        raise HTTPException(
            status_code=422,
            detail="Valid start_date and end_date must be supplied together with a sensible range."
            )

    # Init the API to correct timezone
    API = entsoeSimpleAPI(tz)

    # Init response to none for possible zero responses (ENTSO-E API issues etc.)
    spot_obs_df = None
    spot_fc_df  = None

    # The history/forecast boundary in principle is always tomorrow
    forecast_start = dt.datetime.combine(now.date() + dt.timedelta(days=1), dt.time.min, zoneinfo)

    # Determine the history/forecast boundary and maximum availability of day-ahead values
    if now > check:
        max_end_date = forecast_start + dt.timedelta(days=1)
    else:
        max_end_date = forecast_start

    # Determine if the requested range extends into the future and if day-ahead prices are available
    forecast_requested = now > check and end_date > forecast_start

    # If a forecast is requested, the inclusive end date of the query must be adjusted to avoid overlap with forecast query start date
    if forecast_requested:
        obs_end = min(end_date, forecast_start - dt.timedelta(seconds=1))
    else:
        obs_end = min(end_date, forecast_start)

    # Query historical/observed spot prices up to the forecast boundary or defined end_date (whichever is earlier)
    spot_obs_df = API.get_range_spot_prices(start_date, obs_end, bidding_zone)
    msg = f"Historical day-ahead spot prices available for query range {start_date} -> {obs_end}"

    # Query forecast spot prices if the requested range extends into the future and they are available
    if forecast_requested:
        # BUG: Something here messes up the query and it SOMETIMES is left one hour short??
        fc_end     = min(end_date, max_end_date)
        spot_fc_df = API.get_range_spot_prices(forecast_start, fc_end, bidding_zone)
        msg = f"Historical and future day-ahead spot prices available for query range {start_date} -> {fc_end}"

    # Convert DF to compact datetime-value dictionary
    forecast = _df_to_tv_dict(spot_fc_df) 
    history  = _df_to_tv_dict(spot_obs_df)

    # Get query time in defined timezone
    query_time = now.replace(microsecond=0).isoformat()

    payload = {
                "metadata": {
                    "message"        : msg,
                    "bidding_zone"   : bidding_zone,
                    "forecast_avail" : bool(forecast),
                    "history_avail"  : bool(history),
                    "query_time"     : query_time,
                },
                "data": {
                    "history"  : history,
                    "forecast" : forecast
                }
            }

    # Add response header to indicate the payload should not be cached
    response.headers["Cache-Control"] = "no-store, no-cache, max-age=0"

    return payload

# Serve website from root
@api.get("/")
def serve_website():
    return FileResponse(index_path)

# Serve Statistics dialog module
@api.get("/statistics-dialog.js")
def serve_statistics_dialog_js():
    return FileResponse(
        statistics_js_path,
        media_type="application/javascript"
    )

# For browsers
@api.get("/favicon.ico")
async def favicon():
    return FileResponse("static/icons8-database-view-cute-color-96.png")

if __name__ == "__main__":
    # Use test client for offline debugging, requires httpx package
    from fastapi.testclient import TestClient
    from pathlib import Path

    # Set path to test database
    DB_PATH = Path(os.getenv("DB_PATH", os.path.abspath("./test_db/forecasts.sqlite")))

    # Recreate module-level engine so it uses the test DB_PATH
    engine = create_engine(f"sqlite:///{DB_PATH}", future=True, echo=False)

    # Set test API key
    API_KEY = "test1234"

    client = TestClient(api)

    def test_batch_upsert_direct(strip_run_id = False):
        with open('test_data/test_payload.json', "r") as data:
            json_payload = dict(json.load(data))

        # Remove run ID from payload to se if batch upsert still functions as intended i.e. creates a run ID
        if strip_run_id:
            json_payload['properties'].update({"run_id" : ""})

        # Convert to pydantic data model manually. FastAPI does this automatically if POST endpoint is used
        payload = BatchUpsertPayload.model_validate(json_payload)

        # Call upsert method directly
        result = batch_upsert(payload)

        # Check if result OK
        assert result["status"] == "ok" and result["run_id"] is not None

    def test_batch_upsert_post():
        with open('test_data/test_payload.json', "r") as data:
            json_payload = json.load(data)

        # Call POST method for upsert, send JSON body and include API key header expected by the endpoint
        response = client.post("/db/batch_upsert", json=json_payload, headers={"Content-Type": "application/json",
                                                                               "x-api-key": API_KEY})
        assert response.status_code == 200

    def test_latest_forecast():
        response = client.get("/forecast/latest", params={"series_key": "consumption_emissions"})
        assert response.status_code == 200

    def test_forecast():
        response = client.get("/forecast/", params={"series_key" : "consumption_emissions",
                                                    "date"       : "2026-02-09"})
        assert response.status_code == 200

    def test_history():
        response = client.get("/history", params={"series_key" : "consumption_emissions",
                                                  "date_from"  : "2026-01-19",
                                                  "date_to"    : "2026-01-19"})
        assert response.status_code == 200

    def test_info():
        response = client.get("/info")
        assert response.status_code == 200

    def test_latest_spot():
        response = client.get("/spotprice/latest", params={"bidding_zone" : "FI",
                                                           "query_hours"  : "24"})
        assert response.status_code == 200

        response = client.get("/spotprice/latest", params={"bidding_zone" : "FI",
                                                           "query_hours"  : "24",
                                                           "history_len"  : "2D"})
        assert response.status_code == 200

    def test_range_spot():
        # Past range, historical DA spot values only
        now_date  = dt.datetime.now().date()
        from_date = lambda now: now - dt.timedelta(days=7)
        to_str    = now_date.isoformat()
        from_str  = from_date(now_date).isoformat()

        response = client.get("/spotprice/range", params={"bidding_zone" : "FI",
                                                          "date_from"    : from_str,
                                                          "date_to"      : to_str})
        assert response.status_code == 200

        # Current range, DA spot values available from yesterdays day-ahead forecast
        now_date += dt.timedelta(days=1)
        to_str    = now_date.isoformat()
        from_str  = from_date(now_date).isoformat()

        response = client.get("/spotprice/range", params={"bidding_zone" : "FI",
                                                          "date_from"    : from_str,
                                                          "date_to"      : to_str})
        assert response.status_code == 200

        # Partial Future range, DA spot values might be available if it is past ~14:30 
        # and query dates have specific hours
        to_str    = now_date.isoformat() + "T15:00:00"
        from_str  = from_date(now_date).isoformat() + "T14:00:00"

        response = client.get("/spotprice/range", params={"bidding_zone" : "FI",
                                                          "date_from"    : from_str,
                                                          "date_to"      : to_str})
        assert response.status_code == 200

        # Full future range, DA spot values might be available if it is past ~14:30
        now_date += dt.timedelta(days=1)
        to_str    = now_date.isoformat()
        from_str  = from_date(now_date).isoformat()

        response = client.get("/spotprice/range", params={"bidding_zone" : "FI",
                                                          "date_from"    : from_str,
                                                          "date_to"      : to_str})
        assert response.status_code == 200

        # Future range, DA spot values will not be available, request max date must saturate
        now_date += dt.timedelta(days=1)
        to_str    = now_date.isoformat()
        from_str  = from_date(now_date).isoformat()

        response = client.get("/spotprice/range", params={"bidding_zone" : "FI",
                                                          "date_from"    : from_str,
                                                          "date_to"      : to_str})
        assert response.status_code == 200

    try:
        test_batch_upsert_post()
        test_batch_upsert_direct(False)
        test_batch_upsert_direct(True)
        test_latest_forecast()
        test_forecast()
        test_history()
        test_info()
        test_latest_spot()
        test_range_spot()
    except Exception as e:
        raise RuntimeError(f"One or more database API tests failed") from e
    finally:
        # Remove created test database
        import glob

        for p in glob.glob(f'{DB_PATH}*'):
            if os.path.isfile(p):
                os.remove(p)

        # Remove test DB dir if it exists
        if DB_PATH.parent.exists():
            DB_PATH.parent.rmdir()

        print("[DONE] All database and API tests passed successfully!")