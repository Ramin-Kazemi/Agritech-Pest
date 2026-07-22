"""
Data Loading and Management Module
"""

import pandas as pd
import numpy as np
from pathlib import Path
import streamlit as st
from typing import Dict, Tuple

# Get data directory path
DATA_DIR = Path(__file__).resolve().parents[2] / "data"

def _normalize_column_name(col: str) -> str:
    if not isinstance(col, str):
        return col
    value = col.strip().lower()
    if value in ["catch chart", "historical weather data", "date time"]:
        return "DateTime"
    if "number" in value and "insect" in value:
        return "Number of insects"
    if "new" in value and "catch" in value:
        return "New catches"
    if "review" in value or "reviwed" in value:
        return "Reviewed"
    if "event" in value:
        return "Event"
    if "average temperature" in value:
        return "Average Temperature"
    if "temperature range" in value:
        return "Temperature Range"
    if "average humidity" in value or "humidity" in value:
        return "Average Humidity"
    if value.startswith("unnamed"):
        return "Max Temperature"
    return col.strip()


def _find_header_row(path: Path) -> int:
    preview = pd.read_csv(path, header=None, nrows=6, dtype=str)
    for idx, row in preview.iterrows():
        values = [str(x).strip().lower() for x in row if pd.notna(x)]
        if any(v == "datetime" for v in values):
            return idx
    return 0


def _load_csv(path: Path, decimal: str = ',') -> pd.DataFrame:
    header_row = _find_header_row(path)
    df = pd.read_csv(path, header=header_row, decimal=decimal)
    df.columns = [_normalize_column_name(col) for col in df.columns]
    if 'DateTime' in df.columns:
        df = df[df['DateTime'].notna()].copy()
    return df


@st.cache_data
def load_all_data():
    """Load all CSV data files"""
    data = {}
    
    try:
        # Load capture data
        data['capture_cicalino_1'] = _load_csv(DATA_DIR / "Capture_Chart(Cicalino_1).csv")
        data['capture_cicalino_2'] = _load_csv(DATA_DIR / "Capture_Chart(Cicalino_2).csv")
        data['capture_imola_1'] = _load_csv(DATA_DIR / "Capture_Chart(Imola_1).csv")
        data['capture_imola_2'] = _load_csv(DATA_DIR / "Capture_Chart(Imola_2).csv")
        data['capture_imola_3'] = _load_csv(DATA_DIR / "Capture_Chart(Imola_3).csv")
        
        # Load weather data
        data['weather_cicalino_1'] = _load_csv(DATA_DIR / "Historical_Weather_Data(Cicalino_1).csv")
        data['weather_cicalino_2'] = _load_csv(DATA_DIR / "Historical_Weather_Data(Cicalino_2).csv")
        data['weather_imola_1'] = _load_csv(DATA_DIR / "Historical_Weather_Data(Imola_1).csv")
        data['weather_imola_2'] = _load_csv(DATA_DIR / "Historical_Weather_Data(Imola_2).csv")
        data['weather_imola_3'] = _load_csv(DATA_DIR / "Historical_Weather_Data(Imola_3).csv")
        
        # Convert datetime columns and numeric values
        for key, df in data.items():
            if 'DateTime' in df.columns:
                try:
                    df['DateTime'] = pd.to_datetime(df['DateTime'], format='%d.%m.%Y %H:%M:%S', errors='coerce')
                except Exception:
                    df['DateTime'] = pd.to_datetime(df['DateTime'], errors='coerce')

            for col in df.columns:
                if col == 'DateTime' or col == 'Reviewed' or col == 'Event':
                    continue
                df[col] = pd.to_numeric(df[col], errors='coerce')

            data[key] = df.copy()
        
        return data
    except Exception as e:
        st.error(f"Error loading data: {str(e)}\n\nData directory: {DATA_DIR}")
        return {}

@st.cache_data
def merge_capture_weather(capture_df, weather_df):
    """Merge capture and weather data"""
    capture_df = capture_df.copy()
    weather_df = weather_df.copy()
    
    # Convert datetime if needed
    if 'DateTime' in capture_df.columns:
        capture_df['DateTime'] = pd.to_datetime(capture_df['DateTime'])
    if 'DateTime' in weather_df.columns:
        weather_df['DateTime'] = pd.to_datetime(weather_df['DateTime'])
    
    # Merge on datetime
    merged = pd.merge_asof(
        capture_df.sort_values('DateTime'),
        weather_df.sort_values('DateTime'),
        on='DateTime',
        direction='nearest',
        tolerance=pd.Timedelta('1D')
    )
    
    return merged

def get_location_data(data: Dict, location: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Get capture and weather data for a specific location"""
    # Normalize location string
    location_lower = location.lower().replace(" ", "")
    
    # Map location string to data keys
    location_map = {
        "cicalino1": ("capture_cicalino_1", "weather_cicalino_1"),
        "cicalino2": ("capture_cicalino_2", "weather_cicalino_2"),
        "imola1": ("capture_imola_1", "weather_imola_1"),
        "imola2": ("capture_imola_2", "weather_imola_2"),
        "imola3": ("capture_imola_3", "weather_imola_3"),
        "cicalino": ("capture_cicalino_1", "weather_cicalino_1"),  # Default to first location
        "imola": ("capture_imola_1", "weather_imola_1"),  # Default to first location
    }
    
    # Full location names
    if "cicalino 1" in location_lower:
        return data.get('capture_cicalino_1'), data.get('weather_cicalino_1')
    elif "cicalino 2" in location_lower:
        return data.get('capture_cicalino_2'), data.get('weather_cicalino_2')
    elif "imola 1" in location_lower:
        return data.get('capture_imola_1'), data.get('weather_imola_1')
    elif "imola 2" in location_lower:
        return data.get('capture_imola_2'), data.get('weather_imola_2')
    elif "imola 3" in location_lower:
        return data.get('capture_imola_3'), data.get('weather_imola_3')
    
    # Try to look up in map
    if location_lower in location_map:
        cap_key, weather_key = location_map[location_lower]
        return data.get(cap_key), data.get(weather_key)
    
    return None, None

def get_all_locations():
    """Get list of all available locations"""
    return ["Cicalino 1", "Cicalino 2", "Imola 1", "Imola 2", "Imola 3"]

def preprocess_capture_data(df: pd.DataFrame) -> pd.DataFrame:
    """Preprocess capture data"""
    df = df.copy()
    
    # Convert datetime
    if 'DateTime' in df.columns:
        df['DateTime'] = pd.to_datetime(df['DateTime'])
    
    # Sort by datetime
    df = df.sort_values('DateTime')
    
    # Handle missing values (use ffill and bfill directly, not as method argument)
    df = df.ffill().bfill()
    
    # Extract numeric columns for insect count
    insect_cols = [col for col in df.columns if 'Number' in col or 'number' in col or 'catch' in col.lower()]
    
    return df

def preprocess_weather_data(df: pd.DataFrame) -> pd.DataFrame:
    """Preprocess weather data"""
    df = df.copy()
    
    # Convert datetime
    if 'DateTime' in df.columns:
        df['DateTime'] = pd.to_datetime(df['DateTime'])
    
    # Sort by datetime
    df = df.sort_values('DateTime')
    
    # Fill missing values
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].mean())
    
    return df

def get_summary_statistics(df: pd.DataFrame) -> Dict:
    """Get summary statistics for a dataframe"""
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    
    summary = {
        'count': len(df),
        'numeric_columns': list(numeric_cols),
        'statistics': df[numeric_cols].describe().to_dict()
    }
    
    return summary
