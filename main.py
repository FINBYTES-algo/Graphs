from flask import Flask, jsonify, request
from flask_cors import CORS
import requests
import pandas as pd
import os
import numpy as np
from pydantic import BaseModel, validator
from typing import List, Optional
from datetime import datetime, timedelta
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Create Flask app
app = Flask(__name__)

# Enable CORS for all routes
CORS(app)

# Pydantic model for stock data
class StockData(BaseModel):
    Date: str
    Open: Optional[float]
    High: Optional[float]
    Low: Optional[float]
    Close: Optional[float]
    Volume: Optional[float]
    EMA_12: Optional[float]
    EMA_26: Optional[float]
    MACD_Line: Optional[float]
    Signal_Line: Optional[float]
    Histogram: Optional[float]
    Fractal_Up: Optional[bool]
    Fractal_Down: Optional[bool]

    # Ensure no NaN values are present
    @validator('*', pre=True, allow_reuse=True)
    def replace_nan_with_none(cls, v):
        if pd.isna(v):
            return None
        return v

# Function to calculate Fractals
def calculate_fractals(data):
    # Fractal Up: Middle bar is the highest high in a 5-bar window
    data['Fractal_Up'] = (data['High'].shift(2) < data['High']) & \
                         (data['High'].shift(1) < data['High']) & \
                         (data['High'].shift(-1) < data['High']) & \
                         (data['High'].shift(-2) < data['High'])

    # Fractal Down: Middle bar is the lowest low in a 5-bar window
    data['Fractal_Down'] = (data['Low'].shift(2) > data['Low']) & \
                           (data['Low'].shift(1) > data['Low']) & \
                           (data['Low'].shift(-1) > data['Low']) & \
                           (data['Low'].shift(-2) > data['Low'])

    return data

# Function to fetch data from the external API
def fetch_data_from_api(symbol, interval='5m', period='1d'):
    base_url = "https://stock-api-331576355022.us-central1.run.app/"
    params = {
        'symbol': symbol,
        'interval': interval,
        'period': period
    }
    
    try:
        response = requests.get(base_url, params=params)
        response.raise_for_status()
        data = response.json()
        
        print(f"API Response: {data}")  # Debug: see the actual response structure
        
        # Handle different possible response structures
        if isinstance(data, dict) and 'data' in data:
            # If response has a 'data' key containing the actual data
            records = data['data']
        elif isinstance(data, list):
            # If response is directly a list
            records = data
        elif isinstance(data, dict) and 'results' in data:
            # If response has a 'results' key
            records = data['results']
        else:
            records = data
        
        # Convert to DataFrame
        df = pd.DataFrame(records)
        
        print(f"DataFrame columns: {df.columns.tolist()}")  # Debug: see column names
        
        # Check for timestamp/date columns and convert
        date_columns = ['timestamp', 'date', 'time', 'datetime']
        for col in date_columns:
            if col in df.columns:
                if col == 'timestamp' and df[col].dtype == 'int64':
                    df['Date'] = pd.to_datetime(df[col], unit='ms')
                else:
                    df['Date'] = pd.to_datetime(df[col])
                break
        else:
            # If no date column found, create one from index
            df['Date'] = df.index
        
        # Set Date as index for processing
        df.set_index('Date', inplace=True)
        
        # Map column names to expected format
        column_mapping = {
            'open': 'Open',
            'high': 'High', 
            'low': 'Low',
            'close': 'Close',
            'volume': 'Volume',
            'o': 'Open',
            'h': 'High',
            'l': 'Low',
            'c': 'Close',
            'v': 'Volume'
        }
        
        # Rename columns
        for old_col, new_col in column_mapping.items():
            if old_col in df.columns:
                df[new_col] = pd.to_numeric(df[old_col], errors='coerce')
        
        # Ensure we have the required columns
        required_columns = ['Open', 'High', 'Low', 'Close', 'Volume']
        for col in required_columns:
            if col not in df.columns:
                df[col] = np.nan
        
        return df[required_columns]
        
    except requests.exceptions.RequestException as e:
        raise Exception(f"API request failed: {str(e)}")
    except (KeyError, ValueError, TypeError) as e:
        raise Exception(f"Data parsing error: {str(e)}")

# Function to process data with technical indicators
def process_data(data):
    # Calculate MACD
    data['EMA_12'] = data['Close'].ewm(span=12, adjust=False).mean()
    data['EMA_26'] = data['Close'].ewm(span=26, adjust=False).mean()
    data['MACD_Line'] = data['EMA_12'] - data['EMA_26']
    data['Signal_Line'] = data['MACD_Line'].ewm(span=9, adjust=False).mean()
    data['Histogram'] = data['MACD_Line'] - data['Signal_Line']

    # Calculate Fractals
    data = calculate_fractals(data)

    # Reset index to move Date to a column
    data = data.reset_index()

    # Ensure column names are simple strings
    data.columns = [str(col) for col in data.columns]
    data['Date'] = data['Date'].astype(str)

    # Replace NaN values with None for JSON serialization
    data = data.replace({np.nan: None})

    return data

# Optional root route
@app.route('/')
def home():
    return "Welcome to the Stock Data API. Access data at /fractualdata?symbol=<SYMBOL>&interval=<INTERVAL>&period=<PERIOD> (e.g., /fractualdata?symbol=AAPL&interval=5m&period=1d)"

# Define API endpoint with query parameters
@app.route('/fractualdata')
def serve_data():
    # Get query parameters from the URL
    symbol = request.args.get('symbol', default='AAPL', type=str)
    interval = request.args.get('interval', default='5m', type=str)
    period = request.args.get('period', default='1d', type=str)

    # Fetch and process data with the provided parameters
    try:
        # Fetch data from external API
        raw_data = fetch_data_from_api(symbol, interval, period)
        
        # Process data with technical indicators
        processed_data = process_data(raw_data)
        
        # Validate data using Pydantic model
        validated_data = [StockData(**row).dict() for row in processed_data.to_dict(orient='records')]
        return jsonify(validated_data)
    except Exception as e:
        return jsonify({'error': str(e)}), 400

# Run the app
# Modify the main execution block at the end:
if __name__ == '__main__':
    port = int(os.environ.get('PORT', 8080))
    host = os.environ.get('HOST', '0.0.0.0')
    debug = os.environ.get('FLASK_ENV', 'production') == 'development'
    
    logger.info(f"Starting server on {host}:{port}")
    app.run(host=host, port=port, debug=debug)