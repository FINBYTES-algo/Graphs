from flask import Flask, jsonify, request
from flask_cors import CORS
import pandas as pd
import os
import numpy as np
import requests
from pydantic import BaseModel, validator
from typing import List, Optional
from datetime import datetime, timedelta

# Create Flask app
app = Flask(__name__)

# Enable CORS for all routes
CORS(app)

# Pydantic model for stock data with Fractals
class StockData(BaseModel):
    Date: str
    Open: Optional[float]
    High: Optional[float]
    Low: Optional[float]
    Close: Optional[float]
    Volume: Optional[float]
    Fractal_Up: Optional[float]      # Upper fractal points
    Fractal_Down: Optional[float]    # Lower fractal points
    Fractal_Signal: Optional[str]    # Buy/Sell/Neutral signal

    @validator('*', pre=True, allow_reuse=True)
    def replace_nan_with_none(cls, v):
        if pd.isna(v):
            return None
        return v

def calculate_fractal_signal(fractal_up, fractal_down, current_price):
    """
    Generate Fractal trading signals
    """
    if fractal_up is not None and current_price > fractal_up:
        return "Buy - Breakout above upper fractal"
    elif fractal_down is not None and current_price < fractal_down:
        return "Sell - Breakdown below lower fractal"
    else:
        return "Neutral - Within fractal range"

def identify_fractals(highs, lows, period=2):
    """
    Identify fractal points in price data
    A fractal is a pattern where the middle bar has the highest high (for upper fractal)
    or lowest low (for lower fractal) compared to the specified number of bars on each side
    """
    fractal_up = []
    fractal_down = []
    
    for i in range(period, len(highs) - period):
        # Check for upper fractal (bearish reversal pattern)
        current_high = highs[i]
        is_upper_fractal = True
        
        # Check left side
        for j in range(1, period + 1):
            if highs[i - j] >= current_high:
                is_upper_fractal = False
                break
        
        # Check right side
        if is_upper_fractal:
            for j in range(1, period + 1):
                if highs[i + j] >= current_high:
                    is_upper_fractal = False
                    break
        
        # Check for lower fractal (bullish reversal pattern)
        current_low = lows[i]
        is_lower_fractal = True
        
        # Check left side
        for j in range(1, period + 1):
            if lows[i - j] <= current_low:
                is_lower_fractal = False
                break
        
        # Check right side
        if is_lower_fractal:
            for j in range(1, period + 1):
                if lows[i + j] <= current_low:
                    is_lower_fractal = False
                    break
        
        # Append results
        fractal_up.append(highs[i] if is_upper_fractal else None)
        fractal_down.append(lows[i] if is_lower_fractal else None)
    
    # Pad with None values for the beginning and end
    padding = [None] * period
    fractal_up = padding + fractal_up + padding
    fractal_down = padding + fractal_down + padding
    
    return fractal_up, fractal_down

def fetch_data_from_api(symbol, interval, start_date, end_date):
    """
    Fetch data from the new OHLC API endpoint
    """
    url = "https://ohlca-date-api-331576355022.us-central1.run.app/"
    params = {
        'symbol': symbol,
        'interval': interval,
        'start_date': start_date,
        'end_date': end_date
    }
    
    try:
        response = requests.get(url, params=params, timeout=30)
        response.raise_for_status()
        
        data = response.json()
        
        # The API returns a dictionary with a "data" key containing the list of OHLC objects
        if isinstance(data, dict) and 'data' in data and isinstance(data['data'], list):
            # Convert the list of dictionaries to DataFrame
            df = pd.DataFrame(data['data'])
            
            # Rename columns to match our expected format (lowercase to proper case)
            column_mapping = {
                'open': 'Open',
                'high': 'High',
                'low': 'Low',
                'close': 'Close',
                'volume': 'Volume',
                'date': 'Date'
            }
            df = df.rename(columns=column_mapping)
            
            # Convert date string to datetime and set as index
            df['Date'] = pd.to_datetime(df['Date'])
            df = df.set_index('Date')
            
            # Convert numeric columns to float
            numeric_columns = ['Open', 'High', 'Low', 'Close', 'Volume']
            for col in numeric_columns:
                df[col] = pd.to_numeric(df[col], errors='coerce')
            
            # Sort by date to ensure chronological order
            df = df.sort_index()
            
            return df
            
        else:
            raise ValueError("Unexpected API response format. Expected dictionary with 'data' key containing list.")
            
    except requests.exceptions.RequestException as e:
        raise Exception(f"API request failed: {str(e)}")
    except ValueError as e:
        raise Exception(f"API response parsing failed: {str(e)}")
    except Exception as e:
        raise Exception(f"Unexpected error: {str(e)}")

def calculate_fractals(data, period=2):
    """
    Calculate Fractals technical indicator
    """
    # Identify fractal points
    fractal_up, fractal_down = identify_fractals(data['High'].values, data['Low'].values, period)
    
    # Add fractal columns to dataframe
    data['Fractal_Up'] = fractal_up
    data['Fractal_Down'] = fractal_down
    
    # Generate trading signals based on current price relative to recent fractals
    signals = []
    for i in range(len(data)):
        current_close = data['Close'].iloc[i] if i < len(data) else None
        
        # Find the most recent valid fractals
        recent_up = None
        recent_down = None
        
        # Look back for the most recent valid fractals
        for j in range(min(i, 20), -1, -1):  # Look back up to 20 periods
            if recent_up is None and data['Fractal_Up'].iloc[j] is not None:
                recent_up = data['Fractal_Up'].iloc[j]
            if recent_down is None and data['Fractal_Down'].iloc[j] is not None:
                recent_down = data['Fractal_Down'].iloc[j]
            if recent_up is not None and recent_down is not None:
                break
        
        signal = calculate_fractal_signal(recent_up, recent_down, current_close)
        signals.append(signal)
    
    data['Fractal_Signal'] = signals
    
    return data

def process_data(data, fractal_period=2):
    """
    Process the data by calculating Fractals indicators
    """
    try:
        # Make sure we're working with a DataFrame
        if not isinstance(data, pd.DataFrame):
            raise ValueError("Expected DataFrame for processing")
        
        # Calculate Fractals only if we have enough data points
        if len(data) < (fractal_period * 2 + 1):
            raise ValueError(f"Insufficient data points for Fractals calculation (need at least {fractal_period * 2 + 1})")
        
        # Calculate Fractals indicators
        data = calculate_fractals(data, fractal_period)

        # Reset index to move Date to a column
        data = data.reset_index()

        # Clean column names
        data.columns = [str(col) for col in data.columns]
        data['Date'] = data['Date'].astype(str)

        # Replace NaN values with None for JSON serialization
        data = data.replace({np.nan: None})

        return data
        
    except Exception as e:
        raise Exception(f"Data processing failed: {str(e)}")

@app.route('/')
def home():
    return "Welcome to the Stock Data API with Fractals Indicator. Access data at /data?symbol=<SYMBOL>&interval=<INTERVAL>&start=<YYYY-MM-DD>&end=<YYYY-MM-DD>&period=<FRACTAL_PERIOD>(eg:/data?symbol=AAPL&interval=1d&start=2025-01-01&end=2025-03-31)"

@app.route('/data')
def serve_data():
    # Get query parameters
    symbol = request.args.get('symbol', default='AAPL', type=str)
    interval = request.args.get('interval', default='1d', type=str)
    start_date = request.args.get('start', default='2024-01-01', type=str)
    end_date = request.args.get('end', default='2024-03-31', type=str)
    fractal_period = request.args.get('period', default=2, type=int)

    # Validate parameters
    if not symbol or not interval:
        return jsonify({'error': 'Symbol and interval are required parameters'}), 400

    if fractal_period < 1:
        return jsonify({'error': 'Fractal period must be at least 1'}), 400

    try:
        datetime.strptime(start_date, '%Y-%m-%d')
        datetime.strptime(end_date, '%Y-%m-%d')
    except ValueError:
        return jsonify({'error': 'Invalid date format. Use YYYY-MM-DD'}), 400

    try:
        # Fetch data from API
        print(f"Fetching data for {symbol} from {start_date} to {end_date}")
        raw_data = fetch_data_from_api(symbol, interval, start_date, end_date)
        
        # Check if data is empty
        if raw_data.empty:
            return jsonify({'error': 'No data found for the given parameters'}), 404
        
        print(f"Successfully fetched {len(raw_data)} data points")
        
        # Process data (calculate Fractals)
        processed_data = process_data(raw_data, fractal_period)
        
        # Validate and return data
        validated_data = [StockData(**row).dict() for row in processed_data.to_dict(orient='records')]
        return jsonify(validated_data)
        
    except Exception as e:
        print(f"Error: {str(e)}")
        return jsonify({'error': str(e)}), 400

@app.route('/fractals-signals')
def fractals_signals():
    """
    Additional endpoint to get only Fractals trading signals
    """
    symbol = request.args.get('symbol', default='AAPL', type=str)
    interval = request.args.get('interval', default='1d', type=str)
    start_date = request.args.get('start', default='2024-01-01', type=str)
    end_date = request.args.get('end', default='2024-03-31', type=str)
    fractal_period = request.args.get('period', default=2, type=int)

    try:
        raw_data = fetch_data_from_api(symbol, interval, start_date, end_date)
        
        if raw_data.empty:
            return jsonify({'error': 'No data found'}), 404
        
        data_with_fractals = calculate_fractals(raw_data, fractal_period)
        data_with_fractals = data_with_fractals.reset_index()
        
        # Return only Fractals-related data and signals
        fractals_data = data_with_fractals[[
            'Date', 'Close', 'High', 'Low', 
            'Fractal_Up', 'Fractal_Down', 'Fractal_Signal'
        ]]
        fractals_data['Date'] = fractals_data['Date'].astype(str)
        fractals_data = fractals_data.replace({np.nan: None})
        
        return jsonify(fractals_data.to_dict(orient='records'))
        
    except Exception as e:
        return jsonify({'error': str(e)}), 400

@app.route('/fractals-analysis')
def fractals_analysis():
    """
    Endpoint for comprehensive Fractals analysis
    """
    symbol = request.args.get('symbol', default='AAPL', type=str)
    interval = request.args.get('interval', default='1d', type=str)
    start_date = request.args.get('start', default='2024-01-01', type=str)
    end_date = request.args.get('end', default='2024-03-31', type=str)
    fractal_period = request.args.get('period', default=2, type=int)

    try:
        raw_data = fetch_data_from_api(symbol, interval, start_date, end_date)
        
        if raw_data.empty:
            return jsonify({'error': 'No data found'}), 404
        
        data_with_fractals = calculate_fractals(raw_data, fractal_period)
        
        # Get latest signal
        latest_signal = data_with_fractals['Fractal_Signal'].iloc[-1] if not data_with_fractals.empty else None
        
        # Count signals
        signal_counts = data_with_fractals['Fractal_Signal'].value_counts().to_dict()
        
        # Count fractal points
        upper_fractals_count = data_with_fractals['Fractal_Up'].notna().sum()
        lower_fractals_count = data_with_fractals['Fractal_Down'].notna().sum()
        
        analysis = {
            'symbol': symbol,
            'fractal_period': fractal_period,
            'latest_signal': latest_signal,
            'signal_counts': signal_counts,
            'upper_fractals_count': upper_fractals_count,
            'lower_fractals_count': lower_fractals_count,
            'total_fractals': upper_fractals_count + lower_fractals_count,
            'total_data_points': len(data_with_fractals),
            'fractal_density': round((upper_fractals_count + lower_fractals_count) / len(data_with_fractals) * 100, 2)
        }
        
        return jsonify(analysis)
        
    except Exception as e:
        return jsonify({'error': str(e)}), 400

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 8080))
    app.run(host='0.0.0.0', port=port, debug=True)