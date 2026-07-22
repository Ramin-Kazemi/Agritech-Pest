"""
Model Training and Prediction Module
"""

import pandas as pd
import numpy as np
import streamlit as st
from sklearn.metrics import mean_absolute_error, mean_squared_error, accuracy_score, precision_score, recall_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestClassifier
import warnings

warnings.filterwarnings('ignore')

class ModelMetrics:
    """Calculate and store model metrics"""
    
    @staticmethod
    def mae(y_true, y_pred):
        return mean_absolute_error(y_true, y_pred)
    
    @staticmethod
    def rmse(y_true, y_pred):
        return np.sqrt(mean_squared_error(y_true, y_pred))
    
    @staticmethod
    def mape(y_true, y_pred):
        return np.mean(np.abs((y_true - y_pred) / y_true)) * 100
    
    @staticmethod
    def accuracy(y_true, y_pred):
        return accuracy_score(y_true, y_pred)
    
    @staticmethod
    def precision(y_true, y_pred):
        return precision_score(y_true, y_pred, zero_division=0)
    
    @staticmethod
    def recall(y_true, y_pred):
        return recall_score(y_true, y_pred, zero_division=0)

class ARIMAModel:
    """ARIMA Model wrapper"""
    
    @staticmethod
    @st.cache_resource
    def train(data, order=(5, 1, 2)):
        try:
            from statsmodels.tsa.arima.model import ARIMA
            
            model = ARIMA(data, order=order)
            results = model.fit()
            return results
        except Exception as e:
            st.error(f"Error training ARIMA: {str(e)}")
            return None
    
    @staticmethod
    def forecast(model, steps: int):
        try:
            forecast = model.get_forecast(steps=steps)
            forecast_df = forecast.conf_int()
            forecast_df['forecast'] = forecast.predicted_mean
            return forecast_df
        except Exception as e:
            st.error(f"Error forecasting: {str(e)}")
            return None

class SARIMAModel:
    """SARIMA Model wrapper"""
    
    @staticmethod
    @st.cache_resource
    def train(data, order=(1, 1, 1), seasonal_order=(1, 1, 1, 7)):
        try:
            from statsmodels.tsa.statespace.sarimax import SARIMAX
            
            model = SARIMAX(data, order=order, seasonal_order=seasonal_order)
            results = model.fit(disp=False)
            return results
        except Exception as e:
            st.error(f"Error training SARIMA: {str(e)}")
            return None
    
    @staticmethod
    def forecast(model, steps: int):
        try:
            forecast = model.get_forecast(steps=steps)
            forecast_df = forecast.conf_int()
            forecast_df['forecast'] = forecast.predicted_mean
            return forecast_df
        except Exception as e:
            st.error(f"Error forecasting: {str(e)}")
            return None

class ARIMAXModel:
    """ARIMAX Model wrapper"""
    
    @staticmethod
    @st.cache_resource
    def train(data, exog, order=(5, 1, 2)):
        try:
            from statsmodels.tsa.arima.model import ARIMA
            
            model = ARIMA(data, exog=exog, order=order)
            results = model.fit()
            return results
        except Exception as e:
            st.error(f"Error training ARIMAX: {str(e)}")
            return None
    
    @staticmethod
    def forecast(model, steps: int, exog_future):
        try:
            forecast = model.get_forecast(steps=steps, exog=exog_future)
            forecast_df = forecast.conf_int()
            forecast_df['forecast'] = forecast.predicted_mean
            return forecast_df
        except Exception as e:
            st.error(f"Error forecasting: {str(e)}")
            return None

class SARIMAXModel:
    """SARIMAX Model wrapper"""
    
    @staticmethod
    @st.cache_resource
    def train(data, exog, order=(1, 1, 1), seasonal_order=(1, 1, 1, 7)):
        try:
            from statsmodels.tsa.statespace.sarimax import SARIMAX
            
            model = SARIMAX(data, exog=exog, order=order, seasonal_order=seasonal_order)
            results = model.fit(disp=False)
            return results
        except Exception as e:
            st.error(f"Error training SARIMAX: {str(e)}")
            return None
    
    @staticmethod
    def forecast(model, steps: int, exog_future):
        try:
            forecast = model.get_forecast(steps=steps, exog=exog_future)
            forecast_df = forecast.conf_int()
            forecast_df['forecast'] = forecast.predicted_mean
            return forecast_df
        except Exception as e:
            st.error(f"Error forecasting: {str(e)}")
            return None

class ClassificationModel:
    """Classification Model for pest detection"""
    
    @staticmethod
    @st.cache_resource
    def train(X, y):
        try:
            model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
            model.fit(X, y)
            return model
        except Exception as e:
            st.error(f"Error training classification model: {str(e)}")
            return None
    
    @staticmethod
    def predict(model, X):
        try:
            predictions = model.predict(X)
            probabilities = model.predict_proba(X)
            return predictions, probabilities
        except Exception as e:
            st.error(f"Error predicting: {str(e)}")
            return None, None

class LinearModel:
    """Linear Regression Model"""
    
    @staticmethod
    @st.cache_resource
    def train(X, y):
        try:
            model = LinearRegression()
            model.fit(X, y)
            return model
        except Exception as e:
            st.error(f"Error training linear model: {str(e)}")
            return None
    
    @staticmethod
    def predict(model, X):
        try:
            predictions = model.predict(X)
            return predictions
        except Exception as e:
            st.error(f"Error predicting: {str(e)}")
            return None

def get_model_summary(model_results):
    """Get model summary statistics"""
    try:
        summary = model_results.summary()
        return str(summary)
    except:
        return "Summary not available"

def prepare_exogenous_variables(df, weather_cols):
    """Prepare exogenous variables from dataframe"""
    exog = df[weather_cols].copy()
    exog = exog.fillna(exog.mean())
    return exog
