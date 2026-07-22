"""
Visualization and Plotting Module
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st
from datetime import datetime, timedelta

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)

def plot_time_series(df: pd.DataFrame, date_col: str, value_col: str, title: str = "Time Series"):
    """Plot time series data"""
    fig, ax = plt.subplots(figsize=(14, 6))
    
    ax.plot(df[date_col], df[value_col], linewidth=2, color='#2d5016', alpha=0.7)
    ax.fill_between(df[date_col], df[value_col], alpha=0.2, color='#2d5016')
    
    ax.set_xlabel('Date', fontsize=12, fontweight='bold')
    ax.set_ylabel(value_col, fontsize=12, fontweight='bold')
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3)
    
    plt.xticks(rotation=45)
    plt.tight_layout()
    
    return fig

def plot_distribution(df: pd.DataFrame, column: str, title: str = "Distribution"):
    """Plot distribution"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # Histogram
    ax1.hist(df[column].dropna(), bins=30, color='#667eea', alpha=0.7, edgecolor='black')
    ax1.set_xlabel(column, fontsize=11, fontweight='bold')
    ax1.set_ylabel('Frequency', fontsize=11, fontweight='bold')
    ax1.set_title(f'{column} Distribution', fontsize=12, fontweight='bold')
    ax1.grid(True, alpha=0.3)
    
    # Box plot
    ax2.boxplot(df[column].dropna(), vert=True)
    ax2.set_ylabel(column, fontsize=11, fontweight='bold')
    ax2.set_title(f'{column} Box Plot', fontsize=12, fontweight='bold')
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    return fig

def plot_correlation_heatmap(df: pd.DataFrame, title: str = "Correlation Matrix"):
    """Plot correlation heatmap"""
    numeric_df = df.select_dtypes(include=[np.number])
    
    fig, ax = plt.subplots(figsize=(10, 8))
    
    corr = numeric_df.corr()
    sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm', center=0,
                square=True, linewidths=1, cbar_kws={"shrink": 0.8}, ax=ax)
    
    ax.set_title(title, fontsize=14, fontweight='bold', pad=20)
    
    plt.tight_layout()
    
    return fig

def plot_forecast(actual: pd.Series, forecast: pd.Series, title: str = "Forecast"):
    """Plot actual vs forecast"""
    fig, ax = plt.subplots(figsize=(14, 6))
    
    ax.plot(actual.index, actual.values, 'o-', label='Actual', linewidth=2, color='#2d5016', markersize=4)
    ax.plot(forecast.index, forecast.values, 's--', label='Forecast', linewidth=2, color='#f5576c', markersize=4)
    
    ax.fill_between(actual.index, actual.values, alpha=0.2, color='#2d5016')
    ax.fill_between(forecast.index, forecast.values, alpha=0.2, color='#f5576c')
    
    ax.set_xlabel('Date', fontsize=12, fontweight='bold')
    ax.set_ylabel('Pest Count', fontsize=12, fontweight='bold')
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    
    plt.xticks(rotation=45)
    plt.tight_layout()
    
    return fig

def plot_forecast_with_confidence(dates, actual, forecast, lower, upper, title: str = "Forecast with Confidence"):
    """Plot forecast with confidence intervals"""
    fig, ax = plt.subplots(figsize=(14, 6))
    
    ax.plot(dates[:len(actual)], actual, 'o-', label='Actual', linewidth=2, color='#2d5016', markersize=4)
    ax.plot(dates[len(actual)-1:], forecast, 's--', label='Forecast', linewidth=2, color='#f5576c', markersize=4)
    ax.fill_between(dates[len(actual)-1:], lower, upper, alpha=0.2, color='#f5576c', label='95% Confidence')
    
    ax.set_xlabel('Date', fontsize=12, fontweight='bold')
    ax.set_ylabel('Pest Count', fontsize=12, fontweight='bold')
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    
    plt.xticks(rotation=45)
    plt.tight_layout()
    
    return fig

def plot_residuals(residuals: np.ndarray, title: str = "Residuals Analysis"):
    """Plot residuals analysis"""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # Time series plot
    axes[0, 0].plot(residuals, linewidth=1, color='#667eea')
    axes[0, 0].axhline(y=0, color='r', linestyle='--', alpha=0.5)
    axes[0, 0].set_xlabel('Time', fontsize=11, fontweight='bold')
    axes[0, 0].set_ylabel('Residuals', fontsize=11, fontweight='bold')
    axes[0, 0].set_title('Residuals Over Time', fontsize=12, fontweight='bold')
    axes[0, 0].grid(True, alpha=0.3)
    
    # Histogram
    axes[0, 1].hist(residuals, bins=30, color='#667eea', alpha=0.7, edgecolor='black')
    axes[0, 1].set_xlabel('Residuals', fontsize=11, fontweight='bold')
    axes[0, 1].set_ylabel('Frequency', fontsize=11, fontweight='bold')
    axes[0, 1].set_title('Distribution of Residuals', fontsize=12, fontweight='bold')
    axes[0, 1].grid(True, alpha=0.3)
    
    # Q-Q plot
    from scipy import stats
    stats.probplot(residuals, dist="norm", plot=axes[1, 0])
    axes[1, 0].set_title('Q-Q Plot', fontsize=12, fontweight='bold')
    axes[1, 0].grid(True, alpha=0.3)
    
    # ACF-like plot
    axes[1, 1].scatter(range(len(residuals)), residuals, alpha=0.6, color='#667eea')
    axes[1, 1].axhline(y=0, color='r', linestyle='--', alpha=0.5)
    axes[1, 1].set_xlabel('Index', fontsize=11, fontweight='bold')
    axes[1, 1].set_ylabel('Residuals', fontsize=11, fontweight='bold')
    axes[1, 1].set_title('Residuals Scatter Plot', fontsize=12, fontweight='bold')
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.suptitle(title, fontsize=14, fontweight='bold', y=1.00)
    plt.tight_layout()
    
    return fig

def plot_acf_pacf(data: pd.Series, lags: int = 40):
    """Plot ACF and PACF"""
    from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    plot_acf(data, lags=lags, ax=axes[0], title='Autocorrelation Function (ACF)')
    plot_pacf(data, lags=lags, ax=axes[1], title='Partial Autocorrelation Function (PACF)', method='ywm')
    
    plt.tight_layout()
    
    return fig

def plot_model_comparison(models_metrics: dict, title: str = "Model Comparison"):
    """Plot model comparison"""
    models = list(models_metrics.keys())
    metrics = {}
    
    for model, values in models_metrics.items():
        for metric, value in values.items():
            if metric not in metrics:
                metrics[metric] = []
            metrics[metric].append(value)
    
    fig, axes = plt.subplots(len(metrics), 1, figsize=(12, 4*len(metrics)))
    
    if len(metrics) == 1:
        axes = [axes]
    
    colors = ['#667eea', '#f5576c', '#f093fb', '#4facfe', '#00f2fe', '#43e97b']
    
    for idx, (metric, values) in enumerate(metrics.items()):
        axes[idx].bar(models, values, color=colors[:len(models)], alpha=0.7, edgecolor='black')
        axes[idx].set_ylabel(metric, fontsize=11, fontweight='bold')
        axes[idx].set_title(f'{metric} Comparison', fontsize=12, fontweight='bold')
        axes[idx].grid(True, alpha=0.3, axis='y')
        
        # Add value labels on bars
        for i, v in enumerate(values):
            axes[idx].text(i, v + max(values)*0.02, f'{v:.3f}', ha='center', va='bottom', fontweight='bold')
    
    plt.suptitle(title, fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    return fig

def create_metric_card(label: str, value: float, unit: str = ""):
    """Create a metric card display"""
    value_str = f"{value:.4f} {unit}" if unit else f"{value:.4f}"
    
    return f"""
    <div style="background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); 
                padding: 1rem; border-radius: 0.5rem; color: white; text-align: center;">
        <h4 style="margin: 0; font-size: 0.9rem;">{label}</h4>
        <h2 style="margin: 0.5rem 0 0 0;">{value_str}</h2>
    </div>
    """
