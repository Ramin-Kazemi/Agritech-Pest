"""Classification Model Page"""
import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from utils.data_loader import load_all_data, get_location_data, preprocess_capture_data, preprocess_weather_data, merge_capture_weather
from utils.visualization import plot_correlation_heatmap, create_metric_card
from utils.models import ClassificationModel, ModelMetrics

def render():
    st.title("🤖 Classification Model")
    
    st.markdown("""
    <div class="info-box">
        Binary Classification model for detecting new pest catches. This model helps identify whether new catches occurred or not.
    </div>
    """, unsafe_allow_html=True)
    
    # Load data
    data = load_all_data()
    
    if not data:
        st.error("Unable to load data")
        return
    
    st.header("📍 Select Location")
    location = st.selectbox("Choose location", ["Cicalino 1", "Cicalino 2", "Imola 1", "Imola 2", "Imola 3"], key="class_loc")
    
    capture_df, weather_df = get_location_data(data, location)
    
    if capture_df is None:
        st.error("Could not load data")
        return
    
    # Preprocess
    capture_df = preprocess_capture_data(capture_df)
    weather_df = preprocess_weather_data(weather_df)
    
    # Merge data
    merged_df = merge_capture_weather(capture_df, weather_df)
    
    # Prepare features and target
    st.header("📊 Feature Engineering")
    
    # Check for target variable (new catches)
    target_cols = [col for col in merged_df.columns if 'new' in col.lower() or 'catch' in col.lower()]
    
    if not target_cols:
        st.warning("No target variable found. Creating binary target based on insect count threshold.")
        numeric_cols = merged_df.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) > 0:
            threshold = merged_df[numeric_cols[0]].median()
            merged_df['target'] = (merged_df[numeric_cols[0]] > threshold).astype(int)
            target_col = 'target'
        else:
            st.error("No numeric columns found")
            return
    else:
        target_col = target_cols[0]
        merged_df[target_col] = (merged_df[target_col] > 0).astype(int)
    
    # Select features
    numeric_cols = merged_df.select_dtypes(include=[np.number]).columns.tolist()
    if target_col in numeric_cols:
        numeric_cols.remove(target_col)
    
    if not numeric_cols:
        st.error("No numeric features available")
        return
    
    st.write(f"**Target Variable:** {target_col}")
    st.write(f"**Features:** {len(numeric_cols)}")
    st.dataframe(merged_df[[target_col] + numeric_cols].describe())
    
    # Model configuration
    st.header("⚙️ Model Configuration")
    
    col1, col2 = st.columns(2)
    
    with col1:
        test_size = st.slider("Test set size (%)", 10, 40, 20) / 100
        random_state = st.number_input("Random state:", 0, 100, 42)
    
    with col2:
        st.info(f"Training on {int((1-test_size)*len(merged_df))} samples\nTesting on {int(test_size*len(merged_df))} samples")
    
    # Prepare data
    X = merged_df[numeric_cols].fillna(merged_df[numeric_cols].mean())
    y = merged_df[target_col].fillna(0)
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=random_state)
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Train model
    st.header("🚀 Model Training")
    
    if st.button("Train Classification Model", key="train_class"):
        with st.spinner("Training model..."):
            model = ClassificationModel.train(X_train_scaled, y_train)
            
            if model:
                # Predictions
                y_pred_train, proba_train = ClassificationModel.predict(model, X_train_scaled)
                y_pred_test, proba_test = ClassificationModel.predict(model, X_test_scaled)
                
                # Metrics
                st.success("✅ Model trained successfully!")
                
                st.markdown("---")
                st.header("📊 Performance Metrics")
                
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    accuracy = ModelMetrics.accuracy(y_test, y_pred_test)
                    st.markdown(create_metric_card("Test Accuracy", accuracy), unsafe_allow_html=True)
                
                with col2:
                    precision = ModelMetrics.precision(y_test, y_pred_test)
                    st.markdown(create_metric_card("Precision", precision), unsafe_allow_html=True)
                
                with col3:
                    recall = ModelMetrics.recall(y_test, y_pred_test)
                    st.markdown(create_metric_card("Recall", recall), unsafe_allow_html=True)
                
                # Detailed metrics
                st.markdown("---")
                st.subheader("Detailed Metrics")
                
                metrics_data = {
                    'Metric': ['Accuracy', 'Precision', 'Recall', 'Training Accuracy'],
                    'Value': [
                        accuracy,
                        precision,
                        recall,
                        ModelMetrics.accuracy(y_train, y_pred_train)
                    ]
                }
                
                st.dataframe(pd.DataFrame(metrics_data), use_container_width=True)
                
                # Feature importance
                st.markdown("---")
                st.subheader("🔍 Feature Importance")
                
                feature_importance = pd.DataFrame({
                    'Feature': numeric_cols,
                    'Importance': model.feature_importances_
                }).sort_values('Importance', ascending=False)
                
                st.bar_chart(feature_importance.set_index('Feature'))
                
                st.dataframe(feature_importance, use_container_width=True)
                
                # Confusion matrix
                from sklearn.metrics import confusion_matrix
                import matplotlib.pyplot as plt
                
                cm = confusion_matrix(y_test, y_pred_test)
                
                fig, ax = plt.subplots()
                im = ax.imshow(cm, interpolation='nearest', cmap='Blues')
                ax.figure.colorbar(im, ax=ax)
                ax.set(xticks=np.arange(cm.shape[1]),
                       yticks=np.arange(cm.shape[0]),
                       ylabel='True label',
                       xlabel='Predicted label')
                
                thresh = cm.max() / 2.
                for i in range(cm.shape[0]):
                    for j in range(cm.shape[1]):
                        ax.text(j, i, format(cm[i, j], 'd'),
                               ha="center", va="center",
                               color="white" if cm[i, j] > thresh else "black")
                
                st.pyplot(fig)
                
                st.success("Model evaluation complete!")
