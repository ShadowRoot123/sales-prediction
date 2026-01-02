import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
import json

# Page Config
st.set_page_config(page_title="Sales & Inventory Predictor", layout="wide")

# Custom CSS for styling
st.markdown("""
    <style>
    .main {
        background-color: #f5f5f5;
    }
    .stButton>button {
        width: 100%;
        background-color: #4CAF50;
        color: white;
    }
    .metric-card {
        background-color: white;
        padding: 20px;
        border-radius: 10px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
        text-align: center;
    }
    </style>
    """, unsafe_allow_html=True)

# Title
st.title("📊 Sales & Inventory Demand Prediction")
st.markdown("Predict future sales and optimize your inventory levels using Machine Learning.")

# Load Models
@st.cache_resource
def load_models():
    try:
        lr = joblib.load('linear_regression_model.pkl')
        rf = joblib.load('random_forest_model.pkl')
        
        # Load metrics if available
        metrics = None
        try:
            with open('model_metrics.json', 'r') as f:
                metrics = json.load(f)
        except FileNotFoundError:
            pass
            
        return lr, rf, metrics
    except:
        return None, None, None

lr_model, rf_model, model_metrics = load_models()

if lr_model is None or rf_model is None:
    st.error("Models not found! Please run train_model.py first.")
else:
    # Sidebar - Input
    st.sidebar.header("📝 Prediction Parameters")
    
    store_id = st.sidebar.number_input("Store ID", min_value=1, max_value=25, value=1)
    product_id = st.sidebar.number_input("Product ID", min_value=1, max_value=10, value=1)
    # Date Range Input
    today = datetime.today()
    
    # Initialize session state for date range if not exists
    if 'date_range' not in st.session_state:
        st.session_state.date_range = (today, today + timedelta(days=6))

    # Quick Select Buttons
    st.sidebar.subheader("Quick Select Range")
    
    # Use 2 columns for better spacing/layout in sidebar
    col_q1, col_q2 = st.sidebar.columns(2, gap="small")
    
    with col_q1:
        if st.button("3 Days", use_container_width=True):
            st.session_state.date_range = (today, today + timedelta(days=2))
        if st.button("1 Month", use_container_width=True):
            st.session_state.date_range = (today, today + timedelta(days=30))
        if st.button("1 Year", use_container_width=True):
            st.session_state.date_range = (today, today + timedelta(days=365))
            
    with col_q2:
        if st.button("1 Week", use_container_width=True):
            st.session_state.date_range = (today, today + timedelta(days=6))
        if st.button("6 Months", use_container_width=True):
            st.session_state.date_range = (today, today + timedelta(days=180))

    date_range = st.sidebar.date_input(
        "Prediction Range",
        value=st.session_state.date_range,
        min_value=today,
        help="Select a start and end date to predict total demand for that period."
    )
    
    current_stock = st.sidebar.number_input("Current Stock Level", min_value=0, value=50)

    # Prediction Logic
    if st.sidebar.button("Predict Demand"):
        if len(date_range) != 2:
            st.error("Please select both a Start Date and an End Date.")
        else:
            start_date, end_date = date_range
            num_days = (end_date - start_date).days + 1
            
            # Generate all dates in the range
            dates = pd.date_range(start_date, end_date)
            
            # Prepare input data for the whole range
            input_data = pd.DataFrame({
                'store': [store_id] * len(dates),
                'product': [product_id] * len(dates),
                'year': dates.year,
                'month': dates.month,
                'day': dates.day,
                'day_of_week': dates.dayofweek
            })
            
            # Predict with both models (Vectorized prediction)
            lr_preds = lr_model.predict(input_data)
            rf_preds = rf_model.predict(input_data)
            
            # Calculate Uncertainty (Standard Deviation across trees)
            # Ensure input columns match training order
            feature_order = ['store', 'product', 'year', 'month', 'day', 'day_of_week']
            X_input = input_data[feature_order]
            
            # Get predictions from all individual trees
            # rf_model.estimators_ is a list of DecisionTreeRegressors
            all_tree_preds = np.array([tree.predict(X_input.values) for tree in rf_model.estimators_])
            
            # shape: (n_estimators, n_days)
            # Calculate daily standard deviation (uncertainty)
            daily_std = np.std(all_tree_preds, axis=0) # shape: (n_days,)
            
            # Calculate Totals
            total_lr_sales = int(round(np.sum(np.maximum(0, lr_preds))))
            total_rf_sales = int(round(np.sum(rf_preds)))
            
            # Calculate Confidence Interval for the TOTAL sum
            # Assuming daily errors are somewhat independent: Variance(Sum) = Sum(Variance)
            sum_variance = np.sum(daily_std ** 2)
            total_std_dev = np.sqrt(sum_variance)
            
            # 95% Confidence Interval (z-score approx 1.96)
            margin_of_error = 1.96 * total_std_dev
            lower_bound = int(max(0, total_rf_sales - margin_of_error))
            upper_bound = int(total_rf_sales + margin_of_error)
            
            # Use Random Forest for the main inventory logic
            main_pred = total_rf_sales
            
            # Inventory Logic
            reorder_qty = 0
            status = "OK"
            status_color = "green"
            
            if main_pred > current_stock:
                reorder_qty = main_pred - current_stock
                status = "Low Stock - Reorder Needed"
                status_color = "red"
            elif current_stock > main_pred * 2:
                status = "Overstock"
                status_color = "orange"
                
            # Display Results
            st.subheader(f"🔮 Prediction for {num_days} Days ({start_date.strftime('%Y-%m-%d')} to {end_date.strftime('%Y-%m-%d')})")
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.info("Linear Regression (Baseline)")
                st.metric(label="Total Predicted Sales", value=f"{total_lr_sales} units")
                if model_metrics:
                    r2 = model_metrics['Linear Regression']['R2']
                    st.caption(f"Model Accuracy (R²): {r2:.2%}")
                
            with col2:
                st.success("Random Forest (Best Model)")
                st.metric(label="Total Predicted Sales", value=f"{total_rf_sales} units")
                st.markdown(f"**Confidence Range (95%):** {lower_bound} - {upper_bound} units")
                if model_metrics:
                    r2 = model_metrics['Random Forest']['R2']
                    st.caption(f"Overall Model Accuracy (R²): {r2:.2%}")
            
            st.markdown("---")
            st.subheader("📦 Inventory Status")
            
            inv_col1, inv_col2 = st.columns(2)
            
            with inv_col1:
                 st.markdown(f"""
                    <div class="metric-card">
                        <h3>Current Stock</h3>
                        <h2>{current_stock} units</h2>
                    </div>
                """, unsafe_allow_html=True)
                
            with inv_col2:
                st.markdown(f"""
                    <div class="metric-card" style="border: 2px solid {status_color}">
                        <h3>Status</h3>
                        <h2 style="color: {status_color}">{status}</h2>
                    </div>
                """, unsafe_allow_html=True)
                
            if reorder_qty > 0:
                st.warning(f"⚠️ Recommendation: Order **{reorder_qty}** more units to meet demand for this period.")
            else:
                st.success("✅ Inventory is sufficient for the predicted period.")

    # Visualization Section
    st.markdown("---")
    st.subheader("📈 Historical Sales Trends")
    
    # Load sample data for visualization
    try:
        df_sample = pd.read_csv('retail_sales.csv') # Use full data if available, or sample
        df_sample['date'] = pd.to_datetime(df_sample['date'])
        
        # Filter for selected product/store to make it relevant
        filtered_df = df_sample[(df_sample['store'] == store_id) & (df_sample['product'] == product_id)]
        
        if not filtered_df.empty:
            # Aggregate by month for cleaner chart
            monthly_sales = filtered_df.set_index('date').resample('M')['sales'].sum().reset_index()
            
            fig, ax = plt.subplots(figsize=(10, 5))
            sns.lineplot(data=monthly_sales, x='date', y='sales', marker='o', ax=ax, color='#4CAF50')
            ax.set_title(f"Sales Trend for Store {store_id}, Product {product_id}")
            ax.set_xlabel("Date")
            ax.set_ylabel("Total Sales")
            st.pyplot(fig)
        else:
            st.info("No historical data available for this combination.")
            
    except FileNotFoundError:
        st.warning("Historical data not found. Please ensure retail_sales.csv exists.")

