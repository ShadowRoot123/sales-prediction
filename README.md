# Sales & Inventory Demand Prediction

This project predicts future product sales using Machine Learning (Random Forest) and recommends inventory reorder decisions.

## Project Structure
- `generate_data.py`: Generates a synthetic retail sales dataset (`retail_sales.csv`) mimicking Kaggle data.
- `train_model.py`: Loads data, trains Linear Regression and Random Forest models, compares them, and saves the best one (`best_sales_model.pkl`).
- `app.py`: A Streamlit dashboard for interactive predictions and visualization.
- `requirements.txt`: List of Python dependencies.

## Setup & Run

1.  **Install Dependencies**:
    ```bash
    pip install -r requirements.txt
    ```

2.  **Generate Data**:
    *The dataset is not included in the repository to save space.* Run this command to generate the synthetic data:
    ```bash
    python generate_data.py
    ```

3.  **Train Model**:
    *The trained models are also excluded.* Run this to train the models and generate metrics:
    ```bash
    python train_model.py
    ```
    *This will save `linear_regression_model.pkl`, `random_forest_model.pkl`, and `model_metrics.json`.*

4.  **Run Dashboard**:
    ```bash
    streamlit run app.py
    ```

## Features
- **Data Processing**: Date conversion, feature extraction (day, month, year, day_of_week).
- **Models**: Linear Regression vs. Random Forest Regressor.
- **Inventory Logic**: Recommends reorder if `Predicted Sales > Current Stock`.
- **UI**: Interactive dashboard with sales trends and status indicators.
