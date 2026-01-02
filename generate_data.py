import pandas as pd
import numpy as np
import random
from datetime import datetime, timedelta

def generate_data():
    print("Generating synthetic retail sales data...")
    
    # Configuration
    n_stores = 25
    n_products = 10
    start_date = datetime(2021, 1, 1)
    end_date = datetime(2024, 12, 31)
    days = (end_date - start_date).days + 1
    
    data = []
    
    for day in range(days):
        current_date = start_date + timedelta(days=day)
        is_weekend = current_date.weekday() >= 5
        month_factor = 1.0 + (0.2 if current_date.month in [11, 12] else 0.0) # Holiday season boost
        
        for store in range(1, n_stores + 1):
            store_factor = 1.0 + (store * 0.05) # Different stores have different baselines
            
            for product in range(1, n_products + 1):
                product_base = product * 10
                
                # Random noise + seasonality + trend
                base_sales = product_base * store_factor * month_factor
                if is_weekend:
                    base_sales *= 1.3
                
                sales = int(np.random.normal(base_sales, base_sales * 0.2))
                sales = max(0, sales) # No negative sales
                
                data.append([current_date.strftime('%Y-%m-%d'), store, product, sales])
    
    df = pd.DataFrame(data, columns=['date', 'store', 'product', 'sales'])
    
    # Save to CSV
    output_file = 'retail_sales.csv'
    df.to_csv(output_file, index=False)
    print(f"Data generated and saved to {output_file}. Total rows: {len(df)}")

if __name__ == "__main__":
    generate_data()
