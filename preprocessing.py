import pandas as pd
import numpy as np

def preprocess_data():
    input_file = "car_data.csv"
    output_file = "preprocessed_car_data.csv"
    
    print(f"Loading raw dataset from {input_file}...")
    df = pd.read_csv(input_file)
    print(f"Initial shape: {df.shape}")
    print("Columns:", list(df.columns))
    
    # 1. Handle missing values
    print("Handling missing values...")
    missing_before = df.isnull().sum().sum()
    print(f"Total missing values: {missing_before}")
    df = df.dropna().reset_index(drop=True)
    
    # 2. Categorical encoding
    print("Encoding categorical features...")
    
    # Transmission: Manual -> 0, Automatic -> 1
    transmission_map = {'Manual': 0, 'Automatic': 1}
    df['transmission_encoded'] = df['Transmission'].map(transmission_map)
    
    # Seller Type: Individual -> 0, Dealer -> 1
    seller_map = {'Individual': 0, 'Dealer': 1}
    df['seller_encoded'] = df['Seller_Type'].map(seller_map)
    
    # Fuel Type: Diesel -> 0, Petrol -> 1, CNG -> 2
    fuel_map = {'Diesel': 0, 'Petrol': 1, 'CNG': 2}
    df['fuel_encoded'] = df['Fuel_Type'].map(fuel_map)
    
    # Owner: Let's keep Owner as it is already integer (0, 1, etc.)
    df['owner_encoded'] = df['Owner']
    
    # 3. Create classification target: price_category (binary)
    # We will classify based on whether the price is above the median selling price
    median_price = df['Selling_Price'].median()
    print(f"Median selling price: {median_price} Lakhs")
    df['price_category'] = (df['Selling_Price'] > median_price).astype(int)
    print(f"Price category distribution:\n{df['price_category'].value_counts()}")
    
    # 4. Normalization / Min-Max Scaling (to [0, 1] range) for numerical features
    numeric_cols = ['Year', 'Kms_Driven', 'Selling_Price', 'Present_Price', 'Owner']
    
    print("Normalizing numerical features using Min-Max scaling...")
    scaling_params = {}
    for col in numeric_cols:
        col_min = df[col].min()
        col_max = df[col].max()
        scaling_params[col] = (col_min, col_max)
        
        # Scale to [0, 1] range
        if col_max != col_min:
            df[f'{col.lower()}_scaled'] = (df[col] - col_min) / (col_max - col_min)
        else:
            df[f'{col.lower()}_scaled'] = 0.0
            
    print("\nScaling Parameters (Min, Max) used:")
    for col, (c_min, c_max) in scaling_params.items():
        print(f"  {col}: min={c_min}, max={c_max}")
        
    # Save preprocessed data
    print(f"\nSaving preprocessed dataset to {output_file}...")
    df.to_csv(output_file, index=False)
    print("Preprocessing completed successfully!")

if __name__ == "__main__":
    preprocess_data()
