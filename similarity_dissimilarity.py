import pandas as pd
import numpy as np

def euclidean_distance(v1, v2):
    return np.sqrt(np.sum((v1 - v2) ** 2))

def manhattan_distance(v1, v2):
    return np.sum(np.abs(v1 - v2))

def cosine_similarity(v1, v2):
    dot_product = np.dot(v1, v2)
    norm_v1 = np.linalg.norm(v1)
    norm_v2 = np.linalg.norm(v2)
    if norm_v1 == 0 or norm_v2 == 0:
        return 0.0
    return dot_product / (norm_v1 * norm_v2)

def simple_matching_coefficient(v1, v2):
    matches = np.sum(v1 == v2)
    total = len(v1)
    return matches / total

def gower_similarity(row1, row2, num_cols, cat_cols, df):
    similarities = []
    
    # Numerical features
    for col in num_cols:
        val1 = row1[col]
        val2 = row2[col]
        col_range = df[col].max() - df[col].min()
        if col_range == 0:
            similarities.append(1.0)
        else:
            sim = 1.0 - (abs(val1 - val2) / col_range)
            similarities.append(sim)
            
    # Categorical features
    for col in cat_cols:
        val1 = row1[col]
        val2 = row2[col]
        sim = 1.0 if val1 == val2 else 0.0
        similarities.append(sim)
        
    return np.mean(similarities)

def analyze_similarity():
    input_file = "preprocessed_car_data.csv"
    print(f"Loading preprocessed dataset from {input_file}...")
    df = pd.read_csv(input_file)
    
    # Let's select 3 distinct cars for comparison:
    # Car A: Index 0 (ritz, manual, petrol)
    # Car B: Index 1 (sx4, manual, diesel)
    # Car C: Index 51 (fortuner, automatic, diesel) - let's search for an automatic / premium car
    auto_indices = df[df['Transmission'] == 'Automatic'].index
    
    idx_a = 0
    idx_b = 1
    idx_c = auto_indices[0] if len(auto_indices) > 0 else 10
    
    car_a = df.iloc[idx_a]
    car_b = df.iloc[idx_b]
    car_c = df.iloc[idx_c]
    
    print("\n--- Selected Cars for Similarity Analysis ---")
    for name, car in [("Car A", car_a), ("Car B", car_b), ("Car C", car_c)]:
        print(f"{name} (Index {car.name}):")
        print(f"  Name: {car['Car_Name']}")
        print(f"  Year: {car['Year']}")
        print(f"  Selling Price: {car['Selling_Price']} Lakhs")
        print(f"  Present Price: {car['Present_Price']} Lakhs")
        print(f"  Kms Driven: {car['Kms_Driven']} km")
        print(f"  Fuel: {car['Fuel_Type']}")
        print(f"  Seller Type: {car['Seller_Type']}")
        print(f"  Transmission: {car['Transmission']}")
        print(f"  Owner: {car['Owner']}")
        print("-" * 45)
        
    # Numerical feature columns (scaled)
    num_cols_scaled = [
        'year_scaled', 'kms_driven_scaled', 'selling_price_scaled', 
        'present_price_scaled', 'owner_scaled'
    ]
    
    # Categorical feature columns (encoded)
    cat_cols_encoded = [
        'fuel_encoded', 'seller_encoded', 'transmission_encoded'
    ]
    
    # Raw numerical and categorical columns for Gower's
    num_cols_raw = ['Year', 'Kms_Driven', 'Selling_Price', 'Present_Price', 'Owner']
    cat_cols_raw = ['Fuel_Type', 'Seller_Type', 'Transmission']
    
    # Convert rows to numpy arrays
    a_num = car_a[num_cols_scaled].values.astype(float)
    b_num = car_b[num_cols_scaled].values.astype(float)
    c_num = car_c[num_cols_scaled].values.astype(float)
    
    a_cat = car_a[cat_cols_encoded].values.astype(int)
    b_cat = car_b[cat_cols_encoded].values.astype(int)
    c_cat = car_c[cat_cols_encoded].values.astype(int)
    
    pairs = [("Car A & Car B", a_num, b_num, a_cat, b_cat, car_a, car_b), 
             ("Car A & Car C", a_num, c_num, a_cat, c_cat, car_a, car_c), 
             ("Car B & Car C", b_num, c_num, b_cat, c_cat, car_b, car_c)]
    
    print("\n--- Similarity & Dissimilarity Metrics ---")
    for pair_name, n1, n2, c1, c2, r1, r2 in pairs:
        print(f"\nComparing {pair_name}:")
        
        # 1. Numerical Dissimilarity (Distance)
        eucl = euclidean_distance(n1, n2)
        manh = manhattan_distance(n1, n2)
        cos_sim = cosine_similarity(n1, n2)
        cos_dist = 1.0 - cos_sim
        
        # 2. Categorical Similarity
        smc = simple_matching_coefficient(c1, c2)
        smc_dissim = 1.0 - smc
        
        # 3. Overall Mixed-Type Similarity (Gower's)
        gow_sim = gower_similarity(r1, r2, num_cols_raw, cat_cols_raw, df)
        gow_dissim = 1.0 - gow_sim
        
        print(f"  [Numerical Features (Scaled)]")
        print(f"    Euclidean Distance (Dissimilarity) : {eucl:.4f}")
        print(f"    Manhattan Distance (Dissimilarity) : {manh:.4f}")
        print(f"    Cosine Similarity                  : {cos_sim:.4f} (Cosine Distance: {cos_dist:.4f})")
        print(f"  [Categorical Features (Encoded)]")
        print(f"    Simple Matching Coefficient (SMC)  : {smc:.4f} (Categorical Dissimilarity: {smc_dissim:.4f})")
        print(f"  [Mixed-Type Features (Gower's)]")
        print(f"    Gower Similarity                   : {gow_sim:.4f}")
        print(f"    Gower Dissimilarity (Distance)     : {gow_dissim:.4f}")

if __name__ == "__main__":
    analyze_similarity()
