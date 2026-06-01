import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Set plotting style for premium aesthetics
plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['figure.figsize'] = (12, 5)

def train_test_split(X, y, test_size=0.2, random_seed=42):
    np.random.seed(random_seed)
    shuffled_indices = np.random.permutation(len(X))
    test_set_size = int(len(X) * test_size)
    
    test_indices = shuffled_indices[:test_set_size]
    train_indices = shuffled_indices[test_set_size:]
    
    return X[train_indices], X[test_indices], y[train_indices], y[test_indices]

class KNNClassifierFromScratch:
    def __init__(self, k=5):
        self.k = k
        self.X_train = None
        self.y_train = None
        
    def fit(self, X, y):
        self.X_train = X
        self.y_train = y
        
    def predict(self, X_test):
        predictions = []
        for x in X_test:
            # Calculate Euclidean distances between the test point and all training points
            distances = np.linalg.norm(self.X_train - x, axis=1)
            # Find the indices of the k smallest distances
            k_nearest_indices = np.argsort(distances)[:self.k]
            # Get the labels of these k nearest points
            k_nearest_labels = self.y_train[k_nearest_indices]
            # Take a majority vote
            most_common = np.bincount(k_nearest_labels).argmax()
            predictions.append(most_common)
        return np.array(predictions)

def compute_metrics(y_true, y_pred):
    accuracy = np.mean(y_true == y_pred)
    
    # Positive class is 1 (High Price)
    tp = np.sum((y_true == 1) & (y_pred == 1))
    fp = np.sum((y_true == 0) & (y_pred == 1))
    fn = np.sum((y_true == 1) & (y_pred == 0))
    tn = np.sum((y_true == 0) & (y_pred == 0))
    
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
    
    confusion_matrix = np.array([[tn, fp], [fn, tp]])
    return accuracy, precision, recall, f1, confusion_matrix

def run_classification():
    input_file = "preprocessed_car_data.csv"
    print(f"Loading preprocessed data from {input_file}...")
    df = pd.read_csv(input_file)
    
    # Features requested: year, km-driven, transmission, seller_type
    features_list = ['year_scaled', 'kms_driven_scaled', 'transmission_encoded', 'seller_encoded']
    
    X_vals = df[features_list].values
    y_vals = df['price_category'].values
    
    # Train-test split (80-20 split)
    print("Splitting dataset into train and test sets (80% train, 20% test)...")
    X_train, X_test, y_train, y_test = train_test_split(X_vals, y_vals, test_size=0.2)
    print(f"  Training set shape: {X_train.shape}")
    print(f"  Test set shape: {X_test.shape}")
    
    # Train KNN classifier from scratch
    k_val = 5
    print(f"Initializing and training KNN classifier from scratch (k={k_val})...")
    knn = KNNClassifierFromScratch(k=k_val)
    knn.fit(X_train, y_train)
    
    print("Predicting classes for the test set...")
    y_pred = knn.predict(X_test)
    
    # Metrics
    accuracy, precision, recall, f1, cm = compute_metrics(y_test, y_pred)
    print("\n--- Classification Performance Metrics ---")
    print(f"  Accuracy  : {accuracy:.4f} ({accuracy*100:.2f}%)")
    print(f"  Precision : {precision:.4f}")
    print(f"  Recall    : {recall:.4f}")
    print(f"  F1-Score  : {f1:.4f}")
    print("\nConfusion Matrix:")
    print(f"               Predicted Low   Predicted High")
    print(f"  Actual Low       {cm[0,0]:<15} {cm[0,1]:<15}")
    print(f"  Actual High      {cm[1,0]:<15} {cm[1,1]:<15}")
    
    # Plotting results
    print("\nGenerating classification visual analysis plots...")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    
    # Plot 1: Visual scatter plot of predictions (Year vs KM Driven)
    # Denormalize year and km_driven for the plot axes to make them readable
    year_min, year_max = 2003, 2018
    km_min, km_max = 500, 500000
    
    test_years = X_test[:, 0] * (year_max - year_min) + year_min
    test_kms = X_test[:, 1] * (km_max - km_min) + km_min
    
    # Define colors
    colors = ['#3498db' if p == 0 else '#e74c3c' for p in y_pred] # Blue for low price, Red for high price
    
    # Scatter plot
    scatter = ax1.scatter(test_years, test_kms, c=colors, alpha=0.6, edgecolors='none', s=40)
    ax1.set_yscale('log') # KM driven spans a large range
    ax1.set_title(f"KNN Predictions (k={k_val})\nBlue = Budget, Red = Premium", fontsize=12, fontweight='bold')
    ax1.set_xlabel("Year", fontsize=10)
    ax1.set_ylabel("Kms Driven (Log Scale)", fontsize=10)
    ax1.grid(True, which="both", ls="--", alpha=0.5)
    
    # Plot 2: Confusion Matrix Heatmap
    im = ax2.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    ax2.set_title("Confusion Matrix Heatmap", fontsize=12, fontweight='bold')
    fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)
    
    classes = ['Low/Budget', 'High/Premium']
    tick_marks = np.arange(len(classes))
    ax2.set_xticks(tick_marks)
    ax2.set_xticklabels(classes)
    ax2.set_yticks(tick_marks)
    ax2.set_yticklabels(classes)
    
    # Label cells
    thresh = cm.max() / 2.
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax2.text(j, i, format(cm[i, j], 'd'),
                     ha="center", va="center",
                     color="white" if cm[i, j] > thresh else "black",
                     fontweight='bold', fontsize=12)
            
    ax2.set_ylabel('True Label', fontsize=10)
    ax2.set_xlabel('Predicted Label', fontsize=10)
    ax2.grid(False)
    
    plt.tight_layout()
    plot_file = "classification_results.png"
    plt.savefig(plot_file, dpi=150)
    print(f"Saved classification plot to {plot_file}")
    plt.close()
    
    # Run the interactive custom prediction model (only if run directly)
    predict_custom_input(knn)

def predict_custom_input(knn):
    print("\n" + "="*50)
    print("      Interactive Custom Car Price Predictor      ")
    print("="*50)
    
    # Scaling parameters used during preprocessing
    year_min, year_max = 2003, 2018
    km_min, km_max = 500, 500000
    
    while True:
        choice = input("\nWould you like to predict the price category for a custom car? (yes/no): ").strip().lower()
        if choice not in ['y', 'yes']:
            print("Exiting interactive predictor. Goodbye!")
            break
            
        try:
            # 1. Year input
            year_input = input(f"Enter Manufacturing Year ({year_min}-{year_max}): ").strip()
            year = float(year_input)
            
            # 2. KM Driven input
            km_input = input("Enter Kilometers Driven: ").strip()
            km_driven = float(km_input)
            if km_driven < 0:
                raise ValueError("Kilometers driven cannot be negative.")
                
            # 3. Transmission input
            print("Transmission Types: ")
            print("  0: Manual")
            print("  1: Automatic")
            trans_input = input("Select Transmission (0 or 1): ").strip()
            trans = int(trans_input)
            if trans not in [0, 1]:
                raise ValueError("Transmission must be 0 (Manual) or 1 (Automatic).")
                
            # 4. Seller Type input
            print("Seller Types: ")
            print("  0: Individual")
            print("  1: Dealer")
            seller_input = input("Select Seller Type (0 or 1): ").strip()
            seller = int(seller_input)
            if seller not in [0, 1]:
                raise ValueError("Seller type must be 0 or 1.")
                
            # Scale the inputs
            year_scaled = max(0.0, min(1.0, (year - year_min) / (year_max - year_min)))
            km_scaled = max(0.0, min(1.0, (km_driven - km_min) / (km_max - km_min)))
            trans_scaled = float(trans)
            seller_scaled = float(seller) # seller is binary [0, 1] in 301-row dataset
            
            custom_feature_vector = np.array([[year_scaled, km_scaled, trans_scaled, seller_scaled]])
            
            # Predict using our KNN classifier from scratch
            pred_class = knn.predict(custom_feature_vector)[0]
            
            print("\n" + "-"*40)
            print(f"Prediction Results:")
            if pred_class == 1:
                print("  Category       : HIGH/PREMIUM PRICE")
                print("  Interpretation : Predicted to sell for MORE than the median price (> 3.6 Lakhs).")
            else:
                print("  Category       : LOW/BUDGET PRICE")
                print("  Interpretation : Predicted to sell for the median price or less (<= 3.6 Lakhs).")
            print("-"*40)
            
        except ValueError as ve:
            print(f"\nError: Invalid input. Details: {ve}")
            print("Please try again and enter numerical values matching the choices.")
        except Exception as e:
            print(f"\nAn error occurred: {e}")

if __name__ == "__main__":
    run_classification()
