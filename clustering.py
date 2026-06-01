import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Set plotting style for premium aesthetics
plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['figure.figsize'] = (10, 6)

class KMeansFromScratch:
    def __init__(self, n_clusters=3, max_iter=300, random_seed=42):
        self.n_clusters = n_clusters
        self.max_iter = max_iter
        self.random_seed = random_seed
        self.centroids = None
        self.labels = None
        
    def fit(self, X):
        np.random.seed(self.random_seed)
        
        # 1. Randomly initialize centroids from the data points
        n_samples, n_features = X.shape
        random_indices = np.random.choice(n_samples, self.n_clusters, replace=False)
        self.centroids = X[random_indices]
        
        print("K-Means Initialization: Selected random centroids.")
        
        for iteration in range(self.max_iter):
            # 2. Assign each point to the nearest centroid
            distances = np.zeros((n_samples, self.n_clusters))
            for k in range(self.n_clusters):
                distances[:, k] = np.linalg.norm(X - self.centroids[k], axis=1)
                
            # Assign points to closest centroid
            self.labels = np.argmin(distances, axis=1)
            
            # 3. Update centroids as the mean of assigned points
            new_centroids = np.zeros((self.n_clusters, n_features))
            for k in range(self.n_clusters):
                points_in_cluster = X[self.labels == k]
                if len(points_in_cluster) > 0:
                    new_centroids[k] = np.mean(points_in_cluster, axis=0)
                else:
                    new_centroids[k] = self.centroids[k]
                    
            # 4. Check for convergence
            if np.allclose(self.centroids, new_centroids, atol=1e-6):
                print(f"K-Means converged at iteration {iteration + 1}.")
                break
                
            self.centroids = new_centroids
            
        return self

def run_clustering():
    input_file = "preprocessed_car_data.csv"
    output_file = "clustered_car_data.csv"
    
    print(f"Loading preprocessed dataset from {input_file}...")
    df = pd.read_csv(input_file)
    
    # User requested: Cluster analysis on Selling Price against Present Price
    features_list = ['selling_price_scaled', 'present_price_scaled']
    X = df[features_list].values
    
    # Fit KMeans
    n_clusters = 3
    print(f"Running K-Means clustering from scratch with {n_clusters} clusters...")
    kmeans = KMeansFromScratch(n_clusters=n_clusters, random_seed=42)
    kmeans.fit(X)
    
    # Save the cluster labels back to the dataframe
    df['cluster'] = kmeans.labels
    print(f"\nCluster Sizes:\n{df['cluster'].value_counts().sort_index()}")
    
    # Compute profiles based on raw values (denormalized) to understand them
    print("\n--- Cluster Profiles (Raw Feature Means) ---")
    cluster_profiles = df.groupby('cluster')[['Selling_Price', 'Present_Price', 'Year', 'Kms_Driven']].mean()
    print(cluster_profiles)
    
    # Interpret the clusters by sorting by mean selling price
    sorted_clusters_by_price = cluster_profiles.sort_values(by='Selling_Price').index.tolist()
    labels_dict = {
        sorted_clusters_by_price[0]: "Budget / Economy Segment",
        sorted_clusters_by_price[1]: "Mid-Range Segment",
        sorted_clusters_by_price[2]: "Premium / Luxury Segment"
    }
    
    print("\nCluster Interpretations:")
    for k, name in labels_dict.items():
        print(f"  Cluster {k}: {name}")
        
    # Save clustered data
    print(f"\nSaving clustered dataset to {output_file}...")
    df.to_csv(output_file, index=False)
    
    # Matplotlib Plotting
    print("Generating clustering visualization plot...")
    plt.figure(figsize=(10, 6))
    
    colors_palette = ['#1abc9c', '#3498db', '#9b59b6'] # Teal, Blue, Purple
    
    # Plot points for each cluster
    for k in range(n_clusters):
        cluster_points = X[kmeans.labels == k]
        # Denormalize coordinates for plot axes:
        # Selling_Price: min=0.1, max=35.0
        # Present_Price: min=0.32, max=92.6
        price_min, price_max = 0.1, 35.0
        pres_min, pres_max = 0.32, 92.6
        
        raw_prices = cluster_points[:, 0] * (price_max - price_min) + price_min
        raw_pres = cluster_points[:, 1] * (pres_max - pres_min) + pres_min
        
        plt.scatter(raw_prices, raw_pres, color=colors_palette[k], alpha=0.7,
                    label=f"Cluster {k}: {labels_dict[k]}", edgecolors='none', s=40)
        
    # Plot centroids
    centroid_prices = kmeans.centroids[:, 0] * (price_max - price_min) + price_min
    centroid_pres = kmeans.centroids[:, 1] * (pres_max - pres_min) + pres_min
    plt.scatter(centroid_prices, centroid_pres, color='#e74c3c', marker='*', s=250,
                label='Centroids', edgecolors='black', linewidths=1.5)
    
    plt.title(f"Vehicle Clusters: Selling Price vs Present Price", fontsize=14, fontweight='bold')
    plt.xlabel("Selling Price (Lakhs INR)", fontsize=11)
    plt.ylabel("Present Showroom Price (Lakhs INR)", fontsize=11)
    plt.grid(True, ls="--", alpha=0.5)
    plt.legend(frameon=True, facecolor='white', edgecolor='none', fontsize=10)
    
    plt.tight_layout()
    plot_file = "clustering_results.png"
    plt.savefig(plot_file, dpi=150)
    print(f"Saved clustering plot to {plot_file}")
    plt.close()

if __name__ == "__main__":
    run_clustering()
