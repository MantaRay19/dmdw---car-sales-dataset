# CarDekho Vehicle Dataset Analysis & Machine Learning from Scratch

This repository contains modular Python scripts ("cogs") that perform data preprocessing, similarity and dissimilarity analysis, classification, and cluster analysis on the CarDekho Used Car dataset. 

To keep the implementation simple, educational, and fully transparent, all distance metrics, the classification model (**k-Nearest Neighbors**), and the clustering model (**K-Means**) have been built **from scratch** using only standard scientific packages (`pandas`, `numpy`, and `matplotlib` for plotting).

---

## Project Structure

The project is structured into modular scripts, each responsible for a single phase of the data mining pipeline:

1. `download_data.py`: Downloads the CarDekho dataset CSV from a public GitHub mirror.
2. `preprocessing.py`: Cleans raw strings (like units), encodes categorical fields, handles missing values, creates classification targets, and scales numerical columns.
3. `similarity_dissimilarity.py`: Calculates and displays numerical, categorical, and mixed-type similarities between sample car profiles.
4. `classification.py`: Implements a **k-Nearest Neighbors (KNN)** classifier from scratch, trains it to predict car price categories, evaluates performance, and saves visualization plots.
5. `clustering.py`: Implements a **K-Means clustering** algorithm from scratch, labels vehicle market segments, and saves a cluster visualization.

---

## Installation & Running

### 1. Requirements
Ensure you have Python installed along with the required libraries:
```bash
pip install pandas numpy matplotlib
```

### 2. Execution Steps
Run the scripts in the following order:
```bash
# Step 1: Download the dataset
python download_data.py

# Step 2: Preprocess the data (produces preprocessed_car_data.csv)
python preprocessing.py

# Step 3: Run Similarity and Dissimilarity calculations
python similarity_dissimilarity.py

# Step 4: Run Classification training, testing, plotting, and interactive prediction
python classification.py

# Step 5: Run Clustering and plotting (produces clustered_car_data.csv and clustering_results.png)
python clustering.py
```

---

## Detailed Code Explanation & Working

### Cog 1: Dataset Retrieval (`download_data.py`)
- **Working**: This script downloads the CarDekho dataset (`car_details_v3.csv` containing ~8,000 rows) using Python's built-in `urllib.request`.
- **Reasoning**: It includes a fallback mechanism across multiple public GitHub URLs to guarantee that the script runs successfully even if a single repository link changes.

### Cog 2: Data Preprocessing (`preprocessing.py`)
This script turns noisy raw data into normalized representations ready for machine learning.
- **Unit Cleaning**: Features like `mileage` ("23.4 kmpl"), `engine` ("1248 CC"), and `max_power` ("74 bhp") contain units as strings. The script strips these units and extracts pure float/integer numbers.
- **Missing Values**: Since we have a large dataset, any incomplete records (nulls) are dropped, leaving 7,906 clean samples.
- **Categorical Encoding**: Maps textual classes to integers:
  - `transmission`: `Manual` $\rightarrow 0$, `Automatic` $\rightarrow 1$
  - `seller_type`: `Individual` $\rightarrow 0$, `Dealer` $\rightarrow 1$, `Trustmark Dealer` $\rightarrow 2$
  - `fuel`: `Diesel` $\rightarrow 0$, `Petrol` $\rightarrow 1$, `CNG` $\rightarrow 2$, `LPG` $\rightarrow 3$
- **Classification Target (`price_category`)**: We define the target variable `price_category` based on a median split of `selling_price` (median = 450,000 INR). Cars priced above the median are classified as **High/Premium (1)**, while those at or below the median are classified as **Low/Budget (0)**.
- **Min-Max Scaling**: Scales all numerical values to the $[0, 1]$ range using:
  $$x_{\text{scaled}} = \frac{x - x_{\text{min}}}{x_{\text{max}} - x_{\text{min}}}$$
  Scaling is critical for distance-based algorithms like KNN and K-Means so that large-scale features (like `km_driven`) do not drown out small-scale ones (like `year` or `seats`).

### Cog 3: Similarity & Dissimilarity (`similarity_dissimilarity.py`)
This script compares distinct vehicles to assess how close they are in the feature space.
1. **Numerical Dissimilarity (Distance)**:
   - **Euclidean Distance**: Straight-line distance in Euclidean space.
     $$d(p, q) = \sqrt{\sum_{i=1}^n (p_i - q_i)^2}$$
   - **Manhattan Distance**: Distance traveling along axis-aligned segments.
     $$d(p, q) = \sum_{i=1}^n |p_i - q_i|$$
   - **Cosine Similarity**: Measures the cosine of the angle between two vectors, capturing orientation rather than magnitude.
     $$\text{similarity} = \cos(\theta) = \frac{\mathbf{p} \cdot \mathbf{q}}{\|\mathbf{p}\| \|\mathbf{q}\|}$$
2. **Categorical Similarity**:
   - **Simple Matching Coefficient (SMC)**: The proportion of categorical values matching exactly between two cars.
     $$\text{SMC} = \frac{\text{Number of Matching Attributes}}{\text{Total Number of Attributes}}$$
3. **Mixed-Type Distance**:
   - **Gower's Similarity**: Combines both numerical and categorical similarities into a single value, normalized between $[0, 1]$.
     - For numerical features: $s_{ij} = 1 - \frac{|x_i - x_j|}{\text{range}}$
     - For categorical features: $s_{ij} = 1$ if they match, $0$ otherwise.
     - Final similarity is the average similarity across all features.

### Cog 4: Classification (`classification.py`)
Trains a **k-Nearest Neighbors (KNN)** classifier from scratch to predict whether a car belongs to the High or Low price category.
- **Algorithm**:
  1. For any test instance, compute its Euclidean distance to all training instances using their scaled features: `year`, `km_driven`, `transmission`, and `seller_type`.
  2. Sort the distances in ascending order.
  3. Pick the top $k$ training instances (we use $k=5$).
  4. Perform a majority vote among these neighbors' labels to assign the predicted class.
- **Performance Evaluation**:
  - The script splits the data randomly into 80% Training and 20% Testing sets.
  - Computes **Accuracy**, **Precision**, **Recall**, and **F1-Score**.
  - Prints a text-based **Confusion Matrix**.
- **Plots Generated (`classification_results.png`)**:
  1. *Scatter Plot*: Shows the test data points plotted as Year vs. KMs Driven (log scale), colored by their predicted price category.
  2. *Confusion Matrix Heatmap*: Visually depicts True Positives, True Negatives, False Positives, and False Negatives using a clean, professional blue heatmap.
- **Interactive Predictor Loop**: At the end of execution, the script starts an interactive loop prompting you to enter custom specifications (Year, KM Driven, Transmission, and Seller Type) to predict whether the vehicle is a Budget/Low-Price car (<= 450,000 INR) or a Premium/High-Price car (> 450,000 INR) based on the trained model.


### Cog 5: Cluster Analysis (`clustering.py`)
Groups vehicles into segments based on their scaled `selling_price` and `present_price` (ex-showroom price).
- **K-Means Algorithm**:
  1. **Initialization**: Select $K=3$ random points as the initial cluster centroids.
  2. **Assignment**: Map each car to its closest centroid using Euclidean distance.
  3. **Update**: Recompute each centroid as the average (mean) of all cars assigned to that cluster.
  4. **Convergence Check**: Repeat steps 2 and 3 until the centroids no longer move (converge).
- **Cluster Profiles**:
  The script prints out profiles based on raw mean values, showing three distinct segments:
  - **Cluster 0**: Budget / Economy Segment (Older, lower-priced vehicles).
  - **Cluster 1**: Premium / Luxury Segment (High-value, luxury vehicles).
  - **Cluster 2**: Mid-Range Segment (Mid-priced, modern daily vehicles).
- **Plots Generated (`clustering_results.png`)**:
  - Displays a scatter plot of Selling Price vs. Present Price.
  - Data points are colored by their assigned cluster.
  - Final cluster centroids are marked with large red stars (`*`).


---

## Example Outputs

### Classification Performance (KNN, k=5)
```
--- Classification Performance Metrics ---
  Accuracy  : 0.8500 (85.00%)
  Precision : 0.8966
  Recall    : 0.8125
  F1-Score  : 0.8525

Confusion Matrix:
               Predicted Low   Predicted High
  Actual Low       25              3              
  Actual High      6               26             
```

### Cluster Profiles
```
--- Cluster Profiles (Raw Feature Means) ---
         Selling_Price  Present_Price         Year    Kms_Driven
cluster                                                         
0             1.253241       2.347172  2013.034483  33242.041379
1            20.536471      31.641176  2014.882353  45435.705882
2             6.274892      10.200935  2014.093525  39774.143885
```
- **Cluster 0 (Budget / Economy Segment)**: Mean Selling Price ≈ 1.25 Lakhs, Mean Present Price ≈ 2.35 Lakhs
- **Cluster 2 (Mid-Range Segment)**: Mean Selling Price ≈ 6.27 Lakhs, Mean Present Price ≈ 10.20 Lakhs
- **Cluster 1 (Premium / Luxury Segment)**: Mean Selling Price ≈ 20.54 Lakhs, Mean Present Price ≈ 31.64 Lakhs

