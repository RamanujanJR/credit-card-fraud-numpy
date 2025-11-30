import numpy as np
from typing import Tuple, List, Dict
from math import erfc, sqrt

def load_csv_numpy(filepath: str) -> Tuple[np.ndarray, List[str]]:
    """
    Load CSV file using NumPy, handling quotes properly.
    """
    with open(filepath, 'r') as f:
        header_line = f.readline().strip().replace('"', '')
        headers = header_line.split(',')
        
    print("Reading CSV data as text (handling quotes)...")
    raw_data = np.genfromtxt(filepath, delimiter=',', skip_header=1, dtype='<U30')
    clean_data = np.char.replace(raw_data, '"', '')
    data = clean_data.astype(np.float32)
    
    return data, headers

def calculate_statistics(data: np.ndarray) -> dict:
    """
    Calculate comprehensive statistics for each feature.
    
    Args:
        data: NumPy array of shape (n_samples, n_features)
        
    Returns:
        Dictionary containing statistics for each feature
    """
    stats = {
        'count': np.sum(~np.isnan(data), axis=0),
        'mean': np.nanmean(data, axis=0),
        'std': np.nanstd(data, axis=0),
        'min': np.nanmin(data, axis=0),
        'max': np.nanmax(data, axis=0),
        'q25': np.nanpercentile(data, 25, axis=0),
        'median': np.nanpercentile(data, 50, axis=0),
        'q75': np.nanpercentile(data, 75, axis=0)
    }
    return stats

def calculate_skewness(X: np.ndarray, axis: int = 0) -> np.ndarray:
    """
    Calculate skewness using NumPy.
    Skewness measures the asymmetry of the distribution.
    
    Args:
        X: Input array
        axis: Axis along which to compute (0 for features)
    
    Returns:
        Skewness values for each feature
    """
    mean = np.mean(X, axis=axis)
    std = np.std(X, axis=axis)
    # Avoid division by zero
    std = np.where(std == 0, 1, std)
    standardized = (X - mean) / std
    skewness = np.mean(standardized**3, axis=axis)
    return skewness


def calculate_kurtosis(X: np.ndarray, axis: int = 0) -> np.ndarray:
    """
    Calculate excess kurtosis using NumPy.
    Kurtosis measures the "tailedness" of the distribution.
    
    Args:
        X: Input array
        axis: Axis along which to compute (0 for features)
    
    Returns:
        Excess kurtosis values for each feature
    """
    mean = np.mean(X, axis=axis)
    std = np.std(X, axis=axis)
    # Avoid division by zero
    std = np.where(std == 0, 1, std)
    standardized = (X - mean) / std
    kurtosis = np.mean(standardized**4, axis=axis) - 3
    return kurtosis

def calculate_point_biserial_correlation(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """
    Calculate point-biserial correlation between continuous features and binary target.
    This is equivalent to Pearson correlation when one variable is binary.
        
    Args:
        X: Feature matrix (n_samples, n_features)
        y: Binary target (n_samples,)
        
    Returns:
        Correlation coefficients for each feature
    """
    n = len(y)
    
    # Separate by class
    mask_0 = (y == 0)
    mask_1 = (y == 1)
    
    n0 = np.sum(mask_0)
    n1 = np.sum(mask_1)
    
    # Calculate means for each class
    mean_0 = np.mean(X[mask_0], axis=0)
    mean_1 = np.mean(X[mask_1], axis=0)
    
    # Calculate pooled standard deviation
    std_pooled = np.std(X, axis=0)
    
    # Avoid division by zero
    std_pooled = np.where(std_pooled == 0, 1, std_pooled)
    
    # Point-biserial correlation formula
    r_pb = (mean_1 - mean_0) / std_pooled * np.sqrt((n1 * n0) / (n * n))
    
    return r_pb

def calculate_t_test_with_pvalue(x1: np.ndarray, x2: np.ndarray) -> dict:
    """
    Perform Welch's t-test (independent samples, unequal variances) with p-value.
    
    Hypotheses:
        H0: μ1 = μ2 (no difference between groups)
        H1: μ1 ≠ μ2 (significant difference between groups)
    
    Args:
        x1: First sample (Fraud)
        x2: Second sample (Normal)
        
    Returns:
        Dictionary containing test statistics
    """
    n1, n2 = len(x1), len(x2)
    mean1, mean2 = np.mean(x1), np.mean(x2)
    var1, var2 = np.var(x1, ddof=1), np.var(x2, ddof=1)
    std1, std2 = np.sqrt(var1), np.sqrt(var2)
    
    # Standard error
    se = np.sqrt(var1/n1 + var2/n2)
    
    # t-statistic
    t_stat = (mean1 - mean2) / se
    
    # Degrees of freedom (Welch-Satterthwaite equation)
    df = (var1/n1 + var2/n2)**2 / ((var1/n1)**2/(n1-1) + (var2/n2)**2/(n2-1))
    
    # Approximate p-value using normal distribution for large df
    # For df > 30, t-distribution ≈ normal distribution
    # Two-tailed test
    p_value = erfc(abs(t_stat) / sqrt(2))  # Complementary error function
    
    # Effect size: Cohen's d
    pooled_std = np.sqrt(((n1-1)*var1 + (n2-1)*var2) / (n1 + n2 - 2))
    cohens_d = (mean1 - mean2) / pooled_std if pooled_std > 0 else 0
    
    return {
        't_statistic': t_stat,
        'degrees_of_freedom': df,
        'p_value': p_value,
        'mean_diff': mean1 - mean2,
        'se': se,
        'cohens_d': cohens_d,
        'mean1': mean1,
        'mean2': mean2,
        'std1': std1,
        'std2': std2,
        'n1': n1,
        'n2': n2
    }

def chi_square_test(observed_fraud: np.ndarray, observed_normal: np.ndarray) -> dict:
    """
    Perform Chi-square test for independence.
    
    Args:
        observed_fraud: Observed fraud counts per bin
        observed_normal: Observed normal counts per bin
        
    Returns:
        Dictionary with test statistics
    """
    # Create contingency table
    n_bins = len(observed_fraud)
    total_fraud = np.sum(observed_fraud)
    total_normal = np.sum(observed_normal)
    total_all = total_fraud + total_normal
    
    total_per_bin = observed_fraud + observed_normal
    fraud_ratio = total_fraud / total_all
    normal_ratio = total_normal / total_all
    expected_fraud = total_per_bin * fraud_ratio
    expected_normal = total_per_bin * normal_ratio
    
    # Chi-square statistic
    chi2_fraud = np.sum((observed_fraud - expected_fraud)**2 / (expected_fraud + 1e-10))
    chi2_normal = np.sum((observed_normal - expected_normal)**2 / (expected_normal + 1e-10))
    chi2_statistic = chi2_fraud + chi2_normal
    
    # Degrees of freedom
    df = n_bins - 1
    
    # Critical value for α = 0.05 (approximate)
    # For df > 30, use normal approximation
    if df > 30:
        critical_value = df + 1.96 * np.sqrt(2 * df)  # approximate
    else:
        # Chi-square critical values for common df (α = 0.05)
        chi2_critical_table = {
            1: 3.841, 5: 11.070, 10: 18.307, 15: 24.996, 20: 31.410,
            25: 37.652, 30: 43.773, 35: 49.802, 40: 55.758, 45: 61.656,
            47: 64.001
        }
        # Find closest df
        closest_df = min(chi2_critical_table.keys(), key=lambda x: abs(x - df))
        critical_value = chi2_critical_table[closest_df]
    
    return {
        'chi2_statistic': chi2_statistic,
        'degrees_of_freedom': df,
        'critical_value': critical_value,
        'observed_fraud': observed_fraud,
        'observed_normal': observed_normal,
        'expected_fraud': expected_fraud,
        'expected_normal': expected_normal
    }

def detect_outliers_iqr(data: np.ndarray) -> dict:
    """
    Detect outliers using IQR method.
    
    Args:
        data: 1D array of values
        
    Returns:
        Dictionary with outlier information
    """
    # Calculate quartiles
    q1 = np.percentile(data, 25)
    q3 = np.percentile(data, 75)
    iqr = q3 - q1
    
    # Calculate bounds
    lower_bound = q1 - 1.5 * iqr
    upper_bound = q3 + 1.5 * iqr
    
    # Identify outliers
    outliers_mask = (data < lower_bound) | (data > upper_bound)
    outliers = data[outliers_mask]
    
    # Separate lower and upper outliers
    lower_outliers = data[data < lower_bound]
    upper_outliers = data[data > upper_bound]
    
    return {
        'q1': q1,
        'q3': q3,
        'iqr': iqr,
        'lower_bound': lower_bound,
        'upper_bound': upper_bound,
        'n_outliers': len(outliers),
        'outlier_percentage': (len(outliers) / len(data)) * 100,
        'outliers_mask': outliers_mask,
        'outliers': outliers,
        'n_lower': len(lower_outliers),
        'n_upper': len(upper_outliers),
        'lower_outliers': lower_outliers,
        'upper_outliers': upper_outliers
    }

def detect_outliers_zscore(data: np.ndarray, threshold: float = 3.0) -> dict:
    """
    Detect outliers using Z-score method.
    
    Args:
        data: 1D array of values
        threshold: Z-score threshold (default 3.0)
        
    Returns:
        Dictionary with outlier information
    """
    # Calculate mean and std
    mean = np.mean(data)
    std = np.std(data, ddof=1)
    
    # Calculate z-scores
    z_scores = (data - mean) / std if std > 0 else np.zeros_like(data)
    
    # Identify outliers
    outliers_mask = np.abs(z_scores) > threshold
    outliers = data[outliers_mask]
    
    # Separate lower and upper outliers
    lower_outliers = data[z_scores < -threshold]
    upper_outliers = data[z_scores > threshold]
    
    return {
        'mean': mean,
        'std': std,
        'threshold': threshold,
        'z_scores': z_scores,
        'n_outliers': len(outliers),
        'outlier_percentage': (len(outliers) / len(data)) * 100,
        'outliers_mask': outliers_mask,
        'outliers': outliers,
        'n_lower': len(lower_outliers),
        'n_upper': len(upper_outliers),
        'lower_outliers': lower_outliers,
        'upper_outliers': upper_outliers,
        'lower_bound': mean - threshold * std,
        'upper_bound': mean + threshold * std
    }

def standardize_feature(train_data: np.ndarray, test_data: np.ndarray) -> tuple:
    """
    Standardize features using train statistics.
    
    Args:
        train_data: Training data (1D array)
        test_data: Test data (1D array)
        
    Returns:
        (train_scaled, test_scaled, mean, std)
    """
    # Calculate statistics from TRAIN only
    mean = np.mean(train_data)
    std = np.std(train_data, ddof=1)  # Sample std
    
    # Avoid division by zero
    if std == 0:
        std = 1.0
    
    # Standardize both sets using TRAIN statistics
    train_scaled = (train_data - mean) / std
    test_scaled = (test_data - mean) / std
    
    return train_scaled, test_scaled, mean, std

def calculate_class_weights(y: np.ndarray, method: str = 'balanced') -> dict:
    """
    Calculate class weights for imbalanced dataset.
    
    Args:
        y: Target array
        method: 'balanced' or 'custom'
        
    Returns:
        Dictionary mapping class labels to weights
    """
    unique_classes, counts = np.unique(y, return_counts=True)
    n_samples = len(y)
    n_classes = len(unique_classes)
    
    if method == 'balanced':
        # Sklearn formula: n_samples / (n_classes * class_count)
        weights = n_samples / (n_classes * counts)
    else:
        raise ValueError(f"Unknown method: {method}")
    
    # Return as dictionary
    weight_dict = {int(cls): float(w) for cls, w in zip(unique_classes, weights)}
    
    return weight_dict

def compute_sample_weights(y: np.ndarray, class_weights: dict) -> np.ndarray:
    """
    Create array of sample weights.
    """
    max_class_label = max(class_weights.keys())
    weights_lookup = np.zeros(max_class_label + 1, dtype=np.float32)
    classes = np.array(list(class_weights.keys()))
    weights = np.array(list(class_weights.values()))
    weights_lookup[classes] = weights
    sample_weights = weights_lookup[y.astype(int)]
    
    return sample_weights

def create_ensemble_bags(X: np.ndarray, 
                         y: np.ndarray, 
                         n_bags: int,
                         random_seed: int = 42) -> list:
    """
    Create ensemble bags using under-sampling.
    
    Each bag contains:
    - ALL minority class samples
    - Random sample of majority class (equal size)
    
    Args:
        X: Feature matrix
        y: Target array
        n_bags: Number of bags to create
        random_seed: Random seed for reproducibility
        
    Returns:
        List of tuples (X_bag, y_bag) for each bag
    """
    # Set random seed
    np.random.seed(random_seed)
    
    # Get indices for each class
    minority_idx = np.where(y == 1)[0]
    majority_idx = np.where(y == 0)[0]
    
    n_minority = len(minority_idx)
    n_majority = len(majority_idx)
    
    bags = []
    
    print(f"Creating {n_bags} bags...")
    print(f"  Each bag: {n_minority} minority + {n_minority} majority = {2*n_minority} total")
    print()
    
    for i in range(n_bags):
        # Sample majority class with replacement
        # (allows reuse if n_bags * n_minority > n_majority)
        sampled_majority_idx = np.random.choice(
            majority_idx, 
            size=n_minority, 
            replace=True
        )
        
        # Combine minority + sampled majority
        bag_idx = np.concatenate([minority_idx, sampled_majority_idx])
        
        # Shuffle indices within bag
        np.random.shuffle(bag_idx)
        
        # Create bag
        X_bag = X[bag_idx]
        y_bag = y[bag_idx]
        
        bags.append((X_bag, y_bag))
        
        # Progress indicator
        if (i + 1) % 100 == 0 or (i + 1) == n_bags:
            print(f"  Created {i+1}/{n_bags} bags")
    
    return bags

def euclidean_distance_matrix(X: np.ndarray) -> np.ndarray:
    """
    Calculate pairwise Euclidean distances efficiently.
    
    Args:
        X: Feature matrix of shape (n_samples, n_features)
        
    Returns:
        Distance matrix of shape (n_samples, n_samples)
    """
    # Calculate squared norms for each sample
    X_squared = np.sum(X**2, axis=1, keepdims=True)
    
    # Calculate pairwise squared distances
    distances_squared = X_squared + X_squared.T - 2 * np.dot(X, X.T)
    
    # Numerical stability: ensure non-negative before sqrt
    distances_squared = np.maximum(distances_squared, 0)
    
    # Take square root
    distances = np.sqrt(distances_squared)
    
    return distances

def find_k_nearest_neighbors(distances: np.ndarray, 
                             k: int, 
                             exclude_self: bool = True) -> np.ndarray:
    """
    Find k nearest neighbors for each sample.
    
    Args:
        distances: Distance matrix (n_samples, n_samples)
        k: Number of neighbors
        exclude_self: If True, exclude sample itself (distance=0)
        
    Returns:
        Indices of k nearest neighbors for each sample (n_samples, k)
    """
    n_samples = distances.shape[0]
    
    if exclude_self:
        # Set diagonal to infinity to exclude self
        distances_copy = distances.copy()
        np.fill_diagonal(distances_copy, np.inf)
    else:
        distances_copy = distances
    
    # Get indices of k smallest distances for each row
    neighbor_indices = np.argpartition(distances_copy, k, axis=1)[:, :k]
    
    return neighbor_indices

def smote_oversample(X_minority: np.ndarray,
                    n_synthetic: int,
                    k_neighbors: int = 5,
                    random_seed: int = 42) -> np.ndarray:
    """
    Generate synthetic samples using SMOTE
    """
    np.random.seed(random_seed)
    
    n_minority, n_features = X_minority.shape
    
    if k_neighbors >= n_minority:
        k_neighbors = n_minority - 1
        print(f"   k_neighbors reduced to {k_neighbors} (n_minority - 1)")
    
    # Step 1: Calculate pairwise distances
    print(f"  → Calculating pairwise distances...")
    distances = euclidean_distance_matrix(X_minority)
    
    # Step 2: Find k nearest neighbors
    print(f"  → Finding {k_neighbors} nearest neighbors...")
    neighbor_indices = find_k_nearest_neighbors(distances, k_neighbors, exclude_self=True)
    
    # Step 3: Generate synthetic samples
    print(f"  → Generating {n_synthetic:,} synthetic samples...")
    
    # Randomly select base samples (with replacement)
    sample_indices = np.random.randint(0, n_minority, size=n_synthetic)
    
    # For each base sample, randomly select one of its k neighbors
    neighbor_choices = np.random.randint(0, k_neighbors, size=n_synthetic)
    
    # Get the actual neighbor indices
    selected_neighbor_indices = neighbor_indices[sample_indices, neighbor_choices]
    
    # Get base samples and their selected neighbors
    base_samples = X_minority[sample_indices]  # (n_synthetic, n_features)
    neighbor_samples = X_minority[selected_neighbor_indices]  # (n_synthetic, n_features)
    
    # Generate random interpolation factors λ ∈ [0, 1]
    lambda_factors = np.random.uniform(0, 1, size=(n_synthetic, 1))
    
    # Create synthetic samples: x_new = x + λ(x_neighbor - x)
    X_synthetic = base_samples + lambda_factors * (neighbor_samples - base_samples)
    
    print(f"  Generated {n_synthetic:,} synthetic samples")
    
    return X_synthetic.astype(np.float32)

def create_squared_features(X: np.ndarray, 
                           feature_indices: list,
                           feature_names_list: list) -> tuple:
    selected_features = X[:, feature_indices]
    squared_features = selected_features ** 2
    new_names = [f"{name}_squared" for name in feature_names_list]
    
    return squared_features, new_names

def create_interaction_features(X: np.ndarray,
                                feature_indices: list,
                                feature_names_list: list) -> tuple:
    """
    Create pairwise interaction features.
    """
    n_features = len(feature_indices)
    idx_i, idx_j = np.triu_indices(n_features, k=1)
    feat_idx_arr = np.array(feature_indices)
    col_indices_i = feat_idx_arr[idx_i]
    col_indices_j = feat_idx_arr[idx_j]
    interaction_features = X[:, col_indices_i] * X[:, col_indices_j]
    new_names = [f"{feature_names_list[i]}_{feature_names_list[j]}" 
                 for i, j in zip(idx_i, idx_j)]
    
    return interaction_features, new_names

def create_aggregate_features(X: np.ndarray,
                              v_start_idx: int = 1,
                              v_end_idx: int = 29) -> tuple:
    """
    Create statistical aggregate features across V1-V28.
    """
    # Extract V features
    V_features = X[:, v_start_idx:v_end_idx]
    
    # Calculate statistics
    V_mean = np.mean(V_features, axis=1, keepdims=True)
    V_median = np.median(V_features, axis=1, keepdims=True)
    V_max_abs = np.max(np.abs(V_features), axis=1, keepdims=True)

    # Stack aggregate features
    aggregate_features = np.hstack([V_mean, V_median, V_max_abs])
    
    feature_names = ['V_mean', 'V_median', 'V_max_abs']
    
    return aggregate_features, feature_names

def create_v11_features(X: np.ndarray, 
                        v11_idx: int) -> tuple:
    """
    Create special features for V11 based on its nonlinear patterns.
    """
    V11 = X[:, v11_idx]
    n_samples = len(V11)
    
    # 1. Squared - captures nonlinear U-shape
    V11_squared = V11 ** 2
    
    # 2. Risk level bins (ordinal encoding)
    V11_abs = np.abs(V11)
    V11_risk_level = np.zeros(n_samples, dtype=np.float32)
    V11_risk_level[V11_abs > 2] = 1.0
    V11_risk_level[V11_abs > 3] = 2.0
    V11_risk_level[V11_abs > 4] = 3.0
    
    # Stack features
    v11_features = np.column_stack([
        V11_squared,
        V11_risk_level
    ])
    
    feature_names = [
        'V11_squared',
        'V11_risk_level'
    ]
    
    return v11_features, feature_names

def calculate_target_correlation(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """
    Calculate Pearson correlation using Matrix Operations.
    """
    # X_centered shape: (n_samples, n_features)
    X_mean = np.mean(X, axis=0)
    X_centered = X - X_mean
    
    # y_centered shape: (n_samples,)
    y_mean = np.mean(y)
    y_centered = y - y_mean
    
    # (n_features, n_samples) @ (n_samples,) -> (n_features,)
    numerator = X_centered.T @ y_centered 
    
    # Sum squares for X along axis 0 -> (n_features,)
    SS_X = np.sum(X_centered**2, axis=0)
    # Sum squares for y -> scalar
    SS_y = np.sum(y_centered**2)
    
    denominator = np.sqrt(SS_X * SS_y)
    
    with np.errstate(divide='ignore', invalid='ignore'):
        correlations = np.where(denominator != 0, numerator / denominator, 0)
        
    return correlations