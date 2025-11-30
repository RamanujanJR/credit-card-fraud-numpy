import numpy as np
from typing import Dict, Tuple, List, Optional, Union

# =============================================================================
# MATHEMATICAL HELPER FUNCTIONS
# =============================================================================

def sigmoid(z: np.ndarray) -> np.ndarray:
    """
    Numerically stable sigmoid function.
    
    Args:
        z: Linear combination (X @ w + b)
        
    Returns:
        Sigmoid activation in range (0, 1)
    """
    # Numerical stability trick
    z = np.clip(z, -500, 500)  # Prevent extreme values
    
    # Stable computation
    positive = z >= 0
    negative = ~positive
    
    result = np.zeros_like(z, dtype=np.float64)
    
    # For positive z: 1 / (1 + exp(-z))
    result[positive] = 1.0 / (1.0 + np.exp(-z[positive]))
    
    # For negative z: exp(z) / (1 + exp(z))
    exp_z = np.exp(z[negative])
    result[negative] = exp_z / (1.0 + exp_z)
    
    return result

def binary_cross_entropy_loss(y_true: np.ndarray, 
                              y_pred: np.ndarray,
                              weights: np.ndarray = None,
                              epsilon: float = 1e-15) -> float:
    """
    Binary cross-entropy loss with numerical stability.
    
    Args:
        y_true: True labels (0 or 1)
        y_pred: Predicted probabilities in [0, 1]
        weights: Sample weights (optional)
        epsilon: Small constant for numerical stability
        
    Returns:
        Average loss value
    """
    # Clip predictions to avoid log(0)
    y_pred = np.clip(y_pred, epsilon, 1 - epsilon)
    
    # Calculate loss for each sample
    loss = -(y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred))
    
    # Apply sample weights if provided
    if weights is not None:
        loss = loss * weights
        return np.sum(loss) / np.sum(weights)
    else:
        return np.mean(loss)

def compute_gradient(X: np.ndarray,
                    y: np.ndarray, 
                    y_pred: np.ndarray,
                    weights: np.ndarray = None) -> Tuple[np.ndarray, float]:
    """
    Compute gradients for logistic regression.
    
    Args:
        X: Feature matrix (n_samples, n_features)
        y: True labels (n_samples,)
        y_pred: Predicted probabilities (n_samples,)
        weights: Sample weights (n_samples,)
        
    Returns:
        (grad_w, grad_b)
    """
    n_samples = X.shape[0]
    
    # Error term
    error = y_pred - y
    
    # Apply sample weights if provided
    if weights is not None:
        error = error * weights
        total_weight = np.sum(weights)
    else:
        total_weight = n_samples
    
    # Gradient w.r.t weights
    grad_w = (X.T @ error) / total_weight
    
    # Gradient w.r.t bias
    grad_b = np.sum(error) / total_weight
    
    return grad_w, grad_b

# =============================================================================
# LOGISTIC REGRESSION CLASS
# =============================================================================

class LogisticRegression:
    """
    Logistic Regression implemented from scratch using NumPy.
    
    Features:
    - Gradient descent optimization
    - L2 regularization
    - Sample weights support (for class imbalance)
    - Learning rate scheduling
    - Early stopping
    - Training history tracking
    """
    
    def __init__(self,
                 learning_rate: float = 0.01,
                 n_iterations: int = 1000,
                 regularization: float = 0.0,
                 early_stopping: bool = True,
                 patience: int = 10,
                 min_delta: float = 1e-4,
                 verbose: bool = True,
                 random_seed: int = 42):
        self.learning_rate = learning_rate
        self.n_iterations = n_iterations
        self.regularization = regularization
        self.early_stopping = early_stopping
        self.patience = patience
        self.min_delta = min_delta
        self.verbose = verbose
        self.random_seed = random_seed
        
        # Model parameters
        self.weights = None
        self.bias = None
        
        # Training history
        self.history = {
            'train_loss': [],
            'train_accuracy': []
        }
        
        self.n_features_ = None
        self.is_fitted_ = False
    
    def fit(self, 
            X: np.ndarray, 
            y: np.ndarray,
            sample_weights: np.ndarray = None) -> 'LogisticRegression':
        """
        Fit the logistic regression model.
        """
        # Set random seed
        np.random.seed(self.random_seed)
        
        # Get dimensions
        n_samples, n_features = X.shape
        self.n_features_ = n_features
        
        # Initialize parameters with small random values
        self.weights = np.random.randn(n_features) * 0.01
        self.bias = 0.0
        
        # Early stopping variables
        best_loss = np.inf
        patience_counter = 0
        
        if self.verbose:
            print(f"\nTraining Logistic Regression")
            print(f"   Learning rate: {self.learning_rate}")
            print(f"   Max iterations: {self.n_iterations}")
            print(f"   Regularization (λ): {self.regularization}")
            
        # Training loop
        for iteration in range(self.n_iterations):
            # Forward pass
            z = X @ self.weights + self.bias
            y_pred = sigmoid(z)
            
            # Compute loss
            loss = binary_cross_entropy_loss(y, y_pred, sample_weights)
            
            # Add L2 regularization to loss
            if self.regularization > 0:
                l2_penalty = (self.regularization / (2 * n_samples)) * np.sum(self.weights ** 2)
                loss += l2_penalty
            
            # Compute accuracy
            y_pred_binary = (y_pred >= 0.5).astype(int)
            accuracy = np.mean(y_pred_binary == y)
            
            # Store history
            self.history['train_loss'].append(loss)
            self.history['train_accuracy'].append(accuracy)
            
            # Compute gradients
            grad_w, grad_b = compute_gradient(X, y, y_pred, sample_weights)
            
            # Add L2 regularization to gradients
            if self.regularization > 0:
                grad_w += (self.regularization / n_samples) * self.weights
            
            # Update parameters
            self.weights -= self.learning_rate * grad_w
            self.bias -= self.learning_rate * grad_b
            
            # Print progress
            if self.verbose and (iteration % 100 == 0 or iteration == self.n_iterations - 1):
                print(f"   Iter {iteration:4d}: Loss = {loss:.6f}, Accuracy = {accuracy:.4f}")
            
            # Early stopping
            if self.early_stopping:
                if loss < best_loss - self.min_delta:
                    best_loss = loss
                    patience_counter = 0
                else:
                    patience_counter += 1
                
                if patience_counter >= self.patience:
                    if self.verbose:
                        print(f"\n   ⏹️  Early stopping at iteration {iteration}")
                        print(f"   Best loss: {best_loss:.6f}")
                    break
        
        self.is_fitted_ = True
        return self
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predict class probabilities."""
        if not self.is_fitted_:
            raise ValueError("Model must be fitted before prediction!")
        
        if X.shape[1] != self.n_features_:
            raise ValueError(f"Expected {self.n_features_} features, got {X.shape[1]}")
        
        z = X @ self.weights + self.bias
        return sigmoid(z)
    
    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        """Predict binary class labels."""
        probabilities = self.predict_proba(X)
        return (probabilities >= threshold).astype(int)
    
    def get_params(self) -> dict:
        return {
            'weights': self.weights,
            'bias': self.bias,
            'n_features': self.n_features_
        }

# =============================================================================
# EVALUATION METRICS
# =============================================================================

def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """
    Calculate confusion matrix - O(n) complexity.
    Returns 2x2 matrix: [[TN, FP], [FN, TP]]
    """
    TN = np.sum((y_true == 0) & (y_pred == 0))
    FP = np.sum((y_true == 0) & (y_pred == 1))
    FN = np.sum((y_true == 1) & (y_pred == 0))
    TP = np.sum((y_true == 1) & (y_pred == 1))
    
    return np.array([[TN, FP], [FN, TP]], dtype=np.int64)

def calculate_auc_pr(y_true: np.ndarray, y_proba: np.ndarray) -> float:
    """Calculate AUC-PR."""
    sorted_indices = np.argsort(-y_proba)
    y_true_sorted = y_true[sorted_indices]
    
    tp_cumsum = np.cumsum(y_true_sorted)
    fp_cumsum = np.cumsum(1 - y_true_sorted)
    total_positives = np.sum(y_true)
    
    if total_positives == 0:
        return 0.0
    
    precision = tp_cumsum / (tp_cumsum + fp_cumsum + 1e-10)
    recall = tp_cumsum / total_positives
    
    # Add start and end points
    precision = np.concatenate([[1.0], precision])
    recall = np.concatenate([[0.0], recall])
    
    return float(np.trapz(precision, recall))

def calculate_auc_roc(y_true: np.ndarray, y_proba: np.ndarray) -> float:
    """Calculate Area Under ROC Curve."""
    n_pos = np.sum(y_true == 1)
    n_neg = np.sum(y_true == 0)
    
    if n_pos == 0 or n_neg == 0:
        return 0.5
    
    sorted_indices = np.argsort(-y_proba)
    y_true_sorted = y_true[sorted_indices]
    
    # Mann-Whitney U statistic approach
    ranks = np.arange(1, len(y_true) + 1)
    rank_sum_pos = np.sum(ranks[y_true_sorted == 1])
    U = rank_sum_pos - n_pos * (n_pos + 1) / 2
    auc_roc = U / (n_pos * n_neg)
    
    return float(auc_roc)

def precision_recall_curve(y_true: np.ndarray, y_proba: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate PR curve data."""
    sorted_indices = np.argsort(-y_proba)
    y_true_sorted = y_true[sorted_indices]
    y_proba_sorted = y_proba[sorted_indices]
    
    tp_cumsum = np.cumsum(y_true_sorted)
    fp_cumsum = np.cumsum(1 - y_true_sorted)
    total_positives = np.sum(y_true)
    
    precision = tp_cumsum / (tp_cumsum + fp_cumsum + 1e-10)
    recall = tp_cumsum / (total_positives + 1e-10)
    thresholds = y_proba_sorted
    
    return thresholds, precision, recall

def roc_curve(y_true: np.ndarray, y_proba: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate ROC curve data."""
    sorted_indices = np.argsort(-y_proba)
    y_true_sorted = y_true[sorted_indices]
    y_proba_sorted = y_proba[sorted_indices]
    
    tp_cumsum = np.cumsum(y_true_sorted)
    fp_cumsum = np.cumsum(1 - y_true_sorted)
    
    total_positives = np.sum(y_true)
    total_negatives = len(y_true) - total_positives
    
    tpr = tp_cumsum / (total_positives + 1e-10)
    fpr = fp_cumsum / (total_negatives + 1e-10)
    
    tpr = np.concatenate([[0], tpr])
    fpr = np.concatenate([[0], fpr])
    thresholds = np.concatenate([[np.inf], y_proba_sorted])
    
    return thresholds, fpr, tpr

def calculate_metrics(y_true: np.ndarray, 
                     y_pred: np.ndarray,
                     y_proba: np.ndarray = None,
                     epsilon: float = 1e-10) -> dict:
    """
    Calculate comprehensive evaluation metrics.
    """
    cm = confusion_matrix(y_true, y_pred)
    TN, FP, FN, TP = cm[0,0], cm[0,1], cm[1,0], cm[1,1]
    total = TP + TN + FP + FN
    
    accuracy = (TP + TN) / (total + epsilon)
    precision = TP / (TP + FP + epsilon)
    recall = TP / (TP + FN + epsilon)
    specificity = TN / (TN + FP + epsilon)
    
    f1_score = 2 * (precision * recall) / (precision + recall + epsilon)
    f2_score = 5 * (precision * recall) / (4 * precision + recall + epsilon)
    
    # Matthews Correlation Coefficient
    mcc_num = (TP * TN) - (FP * FN)
    mcc_den = np.sqrt((TP + FP) * (TP + FN) * (TN + FP) * (TN + FN))
    mcc = mcc_num / (mcc_den + epsilon)
    
    balanced_accuracy = (recall + specificity) / 2
    g_mean = np.sqrt(recall * specificity)
    
    fpr = FP / (FP + TN + epsilon)
    fnr = FN / (FN + TP + epsilon)
    
    metrics = {
        'confusion_matrix': cm,
        'TN': int(TN), 'FP': int(FP), 'FN': int(FN), 'TP': int(TP),
        'accuracy': float(accuracy),
        'precision': float(precision),
        'recall': float(recall),
        'specificity': float(specificity),
        'f1_score': float(f1_score),
        'f2_score': float(f2_score),
        'mcc': float(mcc),
        'balanced_accuracy': float(balanced_accuracy),
        'g_mean': float(g_mean),
        'fpr': float(fpr),
        'fnr': float(fnr)
    }
    
    if y_proba is not None:
        metrics['auc_pr'] = calculate_auc_pr(y_true, y_proba)
        metrics['auc_roc'] = calculate_auc_roc(y_true, y_proba)
    
    return metrics

def find_optimal_threshold(y_true: np.ndarray, 
                          y_proba: np.ndarray,
                          metric: str = 'f1') -> dict:
    """
    Find optimal threshold to maximize a specific metric.
    """
    thresholds = np.linspace(0.01, 0.99, 99)
    
    # Vectorized calculation for all thresholds
    y_pred_all = (y_proba[:, np.newaxis] >= thresholds[np.newaxis, :]).astype(int)
    y_true_expanded = y_true[:, np.newaxis]
    
    TP = np.sum((y_true_expanded == 1) & (y_pred_all == 1), axis=0)
    FP = np.sum((y_true_expanded == 0) & (y_pred_all == 1), axis=0)
    FN = np.sum((y_true_expanded == 1) & (y_pred_all == 0), axis=0)
    TN = np.sum((y_true_expanded == 0) & (y_pred_all == 0), axis=0)
    
    precision = TP / (TP + FP + 1e-10)
    recall = TP / (TP + FN + 1e-10)
    specificity = TN / (TN + FP + 1e-10)
    
    if metric == 'f1':
        scores = 2 * (precision * recall) / (precision + recall + 1e-10)
    elif metric == 'f2':
        scores = 5 * (precision * recall) / (4 * precision + recall + 1e-10)
    elif metric == 'g_mean':
        scores = np.sqrt(recall * specificity)
    elif metric == 'youden':
        scores = recall + specificity - 1
    
    best_idx = np.argmax(scores)
    best_threshold = thresholds[best_idx]
    best_score = scores[best_idx]
    
    y_pred_best = (y_proba >= best_threshold).astype(int)
    best_metrics = calculate_metrics(y_true, y_pred_best, y_proba)
    
    return {
        'optimal_threshold': best_threshold,
        'optimal_score': best_score,
        'optimal_metrics': best_metrics,
        'all_thresholds': thresholds,
        'all_scores': scores
    }
    
def print_metrics(metrics: dict, model_name: str = "Model"):
    """
    Pretty print all metrics.
    """
    print(f"\n{'='*80}")
    print(f"EVALUATION METRICS: {model_name}")
    print(f"{'='*80}")
    
    # Confusion Matrix Components
    print(f"\nConfusion Matrix Components:")
    print(f"  • True Negatives (TN):  {metrics['TN']:>11,}")
    print(f"  • False Positives (FP): {metrics['FP']:>11,}")
    print(f"  • False Negatives (FN): {metrics['FN']:>11,}")
    print(f"  • True Positives (TP):  {metrics['TP']:>11,}")
    
    # Classification Metrics
    print(f"\nClassification Metrics:")
    print(f"  • Accuracy:           {metrics['accuracy']:.4f} ({metrics['accuracy']*100:.2f}%)")
    print(f"  • Precision:          {metrics['precision']:.4f} ({metrics['precision']*100:.2f}%)")
    print(f"  • Recall (TPR):       {metrics['recall']:.4f} ({metrics['recall']*100:.2f}%)")
    print(f"  • Specificity (TNR):  {metrics['specificity']:.4f} ({metrics['specificity']*100:.2f}%)")
    print(f"  • F1-Score:           {metrics['f1_score']:.4f}")
    print(f"  • F2-Score:           {metrics['f2_score']:.4f}")
    
    # Advanced Metrics
    print(f"\nAdvanced Metrics:")
    print(f"  • MCC:                {metrics['mcc']:.4f}")
    print(f"  • Balanced Accuracy:  {metrics['balanced_accuracy']:.4f}")
    print(f"  • G-Mean:             {metrics['g_mean']:.4f}")
    print(f"  • FPR:                {metrics['fpr']:.4f} ({metrics['fpr']*100:.2f}%)")
    print(f"  • FNR:                {metrics['fnr']:.4f} ({metrics['fnr']*100:.2f}%)")
    
    if 'auc_pr' in metrics:
        print(f"  • AUC-PR:             {metrics['auc_pr']:.4f}")
    
    print(f"{'='*80}")