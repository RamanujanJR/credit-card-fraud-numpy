import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import List, Tuple, Dict, Any

# Matplotlib configuration
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

def plot_feature_distributions(X: np.ndarray, 
                               feature_names: List[str], 
                               features_to_plot: List[str], 
                               stats: dict):
    """
    Visualize distributions of specific features with statistics.
    Corresponds to Section 1.4.
    """
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    fig.suptitle('Feature Distribution Analysis', fontsize=16, fontweight='bold', y=0.995)

    for idx, (ax, feature_name) in enumerate(zip(axes.flat, features_to_plot)):
        if feature_name in feature_names:
            feature_idx = feature_names.index(feature_name)
            feature_data = X[:, feature_idx]
            
            # Histogram
            ax.hist(feature_data, bins=50, color='steelblue', alpha=0.7, edgecolor='black')
            ax.set_title(f'{feature_name} Distribution', fontweight='bold')
            ax.set_xlabel('Value')
            ax.set_ylabel('Frequency')
            ax.grid(axis='y', alpha=0.3)
            
            # Add statistics text
            stats_text = f"Mean: {stats['mean'][feature_idx]:.2f}\n"
            stats_text += f"Std: {stats['std'][feature_idx]:.2f}\n"
            stats_text += f"Range: [{stats['min'][feature_idx]:.2f}, {stats['max'][feature_idx]:.2f}]"
            ax.text(0.98, 0.97, stats_text, transform=ax.transAxes,
                    verticalalignment='top', horizontalalignment='right',
                    bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5),
                    fontsize=8)
    
    plt.tight_layout()
    plt.show()

def plot_class_distribution(y: np.ndarray):
    """
    Visualize class distribution (Bar, Pie, Log Scale).
    Corresponds to Section 1.5.
    """
    class_counts = np.bincount(y.astype(int))
    
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle('Class Distribution Visualization', fontsize=16, fontweight='bold')

    # 1. Bar Chart
    ax1 = axes[0]
    bars = ax1.bar(['Normal (0)', 'Fraud (1)'], class_counts, 
                    color=['#2ecc71', '#e74c3c'], alpha=0.8, edgecolor='black', linewidth=1.5)
    ax1.set_ylabel('Count', fontsize=12, fontweight='bold')
    ax1.set_title('Transaction Count by Class', fontsize=12, fontweight='bold')
    ax1.grid(axis='y', alpha=0.3)

    for bar, count in zip(bars, class_counts):
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height,
                 f'{count:,}\n({count/len(y)*100:.2f}%)',
                 ha='center', va='bottom', fontsize=10, fontweight='bold')

    # 2. Pie Chart
    ax2 = axes[1]
    colors_pie = ['#2ecc71', '#e74c3c']
    explode = (0, 0.1)
    ax2.pie(class_counts, explode=explode, labels=['Normal', 'Fraud'],
            colors=colors_pie, autopct='%1.2f%%', startangle=90,
            textprops={'fontsize': 11, 'fontweight': 'bold'})
    ax2.set_title('Class Distribution Percentage', fontsize=12, fontweight='bold')

    # 3. Log Scale Bar Chart
    ax3 = axes[2]
    bars_log = ax3.bar(['Normal (0)', 'Fraud (1)'], class_counts,
                       color=['#2ecc71', '#e74c3c'], alpha=0.8, edgecolor='black', linewidth=1.5)
    ax3.set_yscale('log')
    ax3.set_ylabel('Count (Log Scale)', fontsize=12, fontweight='bold')
    ax3.set_title('Transaction Count (Log Scale)', fontsize=12, fontweight='bold')
    ax3.grid(axis='y', alpha=0.3)

    for bar, count in zip(bars_log, class_counts):
        height = bar.get_height()
        ax3.text(bar.get_x() + bar.get_width()/2., height,
                 f'{count:,}',
                 ha='center', va='bottom', fontsize=10, fontweight='bold')

    plt.tight_layout()
    plt.show()

def plot_correlation_heatmap(correlation_matrix: np.ndarray, feature_names: List[str]):
    """
    Plot full correlation heatmap.
    Corresponds to Section 2.2.
    """
    fig, ax = plt.subplots(figsize=(20, 18))
    sns.heatmap(correlation_matrix, 
                xticklabels=feature_names,
                yticklabels=feature_names,
                cmap='coolwarm',
                center=0,
                vmin=-1, vmax=1,
                square=True,
                linewidths=0.1,
                cbar_kws={'label': 'Correlation Coefficient'},
                ax=ax)

    ax.set_title('Complete Feature Correlation Matrix', fontsize=16, fontweight='bold', pad=20)
    plt.xticks(rotation=90, ha='right', fontsize=8)
    plt.yticks(rotation=0, fontsize=8)
    plt.tight_layout()
    plt.show()

def plot_fraud_vs_normal_comparison(X_normal: np.ndarray, 
                                    X_fraud: np.ndarray, 
                                    feature_names: List[str],
                                    features_to_plot: List[str],
                                    comparison_stats: dict):
    """
    Visualize overlapping histograms for fraud vs normal.
    Corresponds to Section 2.3.
    """
    fig, axes = plt.subplots(3, 2, figsize=(16, 14))
    fig.suptitle('Distribution Comparison: Fraud vs Non-Fraud Transactions', 
                 fontsize=16, fontweight='bold', y=0.995)

    for idx, feature_name in enumerate(features_to_plot):
        if idx >= 6: break # Limit to 6 plots
        row = idx // 2
        col = idx % 2
        ax = axes[row, col]
        
        feature_idx = feature_names.index(feature_name)
        normal_data = X_normal[:, feature_idx]
        fraud_data = X_fraud[:, feature_idx]
        
        all_data = np.concatenate([normal_data, fraud_data])
        bins = np.linspace(np.percentile(all_data, 1), np.percentile(all_data, 99), 50)
        
        ax.hist(normal_data, bins=bins, alpha=0.6, label='Normal (0)', 
                color='green', edgecolor='black', linewidth=0.5, density=True)
        ax.hist(fraud_data, bins=bins, alpha=0.6, label='Fraud (1)', 
                color='red', edgecolor='black', linewidth=0.5, density=True)
        
        # Add mean lines
        ax.axvline(comparison_stats[feature_name]['normal']['mean'], 
                   color='darkgreen', linestyle='--', linewidth=2, label='Normal Mean')
        ax.axvline(comparison_stats[feature_name]['fraud']['mean'], 
                   color='darkred', linestyle='--', linewidth=2, label='Fraud Mean')
        
        ax.set_title(f'{feature_name}', fontweight='bold', fontsize=12)
        ax.set_xlabel('Value', fontsize=10)
        ax.set_ylabel('Density', fontsize=10)
        ax.legend(loc='best', fontsize=8)
        ax.grid(axis='y', alpha=0.3)
        
        stats_text = f"Normal: μ={comparison_stats[feature_name]['normal']['mean']:.2f}\n"
        stats_text += f"Fraud:  μ={comparison_stats[feature_name]['fraud']['mean']:.2f}\n"
        stats_text += f"Δ = {comparison_stats[feature_name]['diff_mean']:.2f}"
        
        ax.text(0.98, 0.97, stats_text, transform=ax.transAxes,
                verticalalignment='top', horizontalalignment='right',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.7),
                fontsize=8, family='monospace')

    plt.tight_layout()
    plt.show()

def plot_time_analysis(bin_fraud_rates: np.ndarray, 
                       bin_normal_counts: np.ndarray,
                       bin_fraud_counts: np.ndarray,
                       mean_fraud_rate: float,
                       std_fraud_rate: float,
                       n_bins: int,
                       bin_hours: int):
    """
    Visualize time-based patterns (Line, Bar, Heatmap).
    Corresponds to Section 2.5.
    """
    fig, axes = plt.subplots(2, 2, figsize=(18, 12))
    fig.suptitle('Time-Based Fraud Analysis', fontsize=16, fontweight='bold')

    # 1. Line chart: Fraud rate over time
    ax1 = axes[0, 0]
    time_labels = [f"{i*bin_hours}" for i in range(n_bins)]
    ax1.plot(range(n_bins), bin_fraud_rates, marker='o', linewidth=2, 
             markersize=6, color='red', label='Fraud Rate')
    ax1.axvline(mean_fraud_rate, color='blue', linestyle='--', linewidth=2, 
                label=f'Mean Rate ({mean_fraud_rate:.3f}%)')
    ax1.axhline(mean_fraud_rate + std_fraud_rate, color='orange', linestyle=':', 
                linewidth=1.5, label='μ + σ', alpha=0.7)
    ax1.axhline(mean_fraud_rate - std_fraud_rate, color='orange', linestyle=':', 
                linewidth=1.5, label='μ - σ', alpha=0.7)
    ax1.fill_between(range(n_bins), mean_fraud_rate - std_fraud_rate, 
                     mean_fraud_rate + std_fraud_rate, alpha=0.2, color='orange')
    ax1.set_xlabel('Time Bin (hours)', fontsize=11, fontweight='bold')
    ax1.set_ylabel('Fraud Rate (%)', fontsize=11, fontweight='bold')
    ax1.set_title('Fraud Rate Over Time', fontsize=12, fontweight='bold')
    ax1.set_xticks(range(0, n_bins, max(1, n_bins//10)))
    ax1.set_xticklabels([time_labels[i] for i in range(0, n_bins, max(1, n_bins//10))], rotation=45)
    ax1.legend()
    ax1.grid(alpha=0.3)

    # 2. Bar chart: Transaction volume over time
    ax2 = axes[0, 1]
    width = 0.8
    x = np.arange(n_bins)
    ax2.bar(x, bin_normal_counts, width, label='Normal', color='green', alpha=0.7)
    ax2.bar(x, bin_fraud_counts, width, bottom=bin_normal_counts, 
            label='Fraud', color='red', alpha=0.7)
    ax2.set_xlabel('Time Bin (hours)', fontsize=11, fontweight='bold')
    ax2.set_ylabel('Number of Transactions', fontsize=11, fontweight='bold')
    ax2.set_title('Transaction Volume by Time', fontsize=12, fontweight='bold')
    ax2.set_xticks(range(0, n_bins, max(1, n_bins//10)))
    ax2.set_xticklabels([time_labels[i] for i in range(0, n_bins, max(1, n_bins//10))], rotation=45)
    ax2.legend()
    ax2.grid(axis='y', alpha=0.3)

    # 3. Heatmap
    ax3 = axes[1, 0]
    hours_per_day = 24 // bin_hours
    n_days = int(np.ceil(n_bins / hours_per_day))
    target_size = n_days * hours_per_day
    
    fraud_rate_grid = np.pad(
        bin_fraud_rates, 
        (0, target_size - len(bin_fraud_rates)), 
        mode='constant', 
        constant_values=0
    ).reshape(n_days, hours_per_day)

    im = ax3.imshow(fraud_rate_grid, cmap='YlOrRd', aspect='auto')
    ax3.set_xlabel('Time of Day (4-hour bins)', fontsize=11, fontweight='bold')
    ax3.set_ylabel('Day', fontsize=11, fontweight='bold')
    ax3.set_title('Fraud Rate Heatmap (by Day and Time)', fontsize=12, fontweight='bold')
    ax3.set_xticks(range(hours_per_day))
    ax3.set_xticklabels([f"{i*bin_hours}-{(i+1)*bin_hours}h" for i in range(hours_per_day)], rotation=45)
    ax3.set_yticks(range(n_days))
    ax3.set_yticklabels([f"Day {i+1}" for i in range(n_days)])
    plt.colorbar(im, ax=ax3, label='Fraud Rate (%)')

    # 4. Box plot
    ax4 = axes[1, 1]
    ax4.boxplot([bin_fraud_rates], vert=True, patch_artist=True,
                boxprops=dict(facecolor='lightcoral', alpha=0.7),
                medianprops=dict(color='darkred', linewidth=2))
    ax4.axhline(mean_fraud_rate, color='blue', linestyle='--', linewidth=2, 
                label=f'Mean: {mean_fraud_rate:.3f}%')
    ax4.set_ylabel('Fraud Rate (%)', fontsize=11, fontweight='bold')
    ax4.set_title('Fraud Rate Distribution Across Time Bins', fontsize=12, fontweight='bold')
    ax4.set_xticklabels(['All Time Bins'])
    ax4.legend()
    ax4.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    plt.show()

def plot_outlier_detection_iqr(amount_normal: np.ndarray, 
                               amount_fraud: np.ndarray,
                               amount_all: np.ndarray,
                               iqr_all: dict,
                               iqr_normal: dict,
                               iqr_fraud: dict,
                               outlier_composition: list,
                               fraud_rates: list,
                               overall_fraud_rate: float):
    """
    Visualize IQR outlier detection results.
    Corresponds to Section 3.1.
    """
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle('IQR Method: Outlier Detection for Amount Feature', 
                 fontsize=16, fontweight='bold')

    # 1. Box plot comparison
    ax1 = axes[0, 0]
    bp = ax1.boxplot([amount_normal, amount_fraud], labels=['Normal', 'Fraud'], 
                     patch_artist=True, showfliers=True,
                     flierprops=dict(marker='o', markersize=3, alpha=0.5))
    bp['boxes'][0].set_facecolor('lightgreen')
    bp['boxes'][1].set_facecolor('lightcoral')
    ax1.set_ylabel('Amount ($)', fontsize=11, fontweight='bold')
    ax1.set_title('Box Plot: Amount Distribution by Class', fontsize=12, fontweight='bold')
    ax1.grid(axis='y', alpha=0.3)
    
    stats_text = f"Normal:\n  Q1=${iqr_normal['q1']:.0f}, Q3=${iqr_normal['q3']:.0f}\n"
    stats_text += f"  Outliers: {iqr_normal['n_outliers']:,} ({iqr_normal['outlier_percentage']:.1f}%)\n\n"
    stats_text += f"Fraud:\n  Q1=${iqr_fraud['q1']:.0f}, Q3=${iqr_fraud['q3']:.0f}\n"
    stats_text += f"  Outliers: {iqr_fraud['n_outliers']:,} ({iqr_fraud['outlier_percentage']:.1f}%)"
    ax1.text(0.98, 0.97, stats_text, transform=ax1.transAxes,
             verticalalignment='top', horizontalalignment='right',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.7),
             fontsize=8, family='monospace')

    # 2. Histogram with bounds
    ax2 = axes[0, 1]
    bins = np.linspace(0, np.percentile(amount_all, 99), 50)
    ax2.hist(amount_normal, bins=bins, alpha=0.6, label='Normal', 
             color='green', edgecolor='black', linewidth=0.5, density=True)
    ax2.hist(amount_fraud, bins=bins, alpha=0.6, label='Fraud', 
             color='red', edgecolor='black', linewidth=0.5, density=True)
    ax2.axvline(iqr_all['upper_bound'], color='red', linestyle='--', 
                linewidth=2, label=f'Upper Bound (${iqr_all["upper_bound"]:.0f})')
    if iqr_all['lower_bound'] > 0:
        ax2.axvline(iqr_all['lower_bound'], color='blue', linestyle='--', 
                    linewidth=2, label=f'Lower Bound (${iqr_all["lower_bound"]:.0f})')
    ax2.set_xlabel('Amount ($)', fontsize=11, fontweight='bold')
    ax2.set_ylabel('Density', fontsize=11, fontweight='bold')
    ax2.set_title('Amount Distribution with IQR Bounds', fontsize=12, fontweight='bold')
    ax2.legend(fontsize=9)
    ax2.grid(axis='y', alpha=0.3)

    # 3. Outlier composition pie chart
    ax3 = axes[1, 0]
    labels = [f'Normal\n{outlier_composition[0]:,}',
              f'Fraud\n{outlier_composition[1]:,}']
    colors = ['lightgreen', 'lightcoral']
    explode = (0, 0.1)
    ax3.pie(outlier_composition, labels=labels, colors=colors, explode=explode,
            autopct='%1.1f%%', startangle=90, textprops={'fontsize': 10, 'fontweight': 'bold'})
    ax3.set_title(f'Outlier Composition', fontsize=12, fontweight='bold')

    # 4. Fraud rate comparison bar chart
    ax4 = axes[1, 1]
    categories = ['Overall\nDataset', 'Outliers\n(IQR)', 'Upper\nOutliers']
    colors_bar = ['gray', 'orange', 'red']
    bars = ax4.bar(categories, fraud_rates, color=colors_bar, alpha=0.7, edgecolor='black', linewidth=1.5)
    ax4.set_ylabel('Fraud Rate (%)', fontsize=11, fontweight='bold')
    ax4.set_title('Fraud Rate Comparison', fontsize=12, fontweight='bold')
    ax4.grid(axis='y', alpha=0.3)
    
    for bar, rate in zip(bars, fraud_rates):
        height = bar.get_height()
        ax4.text(bar.get_x() + bar.get_width()/2., height,
                 f'{rate:.2f}%', ha='center', va='bottom', fontsize=10, fontweight='bold')

    plt.tight_layout()
    plt.show()

def plot_resampling_results(before_counts: list, 
                            after_counts: list, 
                            X_minority: np.ndarray,
                            X_synthetic: np.ndarray,
                            feature_names: List[str]):
    """
    Visualize SMOTE/Resampling results.
    Corresponds to Section 4.4.
    """
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    
    # 1. Class distribution: Before vs After
    ax1 = axes[0, 0]
    x = np.arange(2)
    width = 0.35
    bars1 = ax1.bar(x - width/2, before_counts, width,
                    label='Before SMOTE', color='#3498db', alpha=0.7, edgecolor='black')
    bars2 = ax1.bar(x + width/2, after_counts, width,
                    label='After SMOTE', color='#e74c3c', alpha=0.7, edgecolor='black')
    ax1.set_ylabel('Number of Samples')
    ax1.set_title('Class Distribution: Before vs After SMOTE', fontweight='bold')
    ax1.set_xticks(x)
    ax1.set_xticklabels(['Normal', 'Fraud'])
    ax1.legend()
    ax1.set_yscale('log')
    ax1.grid(axis='y', alpha=0.3)
    
    # Feature distributions (V17 & V14)
    v17_idx = feature_names.index('V17') if 'V17' in feature_names else 0
    v14_idx = feature_names.index('V14') if 'V14' in feature_names else 0
    
    ax4 = axes[1, 0]
    ax4.hist(X_minority[:, v17_idx], bins=30, alpha=0.6, 
             label='Original', color='#3498db', edgecolor='black', density=True)
    ax4.hist(X_synthetic[:, v17_idx], bins=30, alpha=0.6,
             label='Synthetic', color='#e74c3c', edgecolor='black', density=True)
    ax4.set_title('Feature Distribution: V17', fontweight='bold')
    ax4.legend()
    
    ax5 = axes[1, 1]
    ax5.hist(X_minority[:, v14_idx], bins=30, alpha=0.6,
             label='Original', color='#3498db', edgecolor='black', density=True)
    ax5.hist(X_synthetic[:, v14_idx], bins=30, alpha=0.6,
             label='Synthetic', color='#e74c3c', edgecolor='black', density=True)
    ax5.set_title('Feature Distribution: V14', fontweight='bold')
    ax5.legend()
    
    # Scatter plot
    ax6 = axes[1, 2]
    ax6.scatter(X_minority[:, v17_idx], X_minority[:, v14_idx],
                c='#3498db', alpha=0.6, s=30, label='Original', edgecolors='black', linewidth=0.5)
    ax6.scatter(X_synthetic[:, v17_idx], X_synthetic[:, v14_idx],
                c='#e74c3c', alpha=0.4, s=20, label='Synthetic', edgecolors='none')
    ax6.set_xlabel('V17')
    ax6.set_ylabel('V14')
    ax6.set_title('Synthetic Samples in Feature Space', fontweight='bold')
    ax6.legend()
    
    plt.tight_layout()
    plt.show()

def plot_threshold_impact(thresholds: list, 
                          recalls: list, 
                          precisions: list, 
                          f1_scores: list, 
                          f2_scores: list,
                          fpr_roc: np.ndarray,
                          tpr_roc: np.ndarray,
                          auc_roc: float,
                          best_model_name: str):
    """
    Visualize threshold impact (Recall/Precision, F-scores, ROC).
    Corresponds to Section 7.2.
    """
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle(f'Threshold Impact Analysis: {best_model_name}', fontsize=16, fontweight='bold')

    # Plot 1: Recall vs Precision
    ax1 = axes[0, 0]
    ax1.plot(thresholds, recalls, 'o-', linewidth=2, markersize=8, label='Recall', color='#2ecc71')
    ax1.plot(thresholds, precisions, 's-', linewidth=2, markersize=8, label='Precision', color='#e74c3c')
    ax1.axvline(x=0.5, color='gray', linestyle='--', alpha=0.5, label='Default (0.5)')
    ax1.set_xlabel('Threshold')
    ax1.set_ylabel('Score')
    ax1.set_title('Recall vs Precision Trade-off', fontweight='bold')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    ax1.set_ylim(0, 1.05)

    # Plot 2: F1 vs F2
    ax2 = axes[0, 1]
    ax2.plot(thresholds, f1_scores, 'o-', linewidth=2, markersize=8, label='F1-Score', color='#3498db')
    ax2.plot(thresholds, f2_scores, 's-', linewidth=2, markersize=8, label='F2-Score', color='#9b59b6')
    ax2.axvline(x=0.5, color='gray', linestyle='--', alpha=0.5, label='Default (0.5)')
    ax2.set_title('F-Scores vs Threshold', fontweight='bold')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    ax2.set_ylim(0, 1.05)

    # Plot 4: ROC Curve (omitting PR curve for brevity in function, but can include)
    ax4 = axes[1, 1]
    ax4.plot(fpr_roc, tpr_roc, linewidth=2, color='#16a085', label=f'ROC (AUC={auc_roc:.4f})')
    ax4.plot([0, 1], [0, 1], 'k--', linewidth=1, alpha=0.5, label='Random')
    ax4.set_xlabel('False Positive Rate')
    ax4.set_ylabel('True Positive Rate')
    ax4.set_title('ROC Curve', fontweight='bold')
    ax4.legend(loc='lower right')
    ax4.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()