import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

def simulate_random_correlation(n_samples=5000, n_slots=12, activation_prob=0.3):
    # Simulate independent random binary activations
    # Shape: (N, K)
    random_activations = np.random.binomial(1, activation_prob, size=(n_samples, n_slots))
    
    # Calculate Pearson Correlation
    corr_matrix = np.corrcoef(random_activations, rowvar=False)
    
    # Plot
    plt.figure(figsize=(10, 8))
    sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='coolwarm', center=0, vmin=-1, vmax=1)
    plt.title(f'Pearson Correlation of Independent Random Variables\n(N={n_samples}, p={activation_prob})')
    plt.tight_layout()
    plt.savefig('random_correlation_simulation.png')
    
    # Calculate statistics of off-diagonal elements
    mask = ~np.eye(n_slots, dtype=bool)
    off_diag = corr_matrix[mask]
    
    print(f"Mean of off-diagonal elements: {np.mean(off_diag):.4f}")
    print(f"Std dev of off-diagonal elements: {np.std(off_diag):.4f}")
    print(f"Max absolute value: {np.max(np.abs(off_diag)):.4f}")

if __name__ == "__main__":
    simulate_random_correlation()
