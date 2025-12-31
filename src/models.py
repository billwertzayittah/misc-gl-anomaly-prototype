"""
Anomaly Detection Models

Implements Isolation Forest, Autoencoder, and Statistical Z-score models.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn
from typing import Tuple, Dict
import warnings
warnings.filterwarnings('ignore')


class Autoencoder(nn.Module):
    """Simple autoencoder for anomaly detection."""
    
    def __init__(self, input_dim: int, encoding_dim: int = 8):
        super(Autoencoder, self).__init__()
        self.encoding_dim = encoding_dim
        
        # Encoder
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, encoding_dim),
        )
        
        # Decoder
        self.decoder = nn.Sequential(
            nn.Linear(encoding_dim, 16),
            nn.ReLU(),
            nn.Linear(16, 32),
            nn.ReLU(),
            nn.Linear(32, input_dim),
        )
    
    def forward(self, x):
        encoded = self.encoder(x)
        decoded = self.decoder(encoded)
        return decoded


class AnomalyDetector:
    """Combined anomaly detection system."""
    
    def __init__(self, random_seed: int = 42):
        self.random_seed = random_seed
        np.random.seed(random_seed)
        torch.manual_seed(random_seed)
        
        self.isolation_forest = None
        self.autoencoder = None
        self.scaler = StandardScaler()
        self.feature_means = None
        self.feature_stds = None
        self.input_dim = None
        
    def fit(self, X: np.ndarray, contamination: float = 0.1):
        """
        Fit all anomaly detection models.
        
        Args:
            X: Feature array (n_samples, n_features)
            contamination: Expected proportion of anomalies for Isolation Forest
        """
        # Standardize features
        X_scaled = self.scaler.fit_transform(X)
        self.input_dim = X_scaled.shape[1]
        
        # Fit Isolation Forest
        self.isolation_forest = IsolationForest(
            contamination=contamination,
            random_state=self.random_seed,
            n_estimators=100,
            max_samples='auto'
        )
        self.isolation_forest.fit(X_scaled)
        
        # Fit Autoencoder
        self.autoencoder = Autoencoder(input_dim=self.input_dim, encoding_dim=8)
        
        # Convert to tensor
        X_tensor = torch.FloatTensor(X_scaled)
        
        # Train autoencoder
        optimizer = torch.optim.Adam(self.autoencoder.parameters(), lr=0.001)
        criterion = nn.MSELoss()
        
        n_epochs = 50
        batch_size = 32
        
        for epoch in range(n_epochs):
            # Shuffle data
            indices = np.random.permutation(len(X_tensor))
            X_shuffled = X_tensor[indices]
            
            # Mini-batch training
            for i in range(0, len(X_shuffled), batch_size):
                batch = X_shuffled[i:i+batch_size]
                
                optimizer.zero_grad()
                reconstructed = self.autoencoder(batch)
                loss = criterion(reconstructed, batch)
                loss.backward()
                optimizer.step()
        
        # Calculate feature statistics for Z-score
        self.feature_means = np.mean(X_scaled, axis=0)
        self.feature_stds = np.std(X_scaled, axis=0)
        # Avoid division by zero
        self.feature_stds = np.where(self.feature_stds < 1e-6, 1.0, self.feature_stds)
    
    def predict_scores(self, X: np.ndarray) -> Dict[str, np.ndarray]:
        """
        Get anomaly scores from all models.
        
        Args:
            X: Feature array (n_samples, n_features)
        
        Returns:
            Dictionary with scores from each model
        """
        if self.isolation_forest is None:
            raise ValueError("Model must be fitted first. Call fit() before predict_scores().")
        
        X_scaled = self.scaler.transform(X)
        
        # Isolation Forest scores (negative scores = more anomalous)
        if_scores = self.isolation_forest.score_samples(X_scaled)
        # Normalize to 0-1 range (lower = more anomalous)
        if_scores_normalized = 1 - (if_scores - if_scores.min()) / (if_scores.max() - if_scores.min() + 1e-6)
        
        # Autoencoder reconstruction error
        self.autoencoder.eval()
        with torch.no_grad():
            X_tensor = torch.FloatTensor(X_scaled)
            reconstructed = self.autoencoder(X_tensor)
            reconstruction_errors = torch.mean((X_tensor - reconstructed) ** 2, dim=1).numpy()
        
        # Normalize reconstruction errors to 0-1 range
        ae_scores_normalized = (reconstruction_errors - reconstruction_errors.min()) / (
            reconstruction_errors.max() - reconstruction_errors.min() + 1e-6
        )
        
        # Z-score based anomaly detection (contextual)
        z_scores = np.abs((X_scaled - self.feature_means) / self.feature_stds)
        # Use maximum z-score across features as anomaly indicator
        z_scores_max = np.max(z_scores, axis=1)
        # Normalize to 0-1 range
        z_scores_normalized = (z_scores_max - z_scores_max.min()) / (
            z_scores_max.max() - z_scores_max.min() + 1e-6
        )
        
        return {
            'isolation_forest': if_scores_normalized,
            'autoencoder': ae_scores_normalized,
            'z_score': z_scores_normalized,
        }
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predict binary anomaly labels.
        
        Args:
            X: Feature array
        
        Returns:
            Binary array (1 = anomaly, 0 = normal)
        """
        scores = self.predict_scores(X)
        # Combine scores (simple average for now)
        combined_scores = (
            scores['isolation_forest'] * 0.4 +
            scores['autoencoder'] * 0.4 +
            scores['z_score'] * 0.2
        )
        # Threshold at 0.5
        return (combined_scores > 0.5).astype(int)


