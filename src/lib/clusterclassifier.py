import torch
from sklearn.base import BaseEstimator
import numpy as np
from scipy.stats import entropy

class ClusterClassifier(BaseEstimator):
    def __init__(self, model: torch.nn.Module, max_samples=50):
        self.model = model
        self.max_samples = max_samples

    def classify(self, z, clusters):
        self.model.eval()

        cluster_predictions = np.zeros(len(z))
        cluster_entropies = {}
        avg_max_probs = {}

        for cluster_id in np.unique(clusters): # Iterate over unique cluster labels
            cluster_indices = np.where(clusters == cluster_id)[0]
            if len(cluster_indices) == 0:
                continue

            # Subsample cluster points
            sub_sample_indices = np.random.choice(
                cluster_indices,
                size=min(self.max_samples, len(cluster_indices)),
                replace=True
            )
            sub_sample = z[sub_sample_indices]

            # Get predictions
            with torch.no_grad():
                outputs = self.model(sub_sample)
                probabilities = torch.softmax(outputs, dim=1)
                _, predicted = torch.max(probabilities, 1)

            # Compute entropy, and max probability
            class_distribution = np.bincount(predicted.cpu().numpy(), minlength=outputs.shape[1])
            class_distribution = class_distribution / class_distribution.sum()
            cluster_entropy = entropy(class_distribution)  # Higher Entropy = more uncertainty
            avg_max_prob = probabilities.max(dim=1).values.mean().item() # Lower Max Prob = more uncertainty
            
            # Store entropy, max_prob and assign predictions
            cluster_entropies[cluster_id] = cluster_entropy
            avg_max_probs[cluster_id] = avg_max_prob

            most_popular = predicted.mode().values.item()  # majority vote
            cluster_predictions[cluster_indices] = most_popular

        return cluster_predictions, cluster_entropies, avg_max_probs