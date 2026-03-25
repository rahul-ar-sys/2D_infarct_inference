import numpy as np
import torch

class InfarctMetrics:
    def __init__(self, smooth=1e-8):
        self.smooth = smooth

    def _convert_to_numpy(self, x):
        if torch.is_tensor(x):
            return x.detach().cpu().numpy()
        return np.array(x)

    def calculate_results(self, y_true, y_pred):
        """
        Calculates a suite of segmentation metrics.
        Args:
            y_true: Ground truth mask (0 or 1)
            y_pred: Predicted mask (0 or 1)
        """
        y_true = self._convert_to_numpy(y_true).flatten()
        y_pred = self._convert_to_numpy(y_pred).flatten()

        # Ensure binary
        y_true = (y_true > 0).astype(np.uint8)
        y_pred = (y_pred > 0).astype(np.uint8)

        # Intersection and Union
        intersection = np.sum(y_true * y_pred)
        sum_pred = np.sum(y_pred)
        sum_true = np.sum(y_true)
        
        # Dice Coefficient (F1 Score)
        dice = (2. * intersection + self.smooth) / (sum_true + sum_pred + self.smooth)

        # Intersection over Union (IoU)
        iou = (intersection + self.smooth) / (sum_true + sum_pred - intersection + self.smooth)

        # Pixel Accuracy
        accuracy = np.mean(y_true == y_pred)

        # Precision & Recall
        precision = (intersection + self.smooth) / (sum_pred + self.smooth)
        recall = (intersection + self.smooth) / (sum_true + self.smooth)

        results = {
            "dice": dice,
            "iou": iou,
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall
        }
        return results

    def print_summary(self, results):
        print("\n--- Evaluation Metrics ---")
        for k, v in results.items():
            print(f"{k.capitalize()}: {v:.4f}")
