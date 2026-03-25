import numpy as np
from src.metrics import InfarctMetrics
from src.utils import plot_metrics

def test_metrics():
    print("Running Metrics Test...")

    # 1. Create Dummy Data
    # Shape: (1, 256, 256)
    y_true = np.zeros((256, 256), dtype=np.uint8)
    y_true[50:150, 50:150] = 1 # Square in middle

    # Perfect prediction
    print("\nCase 1: Perfect Prediction")
    metrics = InfarctMetrics()
    res = metrics.calculate_results(y_true, y_true)
    metrics.print_summary(res)
    assert res['dice'] > 0.99
    assert res['iou'] > 0.99

    # No Overlap
    print("\nCase 2: No Overlap")
    y_pred_bad = np.zeros((256, 256), dtype=np.uint8)
    y_pred_bad[200:220, 200:220] = 1
    res = metrics.calculate_results(y_true, y_pred_bad)
    metrics.print_summary(res)
    assert res['dice'] < 0.01

    # Partial Overlap
    print("\nCase 3: Partial Overlap (Shifted)")
    y_pred_shift = np.zeros((256, 256), dtype=np.uint8)
    y_pred_shift[100:200, 100:200] = 1 # Shifted square
    res = metrics.calculate_results(y_true, y_pred_shift)
    metrics.print_summary(res)
    
    # Visualization
    print("\nGenerating Visualization...")
    plot_metrics(res, "metrics_test_plot.png")
    print("Saved metrics_test_plot.png")

if __name__ == "__main__":
    test_metrics()
