import matplotlib.pyplot as plt
import numpy as np
import cv2

def save_diagnostic_report(original_img, vessel_mask, loss_map, oi, status, save_path):
    """
    Creates a side-by-side comparison for the final report.
    """
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    
    # 1. Original Image
    axes[0].imshow(original_img, cmap='gray')
    axes[0].set_title("Original 2D TOF-MRA")
    axes[0].axis('off')
    
    # 2. Segmented Vessel Tree
    axes[1].imshow(vessel_mask, cmap='hot')
    axes[1].set_title("AI-Segmented Vasculature")
    axes[1].axis('off')
    
    # Detection Overlay
    img_display = (original_img * 255).astype(np.uint8)
    overlay = cv2.cvtColor(img_display, cv2.COLOR_GRAY2BGR)
    
    # Highlight missing vessels in red across the entire image
    overlay[loss_map > 0] = [255, 0, 0] 
    
    axes[2].imshow(overlay)
    axes[2].set_title(f"Detection Map (OI: {oi:.2f})")
    axes[2].axis('off')
    
    plt.suptitle(f"Infarct Inference Report: {status}", fontsize=16)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

def plot_metrics(metrics_dict, save_path):
    """
    Plots evaluation metrics as a bar chart.
    """
    keys = list(metrics_dict.keys())
    values = list(metrics_dict.values())

    plt.figure(figsize=(10, 6))
    bars = plt.bar(keys, values, color=['#4287f5', '#42f560', '#f5bc42', '#f54242', '#b342f5'])
    
    plt.ylim(0, 1.0)
    plt.title('Evaluation Metrics')
    plt.ylabel('Score')
    
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.2f}',
                ha='center', va='bottom')
    
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
