import numpy as np
import cv2
import os
from pathlib import Path
from skimage.filters import frangi, meijering

def apply_morphology(mask):
    """
    Cleans the mask by bridging small gaps. Avoids MORPH_OPEN to preserve thin arteries.
    """
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    
    # Connected components filter: remove any isolated small noise speckles < 15 pixels
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    for i in range(1, num_labels):
        if stats[i, cv2.CC_STAT_AREA] < 15:
            mask[labels == i] = 0
    return mask

def generate_pseudo_labels(processed_dir, labels_dir):
    proc_p = Path(processed_dir).resolve()
    lbl_p = Path(labels_dir).resolve()
    lbl_p.mkdir(parents=True, exist_ok=True)
    
    files = list(proc_p.glob("*.npy"))
    print(f"Generating advanced dual-filtered pseudo-labels for {len(files)} files...")
    
    for f in files:
        img = np.load(f)
        h, w = img.shape
        
        # Central mask to completely ignore borders and outer skull
        central_mask = np.zeros_like(img, dtype=np.uint8)
        center = (w // 2, h // 2)
        axes = (int(w * 0.40), int(h * 0.45))
        cv2.ellipse(central_mask, center, axes, 0, 0, 360, 1, -1)
        
        # Dual Classical Filtration on the full image
        vesselness = frangi(img)
        neuriteness = meijering(img)
        
        # Normalize to 0-1 range to align the scales
        v1 = (vesselness - np.min(vesselness)) / (np.max(vesselness) - np.min(vesselness) + 1e-8)
        n1 = (neuriteness - np.min(neuriteness)) / (np.max(neuriteness) - np.min(neuriteness) + 1e-8)
        
        # Fusion average
        fused = (v1 + n1) / 2.0
        
        # Only consider continuous topological structures strictly inside the brain
        valid_vessels = fused[central_mask > 0]
        
        if len(valid_vessels) == 0:
            clean_mask = np.zeros_like(img, dtype=np.uint8)
        else:
            # Top 2.5% combined topological structures inside the brain
            thresh_val = np.percentile(valid_vessels, 97.5)
            # Apply threshold and multiply by 255 for standard binary mask format
            binary_mask = ((fused > thresh_val) & (central_mask > 0)).astype(np.uint8) * 255
            
            # Clean up
            clean_mask = apply_morphology(binary_mask)
        
        save_path = lbl_p / f.name
        np.save(save_path, clean_mask)
        print(f"SUCCESS: Saved {f.name}")
        
if __name__ == "__main__":
    base = Path(__file__).resolve().parent.parent
    proc_dir = base / "data" / "processed"
    lbl_dir = base / "data" / "labels"
    generate_pseudo_labels(proc_dir, lbl_dir)
