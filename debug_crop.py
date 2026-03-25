import cv2
import numpy as np
from pathlib import Path

def remove_white_boxes(img):
    # Find very bright regions
    _, bright_mask = cv2.threshold(img, 240, 255, cv2.THRESH_BINARY)
    
    # Find contours of bright regions
    contours, _ = cv2.findContours(bright_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    img_cleaned = img.copy()
    for c in contours:
        area = cv2.contourArea(c)
        x, y, w, h = cv2.boundingRect(c)
        # A box is likely an anonymization artifact if it's large and roughly rectangular
        # Arteries are thin (small area or very non-rectangular)
        if area > 400 and (area / (w * h) > 0.8):
            print(f"  Removing white box at x={x}, y={y}, w={w}, h={h}")
            # Erase the box by filling it with the background color (e.g. median of the whole image or 0)
            cv2.drawContours(img_cleaned, [c], -1, 0, -1)
            # also fill slightly outside it to catch JPEG compression artifacts
            cv2.rectangle(img_cleaned, (x-5, y-5), (x+w+5, y+h+5), 0, -1)
            
    return img_cleaned

def debug_crop(file_path):
    print(f"Processing: {file_path}")
    img = cv2.imread(str(file_path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return
        
    img = remove_white_boxes(img)
    
    img_float = img.astype(np.float32)
    img_std = (img_float - np.mean(img_float)) / (np.std(img_float) + 1e-8)
    img_std = (np.clip(img_std, -2, 2) + 2) / 4

    mask = ((img_std - np.min(img_std)) / (np.max(img_std) - np.min(img_std) + 1e-8) * 255).astype(np.uint8)
    
    _, thresh = cv2.threshold(mask, 15, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if contours:
        cnt = max(contours, key=cv2.contourArea)
        x, y, w, h = cv2.boundingRect(cnt)
        print(f"  Brain bounding box (w={w}, h={h})")

if __name__ == "__main__":
    base = Path(r"c:\Users\rahul\OneDrive\Desktop\2D_infarct_inference\data\raw")
    files = list(base.glob("*.jpeg"))[:3]
    for f in files:
        debug_crop(f)
