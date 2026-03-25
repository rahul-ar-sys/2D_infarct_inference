import pydicom
import numpy as np
import cv2
import os
from pathlib import Path

class MedicalPreprocessor:
    def __init__(self, output_size=(512, 512)):
        self.output_size = output_size

    def remove_white_boxes(self, img):
        # The image is 0-255 grayscale (float32 at this point)
        # Anonymization boxes are usually solid white (>240)
        _, bright_mask = cv2.threshold(img, 240, 255, cv2.THRESH_BINARY)
        bright_mask = bright_mask.astype(np.uint8) # Required for findContours
        contours, _ = cv2.findContours(bright_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        img_cleaned = img.copy()
        bg_color = float(np.median(img))
        
        for c in contours:
            area = cv2.contourArea(c)
            x, y, w, h = cv2.boundingRect(c)
            # Find large rectangular solid boxes
            if area > 400 and (area / (w * h) > 0.8):
                cv2.drawContours(img_cleaned, [c], -1, bg_color, -1)
                cv2.rectangle(img_cleaned, (x-5, y-5), (x+w+5, y+h+5), bg_color, -1)
                
        return img_cleaned

    def center_brain(self, img):
        """Attempts to crop to the main content (brain)."""
        try:
            # Increase contrast specifically for contour detection
            mask_contrast = ((img - np.min(img)) / (np.max(img) - np.min(img) + 1e-8) * 255).astype(np.uint8)
            _, thresh = cv2.threshold(mask_contrast, 15, 255, cv2.THRESH_BINARY)
            contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            if contours:
                cnt = max(contours, key=cv2.contourArea)
                x, y, w, h = cv2.boundingRect(cnt)
                
                # Make sure the bounding box is a reasonable size
                if (w * h) > (img.shape[0] * img.shape[1] * 0.1):
                    # Shrink bounding box by 10 pixels to completely eliminate outer background edges
                    x_new = min(img.shape[1]-1, x + 10)
                    y_new = min(img.shape[0]-1, y + 10)
                    w_new = max(1, w - 20)
                    h_new = max(1, h - 20)
                    
                    brain_crop = img[y_new:y_new+h_new, x_new:x_new+w_new]
                    # Direct resize avoids adding artificial zero-padding boundaries which trick edge detectors
                    return cv2.resize(brain_crop, self.output_size)
        except Exception as e:
            print(f"Centering failed, using default resize: {e}")
        
        return cv2.resize(img, self.output_size)

    def load_file(self, file_path):
        ext = os.path.splitext(file_path)[1].lower()
        try:
            if ext == '.dcm':
                ds = pydicom.dcmread(file_path)
                img = ds.pixel_array.astype(np.float32)
            elif ext in ['.jpg', '.jpeg', '.png']:
                img = cv2.imread(str(file_path), cv2.IMREAD_GRAYSCALE).astype(np.float32)
            else:
                print(f"Skipping unsupported format: {ext}")
                return None

            if img is None:
                print(f"!! Failed to load: {file_path}")
                return None

            # Remove artifact boxes BEFORE standardization!
            img = self.remove_white_boxes(img)

            # Standardization
            img = (img - np.mean(img)) / (np.std(img) + 1e-8)
            img = (np.clip(img, -2, 2) + 2) / 4

            # CLAHE
            img_8bit = (img * 255).astype(np.uint8)
            clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
            img = clahe.apply(img_8bit).astype(np.float32) / 255.0

            return self.center_brain(img)
        except Exception as e:
            print(f"Error processing {file_path}: {e}")
            return None

    def preprocess_and_save(self, input_dir, output_dir):
        in_p = Path(input_dir).resolve()
        out_p = Path(output_dir).resolve()
        out_p.mkdir(parents=True, exist_ok=True)

        print(f"CHECKING DIRECTORY: {in_p}")
        
        # Look for all variations of extensions
        extensions = ["*.jpg", "*.jpeg", "*.png", "*.dcm", "*.JPG", "*.JPEG", "*.PNG", "*.DCM"]
        files = []
        for ext in extensions:
            found = list(in_p.glob(ext))
            files.extend(found)
        
        print(f"FILES FOUND: {len(files)}")

        for f in files:
            img = self.load_file(str(f))
            if img is not None:
                save_path = out_p / f"{f.stem}.npy"
                np.save(save_path, img)
                print(f"SUCCESS: Saved {save_path.name}")

if __name__ == "__main__":
    # Ensure paths are correct relative to the root
    base = Path(__file__).resolve().parent.parent
    raw = base / "data" / "raw"
    proc = base / "data" / "processed"

    prep = MedicalPreprocessor()
    prep.preprocess_and_save(raw, proc)