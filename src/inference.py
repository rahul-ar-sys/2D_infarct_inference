import torch
import cv2
import numpy as np
import segmentation_models_pytorch as smp
from skimage.filters import frangi, meijering
from pathlib import Path

class InfarctInference:
    def __init__(self):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Load Model 1
        self.unet = smp.Unet(encoder_name="resnet18", encoder_weights=None, in_channels=1, classes=1).to(self.device)
        # Load Model 2
        self.unetpp = smp.UnetPlusPlus(encoder_name="mobilenet_v2", encoder_weights=None, in_channels=1, classes=1).to(self.device)
        
        base = Path(__file__).resolve().parent.parent
        p1 = base / "models" / "unet_best.pth"
        p2 = base / "models" / "unetpp_best.pth"
        
        if p1.exists() and p2.exists():
            print("Loaded Advanced Multi-Layer Model Ensemble.")
            self.unet.load_state_dict(torch.load(p1, map_location=self.device, weights_only=True))
            self.unetpp.load_state_dict(torch.load(p2, map_location=self.device, weights_only=True))
            self.use_ai = True
        else:
            print("WARNING: Ensemble weights not found. Falling back to pure Classical CV Filter Layer.")
            self.use_ai = False
            
        self.unet.eval()
        self.unetpp.eval()

    def apply_morphology(self, mask):
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        # Filter tiny specs but preserve long thin vasculature
        for i in range(1, num_labels):
            if stats[i, cv2.CC_STAT_AREA] < 15:
                mask[labels == i] = 0
        return mask

    def generate_mask(self, img):
        """
        Advanced Multi-Layer Fusion Inference.
        """
        h, w = img.shape
        central_mask = np.zeros_like(img, dtype=np.uint8)
        center = (w // 2, h // 2)
        axes = (int(w * 0.40), int(h * 0.45))
        cv2.ellipse(central_mask, center, axes, 0, 0, 360, 1, -1)
        
        # 1. AI Ensemble Layer
        if self.use_ai:
            tensor = torch.from_numpy(img).unsqueeze(0).unsqueeze(0).to(self.device)
            with torch.no_grad():
                o1 = self.unet(tensor)
                o2 = self.unetpp(tensor)
                
            p1 = torch.sigmoid(o1).squeeze().cpu().numpy()
            p2 = torch.sigmoid(o2).squeeze().cpu().numpy()
            prob_ai = (p1 + p2) / 2.0
        else:
            prob_ai = 1.0
        
        # 2. Classical Filtration Layer
        vesselness = frangi(img)
        neuriteness = meijering(img)
        
        v1 = (vesselness - np.min(vesselness)) / (np.max(vesselness) - np.min(vesselness) + 1e-8)
        n1 = (neuriteness - np.min(neuriteness)) / (np.max(neuriteness) - np.min(neuriteness) + 1e-8)
        prob_cv = (v1 + n1) / 2.0
        
        # 3. Dynamic Fusion Layer
        # Multiplying them guarantees that only highly probable AI points that ACTUALLY look like tubes survive.
        fusion_map = prob_ai * prob_cv
        
        valid_vessels = fusion_map[central_mask > 0]
        if len(valid_vessels) == 0:
            return np.zeros_like(img, dtype=np.uint8)
            
        # Top 2.5% most confident fused signals
        thresh_val = np.percentile(valid_vessels, 97.5)
        
        binary_mask = ((fusion_map > thresh_val) & (central_mask > 0)).astype(np.uint8) * 255
        
        return self.apply_morphology(binary_mask)