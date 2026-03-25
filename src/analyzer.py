import numpy as np
import cv2
from skimage.morphology import skeletonize

class InfarctAnalyzer:
    def __init__(self, sensitivity=0.2):
        self.sensitivity = sensitivity

    def analyze_symmetry(self, mask):
        """Analyzes symmetry using skeletonization to detect contiguous branch drop-offs (infarcts)."""
        h, w = mask.shape
        mid = w // 2
        left_side = mask[:, :mid]
        right_side = mask[:, mid:]
        
        # 1. Skeletonize to find the actual vascular pathways (1-pixel thick)
        left_skel = (skeletonize(left_side > 0) * 255).astype(np.uint8)
        right_skel = (skeletonize(right_side > 0) * 255).astype(np.uint8)
        
        left_skel_mirrored = cv2.flip(left_skel, 1)
        left_side_mirrored = cv2.flip(left_side, 1)
        
        # 2. To allow natural human asymmetry/spatial shifting, we dilate the ORIGINAL thick masks.
        # A missing branch is defined as a pathway (skeleton) existing on one side, but NOTHING 
        # (not even a shifted vessel) existing within a 5-pixel radius on the opposite side.
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)) # ~3px radius of tolerance
        left_dilated = cv2.dilate(left_side_mirrored, kernel)
        right_dilated = cv2.dilate(right_side, kernel)
        
        # 3. Discontinuity detection (where the pathway drops off)
        missing_from_right = cv2.subtract(left_skel_mirrored, right_dilated)
        missing_from_left = cv2.subtract(right_skel, left_dilated)
        
        loss_skel_combined = cv2.bitwise_or(missing_from_left, missing_from_right)
        
        # 4. Find the largest contiguous missing vascular branch
        # Since these are 1-pixel thick skeletons, the contour area equals the length of the branch!
        contours, _ = cv2.findContours(loss_skel_combined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        max_missing_length = 0.0
        if contours:
            # Filter out tiny insignificant pathway diffs (noise) < 10 pixels long
            lengths = [cv2.contourArea(c) for c in contours]
            lengths = [l for l in lengths if l > 10]
            if lengths:
                max_missing_length = max(lengths)
            
        # Total expected vasculature approximated by sum of healthier side's skeleton
        healthy_pathway_length = max(np.sum(left_skel), np.sum(right_skel)) / 255.0
        
        # OI is the length of the single largest missing branch / total pathway length
        oi = max_missing_length / (healthy_pathway_length + 1e-8)
        
        # Determine strict status
        detected = oi > 0.08

        # 5. For the visual diagnostic report, we slightly dilate the missing skeletons so they are visible
        visual_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        vis_left = cv2.dilate(missing_from_left, visual_kernel)
        vis_right = cv2.dilate(missing_from_right, visual_kernel)
        
        visual_loss = np.zeros_like(mask)
        visual_loss[:, :mid] = cv2.flip(vis_left, 1)
        visual_loss[:, mid:] = vis_right

        return {"oi": float(oi), "detected": detected, "loss": visual_loss}