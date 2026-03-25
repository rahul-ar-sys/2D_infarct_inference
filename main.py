from src.preprocessor import MedicalPreprocessor
from src.inference import InfarctInference
from src.analyzer import InfarctAnalyzer
from src.utils import save_diagnostic_report # Use previous utils code
import numpy as np
from pathlib import Path

def run():
    base = Path(__file__).resolve().parent
    proc_dir, rep_dir = base / "data" / "processed", base / "reports"
    rep_dir.mkdir(exist_ok=True)

    # 1. Clear processed and Re-preprocess
    prep = MedicalPreprocessor()
    prep.preprocess_and_save(base / "data" / "raw", proc_dir)

    # 2. Run Inference
    infer = InfarctInference()
    analyzer = InfarctAnalyzer()

    for f in proc_dir.glob("*.npy"):
        img = np.load(f)
        mask = infer.generate_mask(img)
        res = analyzer.analyze_symmetry(mask)
        
        status = "POSITIVE" if res['detected'] else "NEGATIVE"
        print(f"{f.stem} | Status: {status} | OI: {res['oi']:.3f}")
        save_diagnostic_report(img, mask, res['loss'], res['oi'], status, rep_dir / f"{f.stem}.png")

if __name__ == "__main__":
    run()