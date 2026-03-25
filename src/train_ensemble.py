import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from pathlib import Path
import segmentation_models_pytorch as smp

from dataset import MRADataset
from metrics import InfarctMetrics

def train_model(model, model_name, train_loader, val_loader, device, num_epochs=10):
    print(f"\n--- Training {model_name} ---")
    model = model.to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    metrics_calc = InfarctMetrics()
    
    best_dice = 0.0
    base_dir = Path(__file__).resolve().parent.parent
    model_dir = base_dir / "models"
    model_dir.mkdir(exist_ok=True)
    save_path = model_dir / f"{model_name}_best.pth"

    for epoch in range(num_epochs):
        model.train()
        train_loss = 0.0
        
        for images, masks in train_loader:
            images, masks = images.to(device), masks.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, masks)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item() * images.size(0)
            
        train_loss = train_loss / len(train_loader.dataset)
        
        # Validation
        model.eval()
        val_loss = 0.0
        val_dice = 0.0
        
        with torch.no_grad():
            for images, masks in val_loader:
                images, masks = images.to(device), masks.to(device)
                
                outputs = model(images)
                loss = criterion(outputs, masks)
                val_loss += loss.item() * images.size(0)
                
                preds = torch.sigmoid(outputs) > 0.5
                res = metrics_calc.calculate_results(masks, preds)
                val_dice += res['dice'] * images.size(0)
                
        val_loss = val_loss / len(val_loader.dataset)
        val_dice = val_dice / len(val_loader.dataset)
        
        print(f"Epoch {epoch+1}/{num_epochs} - Train Loss: {train_loss:.4f} - Val Loss: {val_loss:.4f} - Val Dice: {val_dice:.4f}")
        
        if val_dice > best_dice:
            best_dice = val_dice
            torch.save(model.state_dict(), save_path)
            print(f"[{model_name}] Saved Best Model (Dice: {best_dice:.4f})")

def run_ensemble_training():
    base_dir = Path(__file__).resolve().parent.parent
    proc_dir = base_dir / "data" / "processed"
    lbl_dir = base_dir / "data" / "labels"
    
    full_dataset = MRADataset(proc_dir, lbl_dir, augment=True)
    val_size = max(1, int(0.15 * len(full_dataset)))
    train_size = len(full_dataset) - val_size
    train_dataset, val_dataset = random_split(
        full_dataset, [train_size, val_size], 
        generator=torch.Generator().manual_seed(42)
    )
    
    val_dataset.dataset.augment = False
    
    train_loader = DataLoader(train_dataset, batch_size=4, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=2, shuffle=False)

    print(f"Training samples: {train_size}, Validation samples: {val_size}")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Model 1: U-Net ResNet18
    unet = smp.Unet(
        encoder_name="resnet18", 
        encoder_weights="imagenet", 
        in_channels=1, 
        classes=1
    )
    train_model(unet, "unet", train_loader, val_loader, device, num_epochs=4)

    # Model 2: U-Net++ MobileNet_V2
    unetpp = smp.UnetPlusPlus(
        encoder_name="mobilenet_v2", 
        encoder_weights="imagenet", 
        in_channels=1, 
        classes=1
    )
    train_model(unetpp, "unetpp", train_loader, val_loader, device, num_epochs=4)

if __name__ == "__main__":
    run_ensemble_training()
