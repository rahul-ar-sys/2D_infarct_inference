import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from pathlib import Path
import segmentation_models_pytorch as smp

from dataset import MRADataset
from metrics import InfarctMetrics

def train():
    base_dir = Path(__file__).resolve().parent.parent
    proc_dir = base_dir / "data" / "processed"
    lbl_dir = base_dir / "data" / "labels"
    model_dir = base_dir / "models"
    model_dir.mkdir(exist_ok=True)
    
    # Dataset and DataLoader
    # Only 35 images, we will use 30 for training, 5 for validation
    full_dataset = MRADataset(proc_dir, lbl_dir, augment=True)
    val_size = max(1, int(0.15 * len(full_dataset)))
    train_size = len(full_dataset) - val_size
    train_dataset, val_dataset = random_split(
        full_dataset, [train_size, val_size], 
        generator=torch.Generator().manual_seed(42)
    )
    
    # Disable augmentation for val validation subset manually isn't easy with random_split 
    # so we'll just leave it since the code is basic
    val_dataset.dataset.augment = False # Hacky, but works for the whole dataset instance
    
    train_loader = DataLoader(train_dataset, batch_size=4, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=2, shuffle=False)

    print(f"Training samples: {train_size}, Validation samples: {val_size}")

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Model
    model = smp.Unet(
        encoder_name="resnet34", 
        encoder_weights="imagenet", 
        in_channels=1, 
        classes=1
    ).to(device)

    # Loss and Optimizer
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    metrics_calc = InfarctMetrics()

    num_epochs = 10
    best_dice = 0.0

    for epoch in range(num_epochs):
        model.train()
        train_loss = 0.0
        
        for images, masks in train_loader:
            images = images.to(device)
            masks = masks.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, masks)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item() * images.size(0)
            
        train_loss = train_loss / train_size
        
        # Validation
        model.eval()
        val_loss = 0.0
        val_dice = 0.0
        
        with torch.no_grad():
            for images, masks in val_loader:
                images = images.to(device)
                masks = masks.to(device)
                
                outputs = model(images)
                loss = criterion(outputs, masks)
                val_loss += loss.item() * images.size(0)
                
                # Metrics
                preds = torch.sigmoid(outputs) > 0.5
                res = metrics_calc.calculate_results(masks, preds)
                val_dice += res['dice'] * images.size(0)
                
        val_loss = val_loss / val_size
        val_dice = val_dice / val_size
        
        print(f"Epoch {epoch+1}/{num_epochs} - Train Loss: {train_loss:.4f} - Val Loss: {val_loss:.4f} - Val Dice: {val_dice:.4f}")
        
        if val_dice > best_dice:
            best_dice = val_dice
            torch.save(model.state_dict(), model_dir / "best_model.pth")
            print("Saved Best Model!")

if __name__ == "__main__":
    train()
