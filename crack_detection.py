# ===========================
# 🧪 Crack Segmentation - VSCode Compatible Version
# ===========================

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, random_split
import torchvision.transforms.functional as TF
from torchvision.transforms import InterpolationMode
import numpy as np
import cv2
import os
import zipfile
import random
import matplotlib.pyplot as plt
from tqdm import tqdm
from scipy.ndimage import map_coordinates, gaussian_filter
import gradio as gr
from PIL import Image
import tkinter as tk
from tkinter import filedialog

# Hide tkinter root window
root = tk.Tk()
root.withdraw()

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {DEVICE}")

# ----------------------
# Dataset selection (VSCode compatible)
# ----------------------
print("📦 Please select your dataset zip file...")
zip_path = filedialog.askopenfilename(
    title="Select Dataset ZIP File",
    filetypes=[("ZIP files", "*.zip"), ("All files", "*.*")]
)

if not zip_path:
    raise ValueError("❌ No file selected!")

extract_path = "./Dataset"
os.makedirs(extract_path, exist_ok=True)

def unzip_all(zip_path, extract_to):
    """Extract zip file and handle nested zips"""
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        zip_ref.extractall(extract_to)
    
    # Handle nested zip files
    for item in os.listdir(extract_to):
        item_path = os.path.join(extract_to, item)
        if item.lower().endswith('.zip'):
            # Create a folder for the nested zip
            folder_name = os.path.splitext(item)[0]
            nested_path = os.path.join(extract_to, folder_name)
            os.makedirs(nested_path, exist_ok=True)
            
            # Extract nested zip
            with zipfile.ZipFile(item_path, 'r') as nested_zip:
                nested_zip.extractall(nested_path)
            os.remove(item_path)

print("📂 Extracting dataset...")
unzip_all(zip_path, extract_path)
print("✅ Extraction completed!")

# ----------------------
# Dataset loading
# ----------------------
def find_dataset_root(base_path):
    """Find the root folder containing Cropped, Ground_Truth_Masks, ROIs"""
    for root, dirs, files in os.walk(base_path):
        dirs_lower = [d.lower() for d in dirs]
        if all(folder in dirs_lower for folder in ['cropped', 'ground_truth_masks', 'rois']):
            return root
        
        # Alternative: look for folder structure with images and masks
        if 'cropped' in dirs_lower and 'ground_truth_masks' in dirs_lower:
            return root
    
    # If not found, use the extract path itself
    return base_path

DATA_ROOT = find_dataset_root(extract_path)
print(f"📁 Dataset root found at: {DATA_ROOT}")

# Find the actual paths
cropped_root = None
mask_root = None

for root, dirs, files in os.walk(DATA_ROOT):
    if 'Cropped' in dirs:
        cropped_root = os.path.join(root, 'Cropped')
    if 'Ground_Truth_Masks' in dirs:
        mask_root = os.path.join(root, 'Ground_Truth_Masks')

if cropped_root is None or mask_root is None:
    # Alternative: look for any folder structure
    for root, dirs, files in os.walk(DATA_ROOT):
        if any('crop' in d.lower() for d in dirs) and any('mask' in d.lower() for d in dirs):
            for d in dirs:
                if 'crop' in d.lower():
                    cropped_root = os.path.join(root, d)
                if 'mask' in d.lower():
                    mask_root = os.path.join(root, d)
            break

if cropped_root is None or mask_root is None:
    raise FileNotFoundError("❌ Could not find Cropped and Ground_Truth_Masks folders")

print(f"📸 Images path: {cropped_root}")
print(f"🎯 Masks path: {mask_root}")

# Load dataset
data = []
print("🔍 Loading dataset samples...")

for scale in os.listdir(cropped_root):
    crop_scale_path = os.path.join(cropped_root, scale)
    if not os.path.isdir(crop_scale_path):
        continue
        
    # Find corresponding mask scale
    mask_scale_candidates = [
        os.path.join(mask_root, scale),
        os.path.join(mask_root, "1.0"),
        os.path.join(mask_root, "1"),
        mask_root  # Directly in mask root
    ]
    
    mask_scale_path = None
    for candidate in mask_scale_candidates:
        if os.path.exists(candidate):
            mask_scale_path = candidate
            break
    
    if mask_scale_path is None:
        print(f"⚠️ No mask folder found for scale {scale}, skipping...")
        continue

    for sample in os.listdir(crop_scale_path):
        crop_dir = os.path.join(crop_scale_path, sample)
        if not os.path.isdir(crop_dir):
            continue
            
        # Find image file
        image_files = [f for f in os.listdir(crop_dir) 
                      if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        if not image_files:
            continue
            
        crop_img_path = os.path.join(crop_dir, image_files[0])
        
        # Find corresponding mask folder
        mask_folder_candidates = [
            os.path.join(mask_scale_path, sample),
            mask_scale_path  # Masks directly in scale folder
        ]
        
        mask_folder = None
        for candidate in mask_folder_candidates:
            if os.path.isdir(candidate):
                mask_folder = candidate
                break
        
        if mask_folder is None:
            continue
            
        # Find mask files
        mask_files = [f for f in os.listdir(mask_folder) 
                     if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        
        for mask_file in mask_files:
            mask_path = os.path.join(mask_folder, mask_file)
            
            try:
                # Load and validate images
                img = cv2.imread(crop_img_path, cv2.IMREAD_GRAYSCALE)
                mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
                
                if img is None or mask is None:
                    print(f"⚠️ Could not load image or mask: {crop_img_path}")
                    continue
                
                # Resize and preprocess
                img = cv2.resize(img, (256, 256)).astype(np.float32) / 255.0
                mask = (cv2.resize(mask, (256, 256)) > 127).astype(np.float32)
                
                # Apply dilation to masks
                kernel = np.ones((3, 3), np.uint8)
                mask = cv2.dilate(mask.astype(np.uint8), kernel, iterations=1).astype(np.float32)
                
                # Convert to tensors
                X = torch.tensor(img).unsqueeze(0)  # Add channel dimension
                Y = torch.tensor(mask).unsqueeze(0)
                
                data.append((X, Y))
                
            except Exception as e:
                print(f"⚠️ Error processing {crop_img_path}: {e}")
                continue

print(f"✅ Loaded {len(data)} samples")

if len(data) == 0:
    raise ValueError("❌ No valid samples found! Please check your dataset structure.")

# ----------------------
# Augmentations
# ----------------------
def elastic_transform(image, mask, alpha=40, sigma=5):
    shape = image.shape[1:]
    random_state = np.random.RandomState(None)
    dx = gaussian_filter((random_state.rand(*shape) * 2 - 1), sigma) * alpha
    dy = gaussian_filter((random_state.rand(*shape) * 2 - 1), sigma) * alpha
    x, y = np.meshgrid(np.arange(shape[1]), np.arange(shape[0]))
    indices = np.reshape(y + dy, (-1, 1)), np.reshape(x + dx, (-1, 1))
    img = map_coordinates(image[0].numpy(), indices, order=1).reshape(shape)
    msk = map_coordinates(mask[0].numpy(), indices, order=0).reshape(shape)
    return torch.tensor(img).unsqueeze(0), torch.tensor(msk).unsqueeze(0)

class AugmentedDataset(Dataset):
    def __init__(self, data):
        self.data = data
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        X, Y = self.data[idx]
        
        # Apply augmentations
        if random.random() > 0.5:
            X, Y = TF.hflip(X), TF.hflip(Y)
        if random.random() > 0.5:
            X, Y = TF.vflip(X), TF.vflip(Y)
        
        angle = random.uniform(-15, 15)
        X = TF.rotate(X, angle, interpolation=InterpolationMode.BILINEAR)
        Y = TF.rotate(Y, angle, interpolation=InterpolationMode.NEAREST)
        
        if random.random() > 0.5:
            X, Y = elastic_transform(X, Y)
        
        X = X + 0.05 * torch.randn_like(X)
        X = X.clamp(0, 1)
        
        if random.random() > 0.3:
            X = TF.gaussian_blur(X, kernel_size=3)
        
        return X, Y

# Create datasets
dataset = AugmentedDataset(data)
val_size = int(0.2 * len(dataset))
train_size = len(dataset) - val_size
train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

train_loader = DataLoader(train_dataset, batch_size=4, shuffle=True, num_workers=0)  # num_workers=0 for Windows compatibility
val_loader = DataLoader(val_dataset, batch_size=4, shuffle=False, num_workers=0)

print(f"📊 Training samples: {train_size}")
print(f"📊 Validation samples: {val_size}")

# ----------------------
# U-Net model
# ----------------------
class DoubleConv(nn.Module):
    def __init__(self, in_ch, out_ch, dropout=0.0):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Dropout2d(dropout)
        )
    
    def forward(self, x):
        return self.conv(x)

class UNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.down1 = DoubleConv(1, 64)
        self.pool1 = nn.MaxPool2d(2)
        self.down2 = DoubleConv(64, 128)
        self.pool2 = nn.MaxPool2d(2)
        self.down3 = DoubleConv(128, 256, 0.1)
        self.pool3 = nn.MaxPool2d(2)
        self.down4 = DoubleConv(256, 512, 0.2)
        self.pool4 = nn.MaxPool2d(2)
        self.middle = DoubleConv(512, 1024, 0.3)
        self.up4 = nn.ConvTranspose2d(1024, 512, 2, 2)
        self.conv4 = DoubleConv(1024, 512, 0.2)
        self.up3 = nn.ConvTranspose2d(512, 256, 2, 2)
        self.conv3 = DoubleConv(512, 256, 0.1)
        self.up2 = nn.ConvTranspose2d(256, 128, 2, 2)
        self.conv2 = DoubleConv(256, 128)
        self.up1 = nn.ConvTranspose2d(128, 64, 2, 2)
        self.conv1 = DoubleConv(128, 64)
        self.outc = nn.Conv2d(64, 1, 1)
    
    def forward(self, x):
        d1 = self.down1(x)
        d2 = self.down2(self.pool1(d1))
        d3 = self.down3(self.pool2(d2))
        d4 = self.down4(self.pool3(d3))
        mid = self.middle(self.pool4(d4))
        u4 = self.conv4(torch.cat([self.up4(mid), d4], dim=1))
        u3 = self.conv3(torch.cat([self.up3(u4), d3], dim=1))
        u2 = self.conv2(torch.cat([self.up2(u3), d2], dim=1))
        u1 = self.conv1(torch.cat([self.up1(u2), d1], dim=1))
        return torch.sigmoid(self.outc(u1))

# ----------------------
# Loss function
# ----------------------
class WeightedBCEDiceLoss(nn.Module):
    def __init__(self, pos_weight=3.0, smooth=1e-6):
        super().__init__()
        self.pos_weight = pos_weight
        self.smooth = smooth

    def forward(self, pred, target):
        bce_loss = - (self.pos_weight * target * torch.log(pred + 1e-6) + (1 - target) * torch.log(1 - pred + 1e-6)).mean()

        pred_flat = pred.view(-1)
        target_flat = target.view(-1)

        intersection = (pred_flat * target_flat).sum()
        union = pred_flat.sum() + target_flat.sum()

        dice_loss = 1 - (2. * intersection + self.smooth) / (union + self.smooth)

        total_loss = bce_loss + dice_loss
        return total_loss

def dice_coeff(pred, target, threshold=0.5):
    pred_bin = (pred > threshold).float()
    inter = (pred_bin * target).sum(dim=(2, 3))
    union = pred_bin.sum(dim=(2, 3)) + target.sum(dim=(2, 3))
    return ((2 * inter + 1e-6) / (union + 1e-6)).mean().item()

# ----------------------
# Training loop
# ----------------------
print("🚀 Starting training...")
model = UNet().to(DEVICE)
criterion = WeightedBCEDiceLoss(pos_weight=3.5)
optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3)

epochs = 40
best_dice = 0
train_losses, val_losses, dice_scores = [], [], []

for epoch in range(epochs):
    # Training
    model.train()
    train_loss = 0
    for X, Y in tqdm(train_loader, desc=f'Epoch {epoch+1}/{epochs}'):
        X, Y = X.to(DEVICE), Y.to(DEVICE)
        optimizer.zero_grad()
        out = model(X)
        loss = criterion(out, Y)
        loss.backward()
        optimizer.step()
        train_loss += loss.item()
    
    train_loss /= len(train_loader)
    train_losses.append(train_loss)

    # Validation
    model.eval()
    val_loss = 0
    dice_epoch = []
    with torch.no_grad():
        for X, Y in val_loader:
            X, Y = X.to(DEVICE), Y.to(DEVICE)
            out = model(X)
            val_loss += criterion(out, Y).item()
            dice_epoch.append(dice_coeff(out, Y))
    
    val_loss /= len(val_loader)
    val_losses.append(val_loss)
    mean_dice = np.mean(dice_epoch)
    dice_scores.append(mean_dice)
    scheduler.step(val_loss)

    print(f"[Epoch {epoch+1}/{epochs}] Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Dice: {mean_dice:.4f}")

    if mean_dice > best_dice:
        best_dice = mean_dice
        torch.save(model.state_dict(), "./unet_crack_best_dice.pth")
        print(f"💾 Saved best model with Dice: {best_dice:.4f}")

# Metrics visualization
plt.figure(figsize=(12, 4))
plt.subplot(1, 2, 1)
plt.plot(train_losses, label='Train Loss')
plt.plot(val_losses, label='Val Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.title('Training and Validation Loss')

plt.subplot(1, 2, 2)
plt.plot(dice_scores, label='Dice Coefficient', color='green')
plt.xlabel('Epoch')
plt.ylabel('Dice')
plt.legend()
plt.title('Dice Coefficient Over Epochs')
plt.tight_layout()
plt.savefig('./training_metrics.png')
plt.show()

print(f"✅ Training completed! Best Dice: {best_dice:.4f}")

# ----------------------
# Gradio UI Interface
# ----------------------
print("🔄 Setting up Gradio Interface...")

# Load the best model for inference
model.load_state_dict(torch.load("./unet_crack_best_dice.pth", map_location=DEVICE))
model.eval()

def segment_crack(image):
    """
    Enhanced crack segmentation with analysis
    """
    # Convert to numpy array
    if isinstance(image, Image.Image):
        image_np = np.array(image)
    else:
        image_np = image

    original_height, original_width = image_np.shape[:2]

    # Convert to grayscale if needed
    if len(image_np.shape) == 3:
        img_gray = cv2.cvtColor(image_np, cv2.COLOR_RGB2GRAY)
    else:
        img_gray = image_np

    # Preprocess
    img_resized = cv2.resize(img_gray, (256, 256)).astype(np.float32) / 255.0
    img_tensor = torch.tensor(img_resized).unsqueeze(0).unsqueeze(0).float().to(DEVICE)

    # Predict
    with torch.no_grad():
        pred = model(img_tensor)[0, 0].cpu().numpy()

    # Create binary mask
    pred_bin = (pred > 0.5).astype(np.uint8) * 255
    mask_resized = cv2.resize(pred_bin, (original_width, original_height), interpolation=cv2.INTER_NEAREST)

    # Create overlay
    if len(image_np.shape) == 2:
        overlay = cv2.cvtColor(image_np, cv2.COLOR_GRAY2RGB)
    else:
        overlay = image_np.copy()

    red_mask = np.zeros_like(overlay)
    red_mask[:, :, 0] = mask_resized  # Red channel
    overlay = cv2.addWeighted(overlay, 0.7, red_mask, 0.3, 0)

    # Calculate statistics
    crack_area = np.sum(mask_resized > 0)
    total_area = mask_resized.shape[0] * mask_resized.shape[1]
    crack_percentage = (crack_area / total_area) * 100 if total_area > 0 else 0

    # Classification
    if crack_percentage == 0:
        classification = "✅ NO CRACKS - Good Condition"
        severity = "None"
    elif crack_percentage < 1:
        classification = "🟡 MINOR CRACKS - Minor Damage"
        severity = "Low"
    elif crack_percentage < 5:
        classification = "🟠 MODERATE CRACKS - Moderate Damage"
        severity = "Medium"
    else:
        classification = "🔴 SEVERE CRACKS - Major Damage"
        severity = "High"

    analysis_text = f"""
🔍 CRACK ANALYSIS RESULTS:

📊 Crack Coverage: {crack_percentage:.2f}%
🏷️ Classification: {classification}
⚠️ Severity Level: {severity}
📏 Crack Area: {crack_area:,} pixels
📐 Total Area: {total_area:,} pixels

💡 Recommendation: {"No immediate action needed" if severity == "None" else "Monitor regularly" if severity == "Low" else "Schedule inspection" if severity == "Medium" else "Immediate inspection required"}
"""
    return mask_resized, overlay, analysis_text

# Create Gradio Interface
with gr.Blocks(theme=gr.themes.Soft(), title="Concrete Crack Analyzer") as demo:
    gr.Markdown("# 🏗️ Concrete Crack Detection & Analysis")
    
    with gr.Row():
        with gr.Column():
            gr.Markdown("### 📤 Upload Concrete Image")
            image_input = gr.Image(
                type="pil",
                label="Upload Image",
                sources=["upload"],
                height=300
            )
            analyze_btn = gr.Button("🔍 Analyze Image", variant="primary", size="lg")

        with gr.Column():
            gr.Markdown("### 📊 Detection Results")
            with gr.Row():
                mask_output = gr.Image(
                    label="Predicted Crack Mask",
                    type="numpy",
                    height=300
                )
                overlay_output = gr.Image(
                    label="Overlay on Original",
                    type="numpy",
                    height=300
                )
            analysis_output = gr.Textbox(
                label="Detailed Analysis",
                lines=8,
                max_lines=12,
                show_copy_button=True
            )

    analyze_btn.click(
        fn=segment_crack,
        inputs=image_input,
        outputs=[mask_output, overlay_output, analysis_output]
    )

print("🚀 Launching Gradio Interface...")
print("📱 Open the local URL shown below to access the interface")
demo.launch(share=False)  # share=False for local use