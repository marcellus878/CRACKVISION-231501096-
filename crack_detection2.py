# ===========================
# 🚀 CRACK DETECTION - IMPROVED VERSION
# ===========================

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import cv2
import os
import matplotlib.pyplot as plt
import gradio as gr
from PIL import Image
import socket

# ===========================
# 🎯 AMD GPU SETUP
# ===========================
print("🔍 Initializing AMD Ryzen 5800H Graphics...")

try:
    import torch_directml
    DEVICE = torch_directml.device()
    print(f"🚀 AMD Radeon Graphics ENABLED!")
except ImportError:
    print("❌ torch-directml not installed. Using CPU.")
    DEVICE = torch.device("cpu")

# ===========================
# 🏗️ MODEL ARCHITECTURE
# ===========================
class RobustCrackUNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc1 = nn.Sequential(nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU())
        self.enc2 = nn.Sequential(nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU())
        self.enc3 = nn.Sequential(nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU())
        self.bridge = nn.Sequential(nn.Conv2d(128, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU())
        self.up3 = nn.ConvTranspose2d(256, 128, 2, 2)
        self.dec3 = nn.Sequential(nn.Conv2d(256, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU())
        self.up2 = nn.ConvTranspose2d(128, 64, 2, 2)
        self.dec2 = nn.Sequential(nn.Conv2d(128, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU())
        self.up1 = nn.ConvTranspose2d(64, 32, 2, 2)
        self.dec1 = nn.Sequential(nn.Conv2d(64, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU())
        self.final = nn.Conv2d(32, 1, 1)
    
    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(F.max_pool2d(e1, 2))
        e3 = self.enc3(F.max_pool2d(e2, 2))
        b = self.bridge(F.max_pool2d(e3, 2))
        d3 = self.up3(b)
        d3 = torch.cat([d3, e3], dim=1)
        d3 = self.dec3(d3)
        d2 = self.up2(d3)
        d2 = torch.cat([d2, e2], dim=1)
        d2 = self.dec2(d2)
        d1 = self.up1(d2)
        d1 = torch.cat([d1, e1], dim=1)
        d1 = self.dec1(d1)
        return torch.sigmoid(self.final(d1))

# ===========================
# 📥 LOAD PRE-TRAINED MODEL
# ===========================
print("🎯 LOADING PRE-TRAINED MODEL...")
MODEL_PATH = "./robust_crack_model.pth"

if not os.path.exists(MODEL_PATH):
    print("❌ ERROR: No trained model found!")
    print("💡 Run the training code first, then use this UI-only version")
    exit()

model = RobustCrackUNet().to(DEVICE)
model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE, weights_only=False))
model.eval()
print("✅ Model loaded successfully!")

# ===========================
# 🎨 IMPROVED CRACK DETECTION FUNCTION
# ===========================
def segment_crack(image, threshold=0.5, invert_detection=False):
    """Improved crack segmentation with better preprocessing and postprocessing"""
    
    if isinstance(image, Image.Image):
        image_np = np.array(image)
    else:
        image_np = image

    original_h, original_w = image_np.shape[:2]
    
    # Convert to grayscale
    if len(image_np.shape) == 3:
        img_gray = cv2.cvtColor(image_np, cv2.COLOR_RGB2GRAY)
    else:
        img_gray = image_np

    # Enhanced preprocessing
    # Apply CLAHE for better contrast
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    img_enhanced = clahe.apply(img_gray)
    
    # Normalize
    img_normalized = img_enhanced.astype(np.float32) / 255.0
    
    # Resize for model
    img_resized = cv2.resize(img_normalized, (256, 256))
    img_tensor = torch.tensor(img_resized).unsqueeze(0).unsqueeze(0).float().to(DEVICE)

    # Predict
    with torch.no_grad():
        pred = model(img_tensor)[0, 0].cpu().numpy()

    # Resize prediction back to original size
    pred_resized = cv2.resize(pred, (original_w, original_h))
    
    # 🔧 IMPROVED THRESHOLDING
    # Try multiple approaches to handle different crack types
    
    # Method 1: Direct thresholding
    if invert_detection:
        pred_bin = (pred_resized < threshold).astype(np.uint8) * 255
    else:
        pred_bin = (pred_resized > threshold).astype(np.uint8) * 255
    
    # Method 2: Adaptive thresholding as fallback
    if np.sum(pred_bin > 0) < 100:  # If very few pixels detected
        adaptive_thresh = cv2.adaptiveThreshold(
            img_gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
            cv2.THRESH_BINARY_INV if invert_detection else cv2.THRESH_BINARY, 
            11, 2
        )
        # Combine with model prediction
        pred_bin = cv2.bitwise_or(pred_bin, adaptive_thresh)

    # Enhanced post-processing
    kernel = np.ones((3, 3), np.uint8)
    
    # Remove small noise
    pred_clean = cv2.morphologyEx(pred_bin, cv2.MORPH_OPEN, kernel)
    
    # Enhance crack connectivity
    pred_clean = cv2.morphologyEx(pred_clean, cv2.MORPH_CLOSE, kernel)
    
    # Advanced connected component analysis
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(pred_clean, connectivity=8)
    
    # Smart filtering based on crack characteristics
    final_mask = np.zeros_like(pred_clean)
    
    for i in range(1, num_labels):
        area = stats[i, cv2.CC_STAT_AREA]
        
        # Calculate aspect ratio and solidity for better crack identification
        x, y, w, h = stats[i, cv2.CC_STAT_LEFT:cv2.CC_STAT_LEFT+4]
        aspect_ratio = max(w, h) / (min(w, h) + 1e-5)
        
        # Crack characteristics: typically elongated shapes
        min_crack_size = 15
        max_crack_size = 10000
        
        # Keep components that match crack characteristics
        if (min_crack_size <= area <= max_crack_size and 
            (aspect_ratio > 2.0 or area > 50)):  # Either elongated or reasonably sized
            final_mask[labels == i] = 255

    # If still no detection, try lower threshold
    if np.sum(final_mask > 0) == 0 and threshold > 0.3:
        lower_threshold_pred = (pred_resized > (threshold * 0.7)).astype(np.uint8) * 255
        num_labels_lower, labels_lower, stats_lower, _ = cv2.connectedComponentsWithStats(lower_threshold_pred, connectivity=8)
        
        for i in range(1, num_labels_lower):
            area = stats_lower[i, cv2.CC_STAT_AREA]
            if area >= 10:  # Very small minimum size
                final_mask[labels_lower == i] = 255

    # Create overlay
    if len(image_np.shape) == 2:
        overlay = cv2.cvtColor(image_np, cv2.COLOR_GRAY2RGB)
    else:
        overlay = image_np.copy()

    # Enhanced visualization
    color_mask = np.zeros_like(overlay)
    color_mask[:, :, 1] = final_mask  # Green channel for cracks
    
    # Blend overlay
    overlay = cv2.addWeighted(overlay, 0.7, color_mask, 0.3, 0)
    
    # Add contour outlines for better visibility
    contours, _ = cv2.findContours(final_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(overlay, contours, -1, (0, 255, 0), 2)

    # Analysis
    crack_area = np.sum(final_mask > 0)
    total_area = original_w * original_h
    crack_percentage = (crack_area / total_area) * 100 if total_area > 0 else 0

    # Enhanced classification
    if crack_percentage == 0:
        classification, severity = "✅ NO CRACKS DETECTED - Excellent Condition", "None"
        color_emoji = "✅"
    elif crack_percentage < 0.02:
        classification, severity = "🟢 MINOR SURFACE CRACKS - Good Condition", "Very Low"
        color_emoji = "🟢"
    elif crack_percentage < 0.1:
        classification, severity = "🟡 LIGHT CRACKING - Minor Damage", "Low" 
        color_emoji = "🟡"
    elif crack_percentage < 0.5:
        classification, severity = "🟠 MODERATE CRACKING - Moderate Damage", "Medium"
        color_emoji = "🟠"
    elif crack_percentage < 2.0:
        classification, severity = "🔴 SEVERE CRACKING - Major Damage", "High"
        color_emoji = "🔴"
    else:
        classification, severity = "🚨 CRITICAL CRACKING - Structural Risk", "Critical"
        color_emoji = "🚨"

    analysis_text = f"""
{color_emoji} CRACK ANALYSIS RESULTS:

📊 Crack Coverage: {crack_percentage:.4f}% of total area
🏷️ Classification: {classification}
⚠️ Severity Level: {severity}

📏 DETECTION DETAILS:
• Crack Area: {crack_area:,} pixels
• Total Area: {total_area:,} pixels  
• Detection Threshold: {threshold}
• Detection Mode: {'INVERTED (dark cracks)' if invert_detection else 'Normal (light cracks)'}

💡 RECOMMENDATION:
{"No immediate action needed" if severity == "None" else 
 "Routine monitoring recommended" if severity in ["Very Low", "Low"] else 
 "Schedule professional inspection" if severity == "Medium" else 
 "Immediate inspection required" if severity == "High" else 
 "EVACUATE AND CALL STRUCTURAL ENGINEER IMMEDIATELY"}

🎯 TROUBLESHOOTING TIPS:
• Try adjusting threshold (0.3-0.7 typically works best)
• Toggle inversion if cracks aren't being detected
• Ensure good lighting and clear image quality
• Real cracks are typically thin, connected lines
"""

    return final_mask, overlay, analysis_text

# ===========================
# 🔧 PORT FINDING FUNCTION
# ===========================
def find_available_port(start_port=7860, max_attempts=10):
    """Find an available port starting from start_port"""
    for port in range(start_port, start_port + max_attempts):
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                s.bind(('127.0.0.1', port))
                return port
        except OSError:
            continue
    raise OSError(f"No available ports found in range {start_port}-{start_port + max_attempts - 1}")

# ===========================
# 🚀 LAUNCH IMPROVED UI
# ===========================
print("🚀 Setting up Improved Crack Detection Interface...")

with gr.Blocks(theme=gr.themes.Soft(), title="Improved Crack Detection AI") as demo:
    gr.Markdown("# 🏗️ IMPROVED Concrete Crack Detection AI")
    gr.Markdown("### 🎯 Enhanced detection | Multiple fallback methods | Better visualization")
    
    with gr.Row():
        with gr.Column():
            gr.Markdown("### 📤 Upload Concrete Image")
            image_input = gr.Image(
                type="pil", 
                label="Upload concrete surface image",
                height=300
            )
            
            gr.Markdown("### ⚙️ Detection Settings")
            threshold_slider = gr.Slider(
                minimum=0.1, 
                maximum=0.9, 
                value=0.5, 
                step=0.05,
                label="Detection Sensitivity (Lower = more sensitive)"
            )
            
            invert_toggle = gr.Checkbox(
                value=False,
                label="🔄 Invert Detection (Check if cracks appear DARK)"
            )
            
            analyze_btn = gr.Button(
                "🔍 Detect Cracks", 
                variant="primary", 
                size="lg"
            )
            
            gr.Markdown("---")
            gr.Markdown("""
            ### 🎯 DETECTION GUIDE:
            
            **For DARK cracks on light background:**
            - Threshold: 0.3-0.5
            - Invert: ✅ CHECKED
            
            **For LIGHT cracks on dark background:**
            - Threshold: 0.5-0.7  
            - Invert: ❌ UNCHECKED
            
            **If no detection:**
            - Try lower threshold values
            - Toggle inversion setting
            - Ensure good image quality
            """)

        with gr.Column():
            gr.Markdown("### 📊 Detection Results")
            with gr.Row():
                mask_output = gr.Image(
                    label="Crack Mask", 
                    type="numpy",
                    height=300
                )
                overlay_output = gr.Image(
                    label="Overlay Result", 
                    type="numpy",
                    height=300
                )
            analysis_output = gr.Textbox(
                label="Detailed Analysis", 
                lines=12,
                max_lines=15,
                show_copy_button=True
            )

    # Connect the function
    analyze_btn.click(
        fn=segment_crack,
        inputs=[image_input, threshold_slider, invert_toggle],
        outputs=[mask_output, overlay_output, analysis_output]
    )

    # Examples section
    gr.Markdown("### 📸 Tips for Best Results:")
    gr.Markdown("""
    - Use clear, well-lit images
    - Ensure cracks are visible to human eye
    - Avoid blurry or low-resolution images
    - Position camera directly above surface
    - Good contrast between cracks and background
    """)

# Find available port and launch
print("🔍 Finding available port...")
PORT = find_available_port(7860, 10)
print(f"✅ Found available port: {PORT}")

print("🎯 LAUNCHING IMPROVED INTERFACE...")
print(f"🌐 Opening: http://127.0.0.1:{PORT}")
print("⏳ Please wait 10-20 seconds...")

demo.launch(
    server_name="127.0.0.1",
    server_port=PORT,
    share=False,
    inbrowser=True,
    show_error=True
)

print(f"✅ Improved interface is running on port {PORT}! Close with Ctrl+C when done.")