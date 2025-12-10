# detect_gpu.py
import torch
import subprocess
import sys

def detect_gpu():
    print("🔍 Detecting your GPU configuration...")
    print("=" * 50)
    
    # Method 1: Check PyTorch CUDA
    print("1. PyTorch Detection:")
    print(f"   - PyTorch version: {torch.__version__}")
    print(f"   - CUDA available: {torch.cuda.is_available()}")
    
    if torch.cuda.is_available():
        print(f"   - GPU: {torch.cuda.get_device_name(0)}")
        print(f"   - Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
        return "nvidia"
    
    # Method 2: Check AMD with system commands
    print("2. AMD Detection:")
    try:
        # Check for AMD on Windows
        result = subprocess.run(['wmic', 'path', 'win32_VideoController', 'get', 'name'], 
                              capture_output=True, text=True, timeout=10)
        if 'AMD' in result.stdout or 'Radeon' in result.stdout:
            print("   - AMD Radeon GPU detected via system")
            return "amd"
    except:
        pass
    
    # Method 3: Check for any GPU
    try:
        result = subprocess.run(['wmic', 'path', 'win32_VideoController', 'get', 'name'], 
                              capture_output=True, text=True, timeout=10)
        if result.returncode == 0:
            lines = [line.strip() for line in result.stdout.split('\n') if line.strip()]
            if len(lines) > 1:
                print(f"   - System GPU: {lines[1]}")
                if 'AMD' in lines[1] or 'Radeon' in lines[1]:
                    return "amd"
                elif 'NVIDIA' in lines[1] or 'GeForce' in lines[1]:
                    return "nvidia"
                elif 'Intel' in lines[1]:
                    return "intel"
    except Exception as e:
        print(f"   - Cannot detect GPU via system: {e}")
    
    print("3. Final Result: No dedicated GPU detected")
    return "cpu"

# Detect GPU
gpu_type = detect_gpu()
print("=" * 50)

# Installation recommendations
print("🎯 RECOMMENDED INSTALLATION:")
if gpu_type == "nvidia":
    print("pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121")
elif gpu_type == "amd":
    print("pip install torch-directml")
    print("# For AMD GPU acceleration on Windows")
else:
    print("pip install torch torchvision torchaudio")
    print("# CPU version - will work fine")

print("\n💡 Copy the recommended command and run it in terminal!")