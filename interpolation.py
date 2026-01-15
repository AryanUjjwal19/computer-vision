"""
Assignment-1: Image Interpolation Comparative Analysis
Course: Computer Vision (CS 30026)
Instructor: Partha Pratim Sarangi
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim

def run_interpolation_project(image_path='input.jpg'):
    # 1. Load Ground Truth Image
    img = cv2.imread(image_path)
    
    if img is None:
        print("Image not found. Generating synthetic high-contrast test pattern...")
        img = np.zeros((512, 512, 3), dtype=np.uint8)
        cv2.putText(img, 'CV TEST', (50, 250), cv2.FONT_HERSHEY_SIMPLEX, 3, (255, 255, 255), 5)
        cv2.circle(img, (256, 256), 100, (0, 255, 255), -1)
    
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    h, w, _ = img.shape

    # 2. Simulate Low-Resolution (Downsample 4x)
    low_res = cv2.resize(img, (w//4, h//4), interpolation=cv2.INTER_AREA)

    # 3. Define Methods for Comparison
    methods = [
        ("Nearest Neighbor", cv2.INTER_NEAREST),
        ("Bilinear", cv2.INTER_LINEAR),
        ("Bicubic", cv2.INTER_CUBIC)
    ]

    # 4. Visualization and Calculation
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    axes[0, 0].imshow(img)
    axes[0, 0].set_title("Original Ground Truth", fontweight='bold')
    axes[0, 0].axis("off")

    results_table = []

    for i, (name, flag) in enumerate(methods):
        # Upscale back to original size
        upscaled = cv2.resize(low_res, (w, h), interpolation=flag)
        
        # Quantitative Metrics
        p_val = psnr(img, upscaled)
        s_val = ssim(img, upscaled, channel_axis=2)
        results_table.append([name, p_val, s_val])
        
        # Plotting
        ax = axes.flatten()[i+1]
        ax.imshow(upscaled)
        ax.set_title(f"{name}\nPSNR: {p_val:.2f}dB | SSIM: {s_val:.4f}")
        ax.axis("off")

    plt.tight_layout()
    plt.show()

    # 5. Print Professional Summary
    print("\n" + "="*45)
    print(f"{'Method':<20} | {'PSNR':<10} | {'SSIM':<10}")
    print("-" * 45)
    for res in results_table:
        print(f"{res[0]:<20} | {res[1]:<10.2f} | {res[2]:<10.4f}")
    print("="*45)

if __name__ == "__main__":
    # If you have an image file, put the name here, e.g., 'my_scan.jpg'
    run_interpolation_project()

