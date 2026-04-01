# 🖼️ Image-to-Image Translation using pix2pix (cGAN)

## 📌 Overview
This project implements an Image-to-Image Translation model using Conditional GAN (pix2pix).  
It converts input images into realistic outputs.

## 🧠 Model
- Generator: CNN-based model  
- Discriminator: PatchGAN  

## 📊 Dataset
Facades dataset (paired images)

## ⚙️ How to Run
1. Install dependencies:
   pip install torch torchvision matplotlib

2. Run:
   python train.py

## 🖼️ Results

### Input Image
![Input](results/input_4_399.png)

### Generated Image
![Generated](results/generated_4_399.png)

### Real Image
![Real](results/real_4_399.png)

## 🚀 Technologies Used
- Python  
- PyTorch  
- GAN (pix2pix)

## 🎯 Conclusion
Successfully implemented a basic pix2pix model for image-to-image translation.
