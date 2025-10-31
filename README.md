# 🧠 Variational Autoencoder (VAE) on MNIST for Data Generation

## 📘 Project Overview
This mini-project implements a **Variational Autoencoder (VAE)** using **TensorFlow/Keras** to learn and generate handwritten digits from the **MNIST** dataset.

A VAE is a **probabilistic generative model** that learns a compressed latent representation of input data.  
It can both **reconstruct** input images and **generate new samples** by sampling from the learned latent space.

---

## 🎯 Objectives
- Implement a **VAE** with dense (fully connected) layers.  
- Train it on the **MNIST dataset**.  
- **Visualize reconstructed digits** from the test data.  
- **Sample random latent vectors** to generate new handwritten digits.  
- **Plot the latent space** using PCA or t-SNE to visualize how digits are clustered.

---

## 🧩 Model Architecture

### 1️⃣ Encoder
- Input: 28×28 grayscale image (flattened to 784 features)
- Dense layers with ReLU activation
- Outputs:  
  - **Mean (μ)** and **Log-Variance (log σ²)** of latent distribution
- **Reparameterization Trick:**  
  \( z = μ + σ * ε \), where \( ε ~ N(0,1) \)

### 2️⃣ Decoder
- Input: Latent vector `z`
- Dense layers with ReLU activation
- Output: 28×28 image with Sigmoid activation (values between 0–1)

### 3️⃣ Loss Function
- **Reconstruction Loss:** Binary cross-entropy between input and output  
- **KL Divergence:** Regularizes latent space to follow a normal distribution  
- **Total Loss = Reconstruction Loss + KL Divergence**

---

## 🗂️ Dataset
- **Dataset:** MNIST (60,000 training + 10,000 testing images)  
- Each image: 28×28 pixels, grayscale digits (0–9)  
- Automatically loaded from `keras.datasets.mnist`

---

## ⚙️ Requirements
Install dependencies using:
```bash
pip install tensorflow keras matplotlib scikit-learn
