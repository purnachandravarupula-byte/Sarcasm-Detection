# 🧠 Multimodal Sarcasm Detection for Telugu Memes

A deep learning project that detects sarcasm in Telugu memes by combining **image features** (ResNet CNN) and **text features** (LSTM) into a unified multimodal model.

---

## 📌 Project Overview

Telugu memes often carry sarcasm that can't be understood from image or text alone — you need both. This project builds a **multimodal fusion model** that:

- Extracts visual features from meme images using **ResNet (CNN)**
- Extracts linguistic features from meme text using **Embedding + LSTM**
- Concatenates both feature vectors and classifies sarcasm vs non-sarcasm

---

## 🏗️ Model Architecture

```
Image (224×224×3)         Text (token sequence)
       │                          │
  ResNet (ImageNet)          Embedding Layer
       │                          │
   Flatten + Dense            LSTM (128)
       │                          │
  image_output (64)         text_output (64)
               \               /
                 Concatenate()
                      │
                Dense (128, ReLU)
                      │
               Dense (num_classes, Softmax)
```

---

## 📂 Dataset

- **Images**: Telugu meme images (`.jpg` / `.jpeg`), stored in Google Drive
- **Labels & Text**: `Memes.xlsx` — columns: `Meme_ID`, `Meme_Text`, `Label`
- Dataset is **not included** in this repo due to size. Place it in your Google Drive at:
  ```
  MyDrive/Multimodal_SA/
  ├── 1-2000.rar       ← meme images
  └── Memes.xlsx       ← labels and text
  ```

---

## 🛠️ Tech Stack

| Tool | Purpose |
|------|---------|
| TensorFlow / Keras | Model building & training |
| ResNet (ImageNet) | Image feature extraction |
| LSTM + Embedding | Text feature extraction |
| OpenCV (`cv2`) | Image loading & preprocessing |
| Pandas / NumPy | Data handling |
| Scikit-learn | Label encoding, train-test split |
| Google Colab | Training environment |

---

## 🚀 How to Run

1. **Open in Google Colab** — upload the notebook or open directly from GitHub.

2. **Mount Google Drive**:
   ```python
   from google.colab import drive
   drive.mount('/content/drive')
   ```

3. **Extract dataset**:
   ```bash
   !apt-get install unrar
   !unrar x "/content/drive/MyDrive/Multimodal_SA/1-2000.rar" "/content/memes/"
   ```

4. **Run all cells** in `Modified_Multimodal_Memes_Updated_v2.ipynb` top to bottom.

---

## ⚙️ Hyperparameters

| Parameter | Value |
|-----------|-------|
| Image size | 224 × 224 |
| Max text length | 100 tokens |
| Vocab size | 5000 |
| Embedding dim | 128 |
| LSTM units | 128 |
| Dense (fusion) | 128 |
| Learning rate | 0.0001 |
| Epochs | 20 |
| Batch size | 32 |
| Optimizer | Adam |
| Loss | Categorical Crossentropy |

---

## 📊 Results

> *(Update this section after training — add accuracy, loss curves, confusion matrix, etc.)*

---

## 👨‍💻 Author

**Purna Chandra**  
B.Tech Computer Science — GITAM Institute of Technology, Visakhapatnam  
Software Developer @ Codeft Digital

---

## 📄 License

This project is for academic/research purposes. Dataset rights belong to the respective owners.
