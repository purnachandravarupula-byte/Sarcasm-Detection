# Multimodal Sentiment Classification of Telugu Memes

A deep learning model that classifies the sentiment of Telugu memes (Negative, Neutral or Positive) by reading both the image and the caption, then combining what it learns from each.

A meme's meaning often sits between the picture and the text, so a model that looks at only one of them misses it. This project fuses the two.

## Model architecture

```
Image (224x224x3)                Caption (token sequence)
       |                                   |
ResNet50 (ImageNet, frozen)        Embedding (128)
       |                                   |
GlobalAveragePooling2D               LSTM (128)
       |                                   |
Dense (128) + Dropout (0.3)          Dropout (0.3)
       |                                   |
Dense (64)  image features          Dense (64)  text features
                 \                     /
                     Concatenate
                          |
               Dense (128) + Dropout (0.3)
                          |
                Dense (3, Softmax)
```

- **Image branch:** ResNet50 pretrained on ImageNet extracts visual features. It stays frozen, because fine-tuning it on about 1,400 training memes would overfit.
- **Text branch:** an embedding layer and an LSTM read the Telugu caption.
- **Fusion:** the two feature vectors are concatenated and classified by a small dense head.

## Dataset

- **1,749 usable memes** (Telugu meme images matched to their captions and labels; 251 of the original 2,000 IDs had no image)
- **Images:** `.jpg` / `.jpeg`, named by meme ID, packed in `1-2000.rar`
- **Labels and text:** `Memes.xlsx`, with the columns `Meme_ID`, `Meme_Text` and `Label`
- **Classes:** Negative, Neutral, Positive

The dataset is not included in this repo, and the original copy is no longer available. To run the notebook with your own data, use the same layout in Google Drive:

```
MyDrive/Multimodal_SA/
├── 1-2000.rar     <- meme images
└── Memes.xlsx     <- labels and captions
```

## Pipeline

1. Load the spreadsheet and **clean the labels** (trim spaces, normalise case)
2. Load each image, convert BGR to RGB, resize to 224x224, and apply ResNet50 preprocessing
3. Tokenise and pad the captions (vocabulary of 5,000, 100 tokens max)
4. Make one stratified 80/20 train/test split, shared by images and text
5. Train with class weights and early stopping
6. Evaluate on the held-out test set against a majority-class baseline, with a classification report and a confusion matrix

## Tech stack

| Tool | Purpose |
| --- | --- |
| TensorFlow / Keras | Model building and training |
| ResNet50 (ImageNet) | Image feature extraction |
| Embedding + LSTM | Text feature extraction |
| OpenCV | Image loading and preprocessing |
| Pandas / NumPy | Data handling |
| Scikit-learn | Label encoding, stratified split, class weights, metrics |
| Matplotlib | Training curves and confusion matrix |
| Google Colab | Training environment (GPU) |

## Hyperparameters

| Parameter | Value |
| --- | --- |
| Image size | 224 x 224 |
| Max caption length | 100 tokens |
| Vocabulary size | 5,000 |
| Embedding dim | 128 |
| LSTM units | 128 |
| Fusion dense layer | 128 |
| Dropout | 0.3 |
| Optimizer | Adam, learning rate 0.0001 |
| Loss | Categorical cross-entropy |
| Epochs | up to 20, early stopping (patience 4, best weights restored) |
| Batch size | 32 |
| Validation | 15% of the training set |
| Test set | 20%, stratified (350 memes) |

## How to run

1. Open `Modified_Multimodal_Memes_Updated_v2.ipynb` in Google Colab and switch to a GPU runtime.
2. Put the dataset in Google Drive using the layout above.
3. Run all cells from top to bottom. The notebook mounts Drive, extracts the images, trains the model and prints the evaluation.

## Results

The cleaned-up notebook has not been re-run, because the original dataset is no longer available.

An earlier run exposed a data bug: labels such as `"Negative "` and `"neutral"` had inconsistent spacing and capitals, which split the 3 classes into 7 and made the reported scores meaningless. This version fixes that and the other issues found in the earlier run:

- Labels are normalised, so there are exactly 3 classes
- Images get the correct ResNet50 preprocessing (the earlier run scaled them to 0-1)
- Images and captions share one stratified split
- The backbone is frozen, with dropout and early stopping to limit overfitting
- Class weights handle the imbalance (Neutral is the largest class)
- Accuracy is reported next to a majority-class baseline, so a score can be judged fairly

## Author

**Purna Chandra Varupula**
B.Tech in Computer Science, GITAM Institute of Technology, Visakhapatnam
Software Developer at Codeft Digital

## License

For academic and research purposes. Dataset rights belong to their respective owners.
