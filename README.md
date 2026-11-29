# face_recognition_project
# Facial Recognition System

A facial detection and recognition system built with Python and deep learning. Faces are detected with **MTCNN**, converted to feature vectors by a pre-trained **EfficientNet-Lite0** model, and identified by a **Logistic Regression** classifier. The project runs in Google Colab.

## Table of Contents
1. [Project Overview](#1-project-overview)
2. [Dataset Details](#2-dataset-details)
3. [Preprocessing Steps](#3-preprocessing-steps)
4. [Facial Recognition Approach](#4-facial-recognition-approach)
5. [Model Implementation](#5-model-implementation)
6. [Steps to Run the Project](#6-steps-to-run-the-project)
7. [Results and Insights](#7-results-and-insights)
8. [Challenges Faced](#8-challenges-faced)
9. [Possible Improvements](#9-possible-improvements)
10. [Repository Structure](#10-repository-structure)

---

## 1. Project Overview

The system takes an image, finds the face(s) in it, and identifies who they are from a set of known people. If the model is not confident enough, it labels the face **Unknown**.

Pipeline:

```
Image -> MTCNN face detection -> crop + resize (224x224) -> EfficientNet-Lite0 embedding
      -> StandardScaler -> Logistic Regression -> person name + confidence
```

## 2. Dataset Details

- LFW-style (Labeled Faces in the Wild) collection of celebrity face images.
- **4,487 images** of **2,795 people**, supplied as a single flat folder with files named `Firstname_Lastname_0001.jpg`.
- Most people have only 1-2 images; no one has more than 8.
- Only people with **at least 5 images** are used for training: **68 people, 381 images** (up to 20 images per person).
- People with fewer images are used as "strangers" to test whether the system correctly rejects unknown faces.
- The dataset is not included in this repository because of its size. Place it as `Face Recognition.zip` in your Google Drive (see step 6).

## 3. Preprocessing Steps

1. Extract the zip and regroup images into one folder per person, using the name in the file name.
2. Keep only people with at least 5 images (`MIN_SAMPLES = 5`).
3. Detect faces with MTCNN and crop the largest one. If no face is found, the image is treated as an already-cropped face.
4. Resize the face to 224x224 pixels and scale pixel values to [0, 1].
5. Extract a 1280-dimensional embedding with EfficientNet-Lite0 and L2-normalise it.
6. Split the data 80% train / 20% test, stratified by person (`random_state = 42`).

## 4. Facial Recognition Approach

This project uses a **deep learning** approach (not OpenCV Haar cascades or Dlib):

| Stage | Method |
|---|---|
| Face detection | **MTCNN** (multi-task cascaded convolutional network) |
| Feature extraction | **EfficientNet-Lite0** pre-trained feature vector (TensorFlow Hub) |
| Classification | **StandardScaler + Logistic Regression** (C = 10) |
| Unknown rejection | If the top predicted probability is below a threshold (default 0.2), the face is labelled "Unknown" |

OpenCV is used for image loading, resizing and drawing boxes.

## 5. Model Implementation

All code is in `face_recognition_project.ipynb`. The `FaceRecognitionSystem` class contains:

- `detect_faces()`: finds every face and returns bounding boxes.
- `get_embedding()` / `embed_image_file()`: turns a face into a feature vector.
- `process_dataset()`: loads the images and builds the embeddings.
- `train_classifier()`: stratified train/test split, trains the classifier, returns predictions.
- `recognize()`: detects and identifies all faces in a new image.
- `save()` / `load()`: stores and restores the trained model.

The notebook loads and preprocesses the dataset, implements detection and recognition, then trains and evaluates the model on held-out images.

## 6. Steps to Run the Project

1. Upload `Face Recognition.zip` to the root of your Google Drive (`My Drive`).
2. Open [Google Colab](https://colab.research.google.com), choose **File > Upload notebook**, and select `face_recognition_project.ipynb`.
3. In the configuration cell, check that `ZIP_PATH` matches your zip file name.
4. Run all cells from top to bottom (a CPU runtime is enough). If Colab asks you to restart after the install cell, restart and continue from the imports cell.
5. Approve the Google Drive permission prompt. The trained model is saved to `My Drive/face_recognition_model.pkl`.
6. To test your own photo, set `USE_UPLOAD = True` in the "face detection and recognition on a photo" cell and upload an image.

Dependencies are listed in `requirements.txt` (the first notebook cell installs the ones Colab lacks).

## 7. Results and Insights

### Dataset and model summary

| Item | Value |
|---|---|
| People / images used | 68 / 381 |
| Train / test images | 304 / 77 |
| Train accuracy | 100% |
| Test accuracy (held-out images) | **46.8%** (random guessing would be about 1.5%) |

### Performance evaluation

| Metric | Value |
|---|---|
| Macro precision | _fill in_ |
| Macro recall | _fill in_ |
| Macro F1-score | _fill in_ |
| Strangers wrongly accepted (**false positives**) at threshold 0.2 | _fill in_ % |
| Known people wrongly rejected (**false negatives**) at threshold 0.2 | _fill in_ % |
| Known people misidentified at threshold 0.2 | _fill in_ % |

In this multi-class setting every wrong prediction counts as one false positive for the person the model named and one false negative for the person who was actually in the image. The notebook also reports per-person TP / FP / FN and the most common mix-ups.

### Visual results

**Dataset: images per person**

![Dataset distribution](images/dataset_distribution.png)

**Confusion matrix**

![Confusion matrix](images/confusion_matrix.png)

**Recognition on held-out test images** (green title = correct, red = wrong)

![Test predictions](images/test_predictions.png)

**Face detection and recognition on a photo**

![Detection and recognition](images/detection_demo.png)

### Key observations

- Standardising the features was the key improvement: without it, the classifier predicted almost the same person for every face at about 2% confidence. After adding `StandardScaler` and a weaker regulariser, test accuracy rose to about 47%.
- Training accuracy is 100% while test accuracy is about 47%, which shows the model is limited by the very small number of images per person (about 4 for training).
- Raising the confidence threshold rejects more strangers (fewer false positives) but also rejects more known people (more false negatives). The threshold table in the notebook shows this trade-off.

## 8. Challenges Faced

- Very few images per person (about 4 training images each), which limits accuracy.
- EfficientNet-Lite0 is trained on general objects, not faces, so its features separate identities only moderately.
- Unscaled features with a heavily regularised linear SVC gave near-constant predictions; fixed with standardisation and a weaker regulariser.
- The images are already cropped, so MTCNN sometimes detects no face; a whole-image fallback is used.
- A closed-set classifier always names someone, so a confidence threshold is needed to reject unknown faces.
- Colab resets its storage when the runtime restarts, so the dataset is rebuilt from the zip in Google Drive each session.

## 9. Possible Improvements

- Use a face-specific embedding model (FaceNet, ArcFace, VGGFace, for example through `deepface`); this usually raises accuracy a lot.
- Data augmentation (flip, brightness, small rotations) and more images per person.
- Align faces using the MTCNN landmarks before embedding.
- Cross-validation and threshold tuning on a validation set.
- Real-time recognition from a webcam or video stream.

## 10. Repository Structure

```
.
├── face_recognition_project.ipynb   # complete notebook (data prep, model, evaluation, visuals)
├── README.md                        # this file
├── requirements.txt                 # Python dependencies
└── images/                          # screenshots used in this README
    ├── dataset_distribution.png
    ├── confusion_matrix.png
    ├── test_predictions.png
    └── detection_demo.png
```

## Acknowledgements

- Dataset: Labeled Faces in the Wild (LFW).
- Models: MTCNN and EfficientNet-Lite0 (TensorFlow Hub).
