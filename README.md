# Face Recognition Task

Simple face-recognition pipeline using:
- OpenCV face detection (`facedet.onnx`) for cropping
- ResNet18 + ArcFace-style head for training
- Cosine similarity for pairwise face comparison

## Project Structure

- `prepare_dataset.py`: crops faces and saves `*_cropped.jpg` images
- `train.py`: trains the face recognition model and saves best weights
- `inference.py`: compares two face images and outputs cosine similarity
- `dataset.py`: dataset loading and train/val transforms
- `model.py`: model definition (`FaceRecognitionResnet18`)
- `face_cropper.py`: face detector wrapper
- `facedet.onnx`: ONNX face detector model used by OpenCV

## Requirements

Install dependencies:

```bash
pip install -r requirements.txt
```

## Dataset 

Training: download from [here](https://www.kaggle.com/datasets/jessicali9530/lfw-dataset?resource=download) (Labelled Faces in the Wild (LFW) Dataset)

Testing: dowload from [here](https://www.kaggle.com/datasets/anku5hk/5-faces-dataset)


## Dataset Layout

Expected training layout:

```text
lfw_funneled/
  Person_A/
    image1.jpg
    image2.jpg
  Person_B/
    image1.jpg
    ...
```

After preprocessing, each identity folder should also contain cropped files:

```text
Person_A_0001_cropped.jpg
```

`train.py` only uses files containing `_cropped` in the filename.

## 1) Prepare Dataset

Generate cropped face images:

```bash
python3 prepare_dataset.py --dataset-dir lfw_funneled
```

Useful options:

```bash
# Recreate cropped files even if they already exist
python3 prepare_dataset.py --dataset-dir lfw_funneled --overwrite

# Check how many files would be processed without writing output
python3 prepare_dataset.py --dataset-dir lfw_funneled --dry-run
```

## 2) Train Model

Run training:

```bash
python3 train.py
```

Default settings in `train.py`:
- `LFW_DB="lfw_funneled"`
- `INPUT_DIM=64`
- `BATCH_SIZE=64`
- `EPOCHS=80`
- `DEVICE="cuda"`

Output:
- Best model weights saved as `trained_model_<num_classes>.pt`

## 3) Run Inference

Compare two images:

```bash
python3 inference.py trained_model_898.pt path/to/image1.jpg path/to/image2.jpg
```

Output:
- Saved figure named `<image1>-vs-<image2>`
- Figure title contains cosine similarity score

Notes:
- `inference.py` performs face cropping before embedding extraction.
- The current script initializes `FaceRecognitionResnet18(nclasses=898)`. This must match the number of classes used for the trained weights.

## Training/Data Notes

- Classes with fewer than 3 cropped images are removed in `dataset.py`.
- Validation split is approximately 10% while keeping at least one image per class in training.

## Results 

![Some samples](./sample.jpg)