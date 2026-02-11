from PIL import Image
import matplotlib.pyplot as plt

from model import FaceRecognitionResnet18
from dataset import create_ttf
import torch
import sys
import torch.nn.functional as F
from os.path import split
from face_cropper import FaceCropper


def prepare_input(
    image_path: str, ttf: callable, face_extractor: FaceCropper
) -> torch.Tensor:
    pil_image = Image.open(image_path)
    pil_image = face_extractor.detect_and_crop(pil_image)
    x = ttf(pil_image)
    return pil_image, torch.unsqueeze(x, dim=0)


USAGE="""
Usage:
  python3 inference.py <model weights> <image path 1> <image path 2>

Example:
  python3 inference.py trained_model_898.pt Five_Faces/trump/trump10.jpg Five_Faces/trump/trump20.jpg
"""

if __name__ == "__main__":

    if len(sys.argv) != 4:
        print("Invalid input parameters!")
        print(USAGE)
        sys.exit()

    
    INPUT_DIM = 64
    face_extractor = FaceCropper()
    face_recog = FaceRecognitionResnet18(nclasses=898)
    _, ttf = create_ttf(input_dim=INPUT_DIM)

    # load model weigts
    face_recog.load_state_dict(torch.load(sys.argv[1]))
    face_recog.eval()

    # load input images
    ## image 1
    image_path1 = sys.argv[2]
    _, name1 = split(image_path1)
    pil_image1, input1 = prepare_input(image_path1, ttf, face_extractor)

    ## image 2
    image_path2 = sys.argv[3]
    _, name2 = split(image_path2)
    pil_image2, input2 = prepare_input(image_path2, ttf, face_extractor)

    # run inference
    enc1 = face_recog(input1)
    enc1 = F.normalize(enc1, dim=1, p=2)

    enc2 = face_recog(input2)
    enc2 = F.normalize(enc2, dim=1, p=2)

    # calculate the cosine similarity value
    #sim_score = (1.0 + (enc1 @ enc2.T).item()) / 2.0
    sim_score = (enc1 @ enc2.T).item()
    
    plt.subplot(1, 2, 1)
    plt.imshow(pil_image1)

    plt.subplot(1, 2, 2)
    plt.imshow(pil_image2)

    plt.tight_layout()
    plt.suptitle(f"Cosine Similarity score: {sim_score:<.2f}")
    plt.savefig(f"{name1}-vs-{name2}")
