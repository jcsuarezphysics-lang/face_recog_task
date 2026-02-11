import cv2
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
from pathlib import Path

ONNX_MODEL = "facedet.onnx"


class FaceCropper:
    MAX_DIM: int = 640
    """Utility for detecting the most prominent face and returning a cropped PIL image."""

    def __init__(self):
        # Resolve ONNX model path relative to this file so it works from any working dir.
        model_path = Path(__file__).resolve().with_name(ONNX_MODEL)
        if not model_path.exists():
            raise FileNotFoundError(f"Face detector model not found: {model_path}")

        # Initialize ONNX-based face detector; input size updated per image.
        self.detector = cv2.FaceDetectorYN.create(
            str(model_path),
            config="",
            input_size=(320, 320),  # placeholder; we’ll update per image
            score_threshold=0.5,
            nms_threshold=0.5,
        )

    def detect_and_crop(self, image: Image.Image) -> Image.ImageMode:
        """Detect the largest face and return a tightly cropped PIL image."""
        rgb: np.ndarray = np.array(image.convert("RGB"))

        # this model expects BGR images
        bgr_input = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

        # limit the input size
        h, w, _ = bgr_input.shape
        if max(h, w) > self.MAX_DIM:
            scale = self.MAX_DIM / max(h, w)
            h, w = int(h * scale), int(w * scale)
            bgr_input = cv2.resize(bgr_input, (w, h))
            rgb = cv2.resize(rgb, (w, h))

        # adapt the model's input size to the image size for small images (max(h, w) < self.MAX_SIZE).
        self.detector.setInputSize((w, h))

        # inference
        _, faces = self.detector.detect(bgr_input)
        if faces is None or len(faces) == 0:
            return None

        # Only the first face found is returned. Generally, this is the most prominent one.
        # The user is responsible for providing an image that contains only the desired face.
        x, y, w, h = list(map(int, faces[0][:4]))
        return Image.fromarray(rgb[y : y + h, x : x + w, :])


if __name__ == "__main__":
    # usage example

    ori_image = Image.open("Five_Faces/jack/jack0.jpg")
    cropper = FaceCropper()
    crop_image = cropper.detect_and_crop(ori_image)

    plt.subplot(1, 2, 1)
    plt.imshow(ori_image)
    plt.subplot(1, 2, 2)
    plt.imshow(crop_image)
    plt.savefig("face_cropper_sample.png")
