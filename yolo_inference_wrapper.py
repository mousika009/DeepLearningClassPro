
from pathlib import Path
import argparse
import numpy as np
import torch
from PIL import Image
from ultralytics import YOLO


# 1. Project paths and inference settings
MODEL_PATH = Path("yolov8n.pt")
IMAGE_PATH = Path("data/idd/images/traffic-1.jpg")

IMAGE_SIZE = 640
CONFIDENCE_THRESHOLD = 0.25
IOU_THRESHOLD = 0.45
MAX_DETECTIONS = 100
DEVICE = "cpu"


class YOLOInferenceWrapper:

    def __init__(self, model_path, device="cpu", conf=0.25,
                 iou=0.45, max_detections=100):

        if not Path(model_path).is_file():
            raise FileNotFoundError(
                f"Checkpoint not found: {Path(model_path).resolve()}"
            )

        self.model = YOLO(str(model_path))
        self.device = device
        self.conf = conf
        self.iou = iou
        self.max_detections = max_detections

    def validate_input(self, images):

        if not isinstance(images, torch.Tensor):
            raise TypeError("Input must be a torch.Tensor.")

        if images.ndim != 4:
            raise ValueError("Expected shape [B, 3, H, W].")

        batch, channels, height, width = images.shape

        if channels != 3:
            raise ValueError("Expected 3 RGB channels.")

        if batch < 1:
            raise ValueError("Batch size must be at least one.")

        if height % 32 != 0 or width % 32 != 0:
            raise ValueError(
                "Height and width must be multiples of 32."
            )

        if images.dtype != torch.float32:
            raise TypeError("Input tensor must be torch.float32.")

        if not torch.isfinite(images).all():
            raise ValueError("Input contains NaN or infinite values.")

        if images.min().item() < 0.0 or images.max().item() > 1.0:
            raise ValueError("Input values must be in [0.0, 1.0].")

    @torch.inference_mode()
    def __call__(self, images):

        self.validate_input(images)

        results = self.model.predict(
            source=images,
            conf=self.conf,
            iou=self.iou,
            max_det=self.max_detections,
            device=self.device,
            verbose=False,
        )

        batch = images.shape[0]

        detections = torch.zeros(
            (batch, self.max_detections, 6),
            dtype=torch.float32
        )

        valid_counts = torch.zeros(
            (batch,), dtype=torch.int64
        )

        for index, result in enumerate(results):

            if result.boxes is None or len(result.boxes) == 0:
                continue

            xyxy = result.boxes.xyxy.detach().cpu().to(torch.float32)
            confidence = result.boxes.conf.detach().cpu().to(torch.float32)
            class_id = result.boxes.cls.detach().cpu().to(torch.float32)

            rows = torch.cat(
                (
                    xyxy,
                    confidence.unsqueeze(1),
                    class_id.unsqueeze(1)
                ),
                dim=1
            )

            count = min(rows.shape[0], self.max_detections)

            detections[index, :count] = rows[:count]
            valid_counts[index] = count

        return detections, valid_counts


def image_to_tensor(image_path, image_size):

    image = Image.open(image_path).convert("RGB")

    image = image.resize((image_size, image_size))

    array = np.asarray(image)

    tensor = torch.from_numpy(array).permute(2, 0, 1)

    tensor = tensor.to(torch.float32) / 255.0

    return tensor.unsqueeze(0).contiguous()


def export_onnx(model_path, image_size, device):

    model = YOLO(str(model_path))

    output_path = model.export(
        format="onnx",
        imgsz=image_size,
        opset=17,
        dynamic=False,
        simplify=False,
        half=False,
        device=device,
    )

    print("ONNX export completed:", output_path)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--export",
        action="store_true",
        help="Also export the trained model to ONNX."
    )

    args = parser.parse_args()

    wrapper = YOLOInferenceWrapper(
        MODEL_PATH,
        DEVICE,
        CONFIDENCE_THRESHOLD,
        IOU_THRESHOLD,
        MAX_DETECTIONS
    )

    input_tensor = image_to_tensor(IMAGE_PATH, IMAGE_SIZE)

    print("INPUT CONTRACT")
    print("shape:", tuple(input_tensor.shape))
    print("dtype:", input_tensor.dtype)
    print(
        "range:",
        (input_tensor.min().item(), input_tensor.max())
    )

    detections, valid_counts = wrapper(input_tensor)

    print("\nOUTPUT CONTRACT")
    print("detections shape:", tuple(detections.shape))
    print("detections dtype:", detections.dtype)
    print("valid_counts shape:", tuple(valid_counts.shape))
    print("valid_counts dtype:", valid_counts.dtype)
    print("number of detections:", valid_counts.tolist())

    if valid_counts[0].item() > 0:

        print(
            "first detection [x1,y1,x2,y2,conf,class]:",
            detections[0, 0].tolist()
        )

    else:
        print("No objects detected in the sample image.")

    if args.export:
        export_onnx(MODEL_PATH, IMAGE_SIZE, DEVICE)


if __name__ == "__main__":
    main()
