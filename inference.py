from pathlib import Path
import cv2
import torch
import torch.nn as nn


CLASS_NAMES = [
    "brinjal",
    "onion",
    "potato",
    "tomato",
    "bitter_gourd",
    "banana",
    "pineapple",
    "pomegranate",
]

IMG_SIZE = 256
GRID = 32
NUM_CLASSES = 8


class ScratchDetector(nn.Module):
    def __init__(self):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),

            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),

            nn.Conv2d(256, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),

            nn.Conv2d(128, 5 + NUM_CLASSES, kernel_size=1),
        )

    def forward(self, x):
        x = self.features(x)
        return x.permute(0, 2, 3, 1)


def load_model(model_path):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = ScratchDetector().to(device)

    checkpoint = torch.load(
        model_path,
        map_location=device,
        weights_only=False
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    print(f"Loaded checkpoint epoch: {checkpoint.get('epoch', 'unknown')}")
    print(f"Device: {device}")

    return model, device


def preprocess(image_bgr):
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(image_rgb, (IMG_SIZE, IMG_SIZE))

    tensor = torch.from_numpy(resized).float() / 255.0
    tensor = tensor.permute(2, 0, 1).unsqueeze(0)

    return tensor


def box_iou(box1, box2):
    xa = max(box1[0], box2[0])
    ya = max(box1[1], box2[1])
    xb = min(box1[2], box2[2])
    yb = min(box1[3], box2[3])

    inter = max(0.0, xb - xa) * max(0.0, yb - ya)

    area1 = max(0.0, box1[2] - box1[0]) * max(0.0, box1[3] - box1[1])
    area2 = max(0.0, box2[2] - box2[0]) * max(0.0, box2[3] - box2[1])

    union = area1 + area2 - inter

    return inter / union if union > 0 else 0.0


def classwise_nms(detections, iou_threshold=0.45):
    kept = []

    for class_id in range(NUM_CLASSES):
        class_dets = [
            d for d in detections
            if d["class_id"] == class_id
        ]

        class_dets.sort(
            key=lambda d: d["confidence"],
            reverse=True
        )

        while class_dets:
            best = class_dets.pop(0)
            kept.append(best)

            remaining = []
            for candidate in class_dets:
                if box_iou(best["box"], candidate["box"]) < iou_threshold:
                    remaining.append(candidate)

            class_dets = remaining

    return sorted(
        kept,
        key=lambda d: d["confidence"],
        reverse=True
    )


def predict(
    model,
    device,
    image_bgr,
    confidence_threshold=0.30,
    nms_iou_threshold=0.45
):
    original_h, original_w = image_bgr.shape[:2]

    input_tensor = preprocess(image_bgr).to(device)

    with torch.no_grad():
        prediction = model(input_tensor)[0]

    objectness = torch.sigmoid(prediction[..., 0])
    boxes = torch.sigmoid(prediction[..., 1:5])
    class_scores = torch.sigmoid(prediction[..., 5:])

    detections = []

    for gy in range(GRID):
        for gx in range(GRID):
            obj_conf = float(objectness[gy, gx].item())

            scores = class_scores[gy, gx]
            class_id = int(torch.argmax(scores).item())
            class_conf = float(scores[class_id].item())

            confidence = obj_conf * class_conf

            if confidence < confidence_threshold:
                continue

            x = float(boxes[gy, gx, 0].item())
            y = float(boxes[gy, gx, 1].item())
            w = float(boxes[gy, gx, 2].item())
            h = float(boxes[gy, gx, 3].item())

            x1 = (x - w / 2.0) * original_w
            y1 = (y - h / 2.0) * original_h
            x2 = (x + w / 2.0) * original_w
            y2 = (y + h / 2.0) * original_h

            x1 = max(0.0, min(float(original_w - 1), x1))
            y1 = max(0.0, min(float(original_h - 1), y1))
            x2 = max(0.0, min(float(original_w - 1), x2))
            y2 = max(0.0, min(float(original_h - 1), y2))

            if x2 <= x1 or y2 <= y1:
                continue

            detections.append({
                "class_id": class_id,
                "class_name": CLASS_NAMES[class_id],
                "confidence": confidence,
                "box": [x1, y1, x2, y2],
            })

    return classwise_nms(
        detections,
        iou_threshold=nms_iou_threshold
    )


def draw_detections(image, detections):
    output = image.copy()

    for det in detections:
        x1, y1, x2, y2 = [
            int(round(v)) for v in det["box"]
        ]

        label = (
            f'{det["class_name"]} '
            f'{det["confidence"] * 100:.2f}%'
        )

        cv2.rectangle(
            output,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            3
        )

        (tw, th), baseline = cv2.getTextSize(
            label,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            2
        )

        top = max(0, y1 - th - baseline - 8)

        cv2.rectangle(
            output,
            (x1, top),
            (x1 + tw + 10, y1),
            (0, 255, 0),
            -1
        )

        cv2.putText(
            output,
            label,
            (x1 + 5, y1 - 6),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 0, 0),
            2,
            cv2.LINE_AA
        )

    return output
