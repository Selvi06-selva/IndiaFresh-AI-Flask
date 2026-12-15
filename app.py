from flask import Flask, render_template, request, jsonify, send_from_directory
from pathlib import Path
import uuid
import cv2

from inference import load_model, predict, draw_detections

BASE_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = BASE_DIR / "uploads"
UPLOAD_DIR.mkdir(exist_ok=True)

MODEL_PATH = BASE_DIR / "model" / "best_model.pth"

app = Flask(__name__)

# Load the current checkpoint once when the server starts.
model, device = load_model(MODEL_PATH)


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict_image():
    if "image" not in request.files:
        return jsonify({"error": "No image was uploaded."}), 400

    file = request.files["image"]

    if not file.filename:
        return jsonify({"error": "Please choose an image."}), 400

    allowed = {".jpg", ".jpeg", ".png", ".webp"}
    suffix = Path(file.filename).suffix.lower()

    if suffix not in allowed:
        return jsonify({
            "error": "Please upload a JPG, JPEG, PNG, or WEBP image."
        }), 400

    unique_name = f"{uuid.uuid4().hex}{suffix}"
    input_path = UPLOAD_DIR / unique_name
    file.save(input_path)

    image = cv2.imread(str(input_path))

    if image is None:
        input_path.unlink(missing_ok=True)
        return jsonify({"error": "The uploaded image could not be read."}), 400

    detections = predict(
        model,
        device,
        image,
        confidence_threshold=0.30,
        nms_iou_threshold=0.45
    )

    output = draw_detections(image, detections)

    output_name = f"{Path(unique_name).stem}_result.jpg"
    output_path = UPLOAD_DIR / output_name
    cv2.imwrite(str(output_path), output)

    results = []
    for det in detections:
        x1, y1, x2, y2 = det["box"]
        results.append({
            "name": det["class_name"],
            "confidence": round(det["confidence"] * 100, 2),
            "box": [
                round(x1, 1),
                round(y1, 1),
                round(x2, 1),
                round(y2, 1)
            ]
        })

    return jsonify({
        "success": True,
        "result_image": f"/uploads/{output_name}",
        "detections": results,
        "count": len(results)
    })


@app.route("/uploads/<path:filename>")
def uploaded_file(filename):
    return send_from_directory(UPLOAD_DIR, filename)


if __name__ == "__main__":
    print("=" * 60)
    print("IndiaFresh AI")
    print("=" * 60)
    print(f"Model: {MODEL_PATH}")
    print(f"Device: {device}")
    print("Open: http://127.0.0.1:5000")
    print("=" * 60)

    app.run(host="127.0.0.1", port=5000, debug=False)
