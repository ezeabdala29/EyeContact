"""Writes reference landmarks (MediaPipe Tasks face landmarker, independent of
our ONNX pipeline) for the C++ integration test: tests/data/<image>_ref.txt
with lines "index x y" in pixels."""
import pathlib, sys
import cv2
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions, vision

ROOT = pathlib.Path(__file__).resolve().parents[2]
IDS = [33, 133, 263, 362, 1, 152, 10, 468, 473]
lm = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=str(ROOT / "tests/data/face_landmarker.task")), num_faces=1))
for name in sys.argv[1:]:
    img = cv2.imread(str(ROOT / "tests/data" / name))
    r = lm.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(img, cv2.COLOR_BGR2RGB)))
    h, w = img.shape[:2]
    p = r.face_landmarks[0]
    out = ROOT / "tests/data" / (pathlib.Path(name).stem + "_ref.txt")
    out.write_text("".join(f"{i} {p[i].x * w:.2f} {p[i].y * h:.2f}\n" for i in IDS))
    print("wrote", out)
