"""End-to-end evaluation of EyeContactCPP on a real video.

1. Runs EyeContactCLI on the input video (full tracking, as in live use).
2. For every Nth frame with an open-eyed face (found by an INDEPENDENT
   detector: the MediaPipe Tasks face landmarker), measures on input and
   output:
     * eye-contact probability (rehg-lab eye-contact-cnn, Chong et al. 2020)
     * iris offset from the eye-opening centre, in eye widths
3. Prints a summary and writes eval_report.json; exits non-zero when the
   acceptance thresholds are not met.

usage: python -I tests/eval/evaluate.py [--video path] [--step 6] [--cli path]
"""
from __future__ import annotations

import argparse
import json
import pathlib
import subprocess
import sys

import cv2
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(HERE))

from eye_contact_scorer import EyeContactScorer  # noqa: E402

import mediapipe as mp  # noqa: E402
from mediapipe.tasks.python import BaseOptions, vision  # noqa: E402

RIGHT = dict(outer=33, inner=133, up=159, down=145, iris=468, ear=(33, 160, 158, 133, 153, 144))
LEFT = dict(outer=263, inner=362, up=386, down=374, iris=473, ear=(263, 387, 385, 362, 380, 373))


def ear(p: np.ndarray, i: tuple[int, ...]) -> float:
    h = np.linalg.norm(p[i[0]] - p[i[3]])
    return float((np.linalg.norm(p[i[1]] - p[i[5]]) + np.linalg.norm(p[i[2]] - p[i[4]])) / (2 * h + 1e-6))


def iris_offset(p: np.ndarray, e: dict) -> float:
    a, b = p[e["outer"]], p[e["inner"]]
    width = np.linalg.norm(b - a) + 1e-6
    opening = ((a + b) / 2 + (p[e["up"]] + p[e["down"]]) / 2) / 2
    return float(np.linalg.norm(p[e["iris"]] - opening) / width)


def iris_vec(p: np.ndarray, e: dict) -> np.ndarray:
    """Iris position relative to the eye-opening centre, in eye widths (image axes)."""
    a, b = p[e["outer"]], p[e["inner"]]
    left, right = (a, b) if a[0] < b[0] else (b, a)
    width = np.linalg.norm(right - left) + 1e-6
    ex = (right - left) / width
    ey = np.array([-ex[1], ex[0]])
    mid = (a + b) / 2
    lid = (p[e["up"]] + p[e["down"]]) / 2
    opening = mid + ey * np.dot(lid - mid, ey)
    d = p[e["iris"]] - opening
    return np.array([np.dot(d, ex), np.dot(d, ey)]) / width


def direction(v: np.ndarray) -> str:
    if abs(v[0]) < 0.06 and abs(v[1]) < 0.05:
        return "center"
    if abs(v[0]) / 0.06 >= abs(v[1]) / 0.05:
        return "left" if v[0] < 0 else "right"
    return "up" if v[1] < 0 else "down"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", default=str(ROOT / "tests/data/demo_video.avi"))
    ap.add_argument("--cli", default=str(ROOT / "build/EyeContactCLI.exe"))
    ap.add_argument("--step", type=int, default=6)
    ap.add_argument("--out", default=str(ROOT / "tests/out"))
    ap.add_argument("--extra", default="", help="extra CLI arguments, e.g. \"--mode rerender\"")
    args = ap.parse_args()

    out_dir = pathlib.Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_video = out_dir / "eval_output.avi"
    cmd = [args.cli, "--input", args.video, "--output", str(out_video), "--csv", str(out_dir / "eval_frames.csv"), *args.extra.split()]
    print("running:", " ".join(cmd), flush=True)
    res = subprocess.run(cmd, capture_output=True, text=True)
    print(res.stderr.strip().splitlines()[-1] if res.stderr else "")
    if res.returncode != 0:
        print(res.stderr)
        return 1

    landmarker = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(ROOT / "tests/data/face_landmarker.task")), num_faces=1))
    scorer = EyeContactScorer(ROOT / "tests/data/model_weights.pkl")

    def landmarks(img: np.ndarray) -> np.ndarray | None:
        r = landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(img, cv2.COLOR_BGR2RGB)))
        if not r.face_landmarks:
            return None
        h, w = img.shape[:2]
        return np.array([[q.x * w, q.y * h] for q in r.face_landmarks[0]], dtype=np.float32)

    cin, cout = cv2.VideoCapture(args.video), cv2.VideoCapture(str(out_video))
    rows = []
    i = 0
    while True:
        ok1, fin = cin.read()
        ok2, fout = cout.read()
        if not ok1 or not ok2:
            break
        if i % args.step == 0:
            p_in = landmarks(fin)
            if p_in is not None and min(ear(p_in, RIGHT["ear"]), ear(p_in, LEFT["ear"])) > 0.22:
                p_out = landmarks(fout)
                h, w = fin.shape[:2]
                box = scorer.expand_box(*p_in.min(0), *p_in.max(0), w, h)
                row = dict(frame=i, score_in=scorer.score(fin, box), score_out=scorer.score(fout, box),
                           off_in=(iris_offset(p_in, RIGHT) + iris_offset(p_in, LEFT)) / 2,
                           direction=direction((iris_vec(p_in, RIGHT) + iris_vec(p_in, LEFT)) / 2))
                row["off_out"] = (iris_offset(p_out, RIGHT) + iris_offset(p_out, LEFT)) / 2 if p_out is not None else float("nan")
                rows.append(row)
        i += 1

    if not rows:
        print("no evaluable frames")
        return 1
    s_in = np.array([r["score_in"] for r in rows])
    s_out = np.array([r["score_out"] for r in rows])
    o_in = np.array([r["off_in"] for r in rows])
    o_out = np.array([r["off_out"] for r in rows])
    averted = s_in < 0.5
    summary = {
        "frames_evaluated": len(rows),
        "mean_score_in": float(s_in.mean()), "mean_score_out": float(s_out.mean()),
        "contact_rate_in": float((s_in > 0.5).mean()), "contact_rate_out": float((s_out > 0.5).mean()),
        "averted_frames": int(averted.sum()),
        "averted_fixed_rate": float((s_out[averted] > 0.5).mean()) if averted.any() else float("nan"),
        "mean_iris_offset_in": float(np.nanmean(o_in)), "mean_iris_offset_out": float(np.nanmean(o_out)),
        "already_contact_kept_rate": float((s_out[~averted] > 0.5).mean()) if (~averted).any() else float("nan"),
    }
    by_dir = {}
    for d in ("center", "left", "right", "up", "down"):
        sel = [r for r in rows if r["direction"] == d]
        if sel:
            by_dir[d] = dict(n=len(sel), contact_in=float(np.mean([r["score_in"] > 0.5 for r in sel])),
                             contact_out=float(np.mean([r["score_out"] > 0.5 for r in sel])))
    summary["by_direction"] = by_dir
    (out_dir / "eval_report.json").write_text(json.dumps({"summary": summary, "frames": rows}, indent=1))
    for k, v in summary.items():
        if k == "by_direction":
            continue
        print(f"{k:28s} {v:.3f}" if isinstance(v, float) else f"{k:28s} {v}")
    print("direction   n   contact_in  contact_out")
    for d, v in by_dir.items():
        print(f"{d:8s} {v['n']:4d}   {v['contact_in']:.2f}        {v['contact_out']:.2f}")

    # Acceptance: clear improvement on averted frames without breaking frames
    # that already had eye contact.
    ok = (summary["contact_rate_out"] >= summary["contact_rate_in"] + 0.15
          and summary["averted_fixed_rate"] >= 0.35
          and summary["already_contact_kept_rate"] >= 0.95)
    print("RESULT:", "PASS" if ok else "FAIL")
    return 0 if ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
