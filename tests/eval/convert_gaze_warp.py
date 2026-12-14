"""Convert the "Look at Me!" gaze-warping CNN (Hsu et al. 2019, BSD-3) to ONNX.

Source: https://github.com/chihfanhsu/gaze_correction (TensorFlow 1 checkpoints,
weights/warping_model/flx/12/{L,R}).

The network is re-implemented in PyTorch, loaded from the checkpoint and
exported to ONNX. The exported graph returns the two per-pixel maps the
original model computes before its final resampling step:

    flow  (1, 2, 48, 64)  tanh flow in normalised [-1, 1] grid units (x, y)
    lcm   (1, 2, 48, 64)  softmax weights (image, white palette)

The C++ side applies the bilinear warp and the light-correction mix, exactly
like the original `transformation.apply_transformation` and `apply_lcm`.

Inputs (NHWC like the original, float32):
    img    (1, 48, 64, 3)   BGR eye patch / 255
    anchor (1, 48, 64, 12)  per eye landmark: (x - px, y - py) in patch pixels
    angle  (1, 2)           redirection angle in degrees (vertical, horizontal)

Two steps, because TensorFlow and PyTorch live in different environments:
    1. (python with tensorflow) dump weights and a TF reference run to .npz:
       python convert_gaze_warp.py dump <flx/12 dir> <work_dir> <gaze_correction_system dir>
    2. (python with torch) port, verify against the reference and export:
       python convert_gaze_warp.py export <work_dir> <output_dir>
"""
import argparse
import os
import sys

import numpy as np
try:  # the "dump" step runs in a TensorFlow environment without torch
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError:  # pragma: no cover
    torch = None

    class nn:  # minimal stand-ins so the class definitions below still parse
        Module = object

H, W = 48, 64


def load_checkpoint(prefix):
    os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")
    import tensorflow as tf  # imported lazily: only needed for conversion

    reader = tf.train.load_checkpoint(prefix)
    return {name: reader.get_tensor(name) for name in reader.get_variable_to_shape_map()}


class CnnBlk(nn.Module):
    """conv (no bias) -> relu -> batch norm (inference), as in tf_utils.cnn_blk."""

    def __init__(self, cin, cout, k):
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, k, padding=k // 2, bias=False)
        self.bn = nn.BatchNorm2d(cout, eps=1e-5)

    def forward(self, x):
        return self.bn(F.relu(self.conv(x)))


class TransModule(nn.Module):
    def __init__(self, cin, depth, ks):
        super().__init__()
        self.b0 = CnnBlk(cin, depth[0], ks[0])
        self.b1 = CnnBlk(depth[0], depth[1], ks[1])
        self.b2 = CnnBlk(depth[0] + depth[1], depth[2], ks[2])
        self.b3 = CnnBlk(depth[0] + depth[1] + depth[2], depth[3], ks[3])
        self.c4 = nn.Conv2d(depth[3], depth[4], ks[4], padding=ks[4] // 2, bias=False)

    def forward(self, x):
        b0 = self.b0(x)
        b1 = self.b1(b0)
        b2 = self.b2(torch.cat([b0, b1], 1))
        b3 = self.b3(torch.cat([b0, b1, b2], 1))
        return self.c4(b3)


def avg_pool_same_2x2_s1(x):
    """TF avg_pool 2x2 stride 1 'SAME': pads bottom/right, padded cells not counted."""
    s = F.avg_pool2d(F.pad(x, (0, 1, 0, 1)), 2, 1) * 4.0
    ones = torch.ones(1, 1, x.shape[2], x.shape[3], dtype=x.dtype)
    n = F.avg_pool2d(F.pad(ones, (0, 1, 0, 1)), 2, 1) * 4.0
    return s / n


class GazeWarp(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = nn.ModuleList([nn.Linear(2, 16), nn.Linear(16, 16), nn.Linear(16, 16)])
        cin = 3 + 12 + 16
        self.coarse = TransModule(cin, (32, 64, 64, 32, 16), (5, 3, 3, 3, 1))
        self.fine = TransModule(cin + 16, (32, 64, 32, 16, 4), (5, 3, 3, 3, 1))
        self.l0 = CnnBlk(2, 8, 3)
        self.l1 = CnnBlk(8, 8, 3)
        self.l2 = nn.Conv2d(8, 2, 1, bias=False)

    def forward(self, img, anchor, angle):
        a = angle
        for lin in self.enc:
            a = F.relu(lin(a))
        agl = a[:, :, None, None].expand(-1, -1, H, W)
        x = torch.cat([img.permute(0, 3, 1, 2), anchor.permute(0, 3, 1, 2), agl], 1)
        c = torch.tanh(self.coarse(F.avg_pool2d(x, 2, 2)))
        c = F.interpolate(c, scale_factor=2, mode="nearest")
        c = avg_pool_same_2x2_s1(c)
        f = self.fine(torch.cat([x, c], 1))
        flow = torch.tanh(f[:, 0:2])
        lcm = torch.softmax(self.l2(self.l1(self.l0(f[:, 2:4]))), dim=1)
        return flow, lcm


def assign(model, ckpt):
    def conv(m, name):
        k = ckpt[name + "/kernel"]  # HWIO
        m.weight.data = torch.from_numpy(np.ascontiguousarray(k.transpose(3, 2, 0, 1)))

    def blk(b, name):
        conv(b.conv, name + "/cnn")
        bn = name + "/bn_layer/"
        b.bn.weight.data = torch.from_numpy(ckpt[bn + "gamma"])
        b.bn.bias.data = torch.from_numpy(ckpt[bn + "beta"])
        b.bn.running_mean.data = torch.from_numpy(ckpt[bn + "moving_mean"])
        b.bn.running_var.data = torch.from_numpy(ckpt[bn + "moving_variance"])

    root = "warping_model/"
    for i, lin in enumerate(model.enc):
        p = root + "encoder/dnn_blk_%d/dnn/" % i
        lin.weight.data = torch.from_numpy(np.ascontiguousarray(ckpt[p + "kernel"].T))
        lin.bias.data = torch.from_numpy(ckpt[p + "bias"])
    for mod, nm in ((model.coarse, "coarse_level"), (model.fine, "fine_level")):
        p = root + "warping_module/" + nm + "/"
        for i, b in enumerate((mod.b0, mod.b1, mod.b2, mod.b3)):
            blk(b, p + "cnn_blk_%d" % i)
        conv(mod.c4, p + "cnn_4")
    p = root + "lcm_module/"
    blk(model.l0, p + "cnn_blk_0")
    blk(model.l1, p + "cnn_blk_1")
    conv(model.l2, p + "cnn_2")


def warp_and_light(img, flow, lcm):
    """numpy re-implementation of apply_transformation + apply_lcm (NHWC img)."""
    h, w = img.shape[1], img.shape[2]
    gx, gy = np.meshgrid(np.linspace(-1, 1, w), np.linspace(-1, 1, h))
    x = 0.5 * (gx + flow[0, 0] + 1.0) * w
    y = 0.5 * (gy + flow[0, 1] + 1.0) * h
    x0 = np.floor(x).astype(int)
    y0 = np.floor(y).astype(int)
    x1, y1 = x0 + 1, y0 + 1
    x0 = np.clip(x0, 0, w - 1); x1 = np.clip(x1, 0, w - 1)
    y0 = np.clip(y0, 0, h - 1); y1 = np.clip(y1, 0, h - 1)
    im = img[0]
    wa = ((x1 - x) * (y1 - y))[..., None]
    wb = ((x1 - x) * (y - y0))[..., None]
    wc = ((x - x0) * (y1 - y))[..., None]
    wd = ((x - x0) * (y - y0))[..., None]
    out = wa * im[y0, x0] + wb * im[y1, x0] + wc * im[y0, x1] + wd * im[y1, x1]
    return out * lcm[0, 0][..., None] + lcm[0, 1][..., None]


def tf_reference(src_dir, prefix, img, anchor, angle):
    """Runs the original TF1 graph (from the cloned repo) for verification."""
    os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")  # tf.layers needs Keras 2
    import tensorflow.compat.v1 as tf

    tf.disable_v2_behavior()
    # The original code does "import tensorflow as tf" and uses TF1 APIs.
    sys.modules["tensorflow"] = tf
    sys.path.insert(0, src_dir)
    import flx  # noqa: E402  (original model code)

    class Conf:
        height, width, encoded_agl_dim = H, W, 16

    g = tf.Graph()
    with g.as_default():
        i = tf.placeholder(tf.float32, [None, H, W, 3])
        fp = tf.placeholder(tf.float32, [None, H, W, 12])
        ag = tf.placeholder(tf.float32, [None, 2])
        ph = tf.placeholder(tf.bool)
        pred, flow_raw, lcm = flx.inference(i, fp, ag, ph, Conf)
        sess = tf.Session(graph=g)
        tf.train.Saver(tf.global_variables()).restore(sess, prefix)
        return sess.run([pred, flow_raw, lcm], {i: img, fp: anchor, ag: angle, ph: False})


def synthetic_inputs(seed=0):
    rng = np.random.default_rng(seed)
    img = rng.uniform(0.2, 0.9, (1, H, W, 3)).astype(np.float32)
    pts = [(10, 26), (22, 18), (40, 18), (54, 26), (40, 32), (22, 32)]
    anchor = np.zeros((1, H, W, 12), np.float32)
    yy, xx = np.mgrid[0:H, 0:W]
    for k, (px, py) in enumerate(pts):
        anchor[0, :, :, 2 * k] = xx - px
        anchor[0, :, :, 2 * k + 1] = yy - py
    angle = np.array([[-12.0, 8.0]], np.float32)
    return img, anchor, angle


def dump(ckpt_root, work_dir, src_dir):
    os.makedirs(work_dir, exist_ok=True)
    img, anchor, angle = synthetic_inputs()
    for side in ("L", "R"):
        prefix = os.path.join(ckpt_root, side, side)
        np.savez(os.path.join(work_dir, "weights_%s.npz" % side), **load_checkpoint(prefix))
        pred, flow_raw, lcm = tf_reference(src_dir, prefix, img, anchor, angle)
        np.savez(os.path.join(work_dir, "ref_%s.npz" % side), pred=pred, flow_raw=flow_raw, lcm=lcm)
        print("dumped", side)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["dump", "export"])
    ap.add_argument("paths", nargs="+")
    args = ap.parse_args()
    if args.step == "dump":
        dump(*args.paths)
        return
    work_dir, out_dir = args.paths
    os.makedirs(out_dir, exist_ok=True)
    for side in ("L", "R"):
        model = GazeWarp().eval()
        assign(model, dict(np.load(os.path.join(work_dir, "weights_%s.npz" % side))))
        img, anchor, angle = synthetic_inputs()
        with torch.no_grad():
            flow, lcm = model(torch.from_numpy(img), torch.from_numpy(anchor), torch.from_numpy(angle))
        flow, lcm = flow.numpy(), lcm.numpy()
        if True:
            ref = np.load(os.path.join(work_dir, "ref_%s.npz" % side))
            ref_pred, ref_flow_raw, ref_lcm = ref["pred"], ref["flow_raw"], ref["lcm"]
            d_flow = np.abs(np.tanh(ref_flow_raw).transpose(0, 3, 1, 2) - flow).max()
            d_lcm = np.abs(ref_lcm.transpose(0, 3, 1, 2) - lcm).max()
            d_img = np.abs(warp_and_light(img, flow, lcm) - ref_pred[0]).max()
            print("[%s] max |diff| flow %.2e  lcm %.2e  image %.2e" % (side, d_flow, d_lcm, d_img))
            if max(d_flow, d_lcm, d_img) > 1e-3:
                sys.exit("verification failed for " + side)
        path = os.path.join(out_dir, "gaze_warp_%s.onnx" % side)
        torch.onnx.export(
            model,
            (torch.from_numpy(img), torch.from_numpy(anchor), torch.from_numpy(angle)),
            path,
            input_names=["img", "anchor", "angle"],
            output_names=["flow", "lcm"],
            opset_version=17,
            dynamo=False,
        )
        print("wrote", path, os.path.getsize(path), "bytes")


if __name__ == "__main__":
    main()
