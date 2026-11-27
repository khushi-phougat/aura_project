"""
Train a Custom Gesture CNN (Pure NumPy + OpenCV)
------------------------------------------------
Loads cropped hand images from data/gestures/<class_name>/*.png,
trains a 2-layer CNN with Adam + Cross-Entropy, and saves the best
model weights to models/gesture_cnn.npz.
"""

import json
import time
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "gestures"
MODEL_OUT = PROJECT_ROOT / "models" / "gesture_cnn.npz"
META_OUT = PROJECT_ROOT / "models" / "gesture_cnn_meta.json"

IMG_SIZE = 64
EPOCHS = 20
BATCH_SIZE = 32
LR = 1e-3
SEED = 42


def load_dataset(data_dir: Path, img_size: int = IMG_SIZE):
    classes = sorted([d.name for d in data_dir.iterdir() if d.is_dir()])
    if not classes:
        raise RuntimeError(f"No class folders found in {data_dir}")

    images, labels = [], []
    for idx, cls in enumerate(classes):
        for p in sorted((data_dir / cls).glob("*.png")):
            img = cv2.imread(str(p))
            if img is None:
                continue
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = cv2.resize(img, (img_size, img_size), interpolation=cv2.INTER_AREA)
            images.append(img.astype(np.float32) / 255.0)
            labels.append(idx)

    X = np.array(images, dtype=np.float32).transpose(0, 3, 1, 2)  # (N, C, H, W)
    y = np.array(labels, dtype=np.int64)
    return X, y, classes


def stratified_split(X, y, val_ratio=0.2, seed=SEED):
    rng = np.random.default_rng(seed)
    train_idx, val_idx = [], []
    for cls in np.unique(y):
        cls_idx = np.where(y == cls)[0]
        rng.shuffle(cls_idx)
        n_val = max(1, int(len(cls_idx) * val_ratio))
        val_idx.extend(cls_idx[:n_val])
        train_idx.extend(cls_idx[n_val:])
    rng.shuffle(train_idx)
    rng.shuffle(val_idx)
    return X[train_idx], y[train_idx], X[val_idx], y[val_idx]


def im2col(x, k=3, pad=1):
    N, C, H, W = x.shape
    x_pad = np.pad(x, ((0, 0), (0, 0), (pad, pad), (pad, pad)), mode="constant")
    cols = np.lib.stride_tricks.sliding_window_view(x_pad, (k, k), axis=(2, 3))
    # cols: (N, C, H, W, k, k) -> (N*H*W, C*k*k)
    cols = cols.transpose(0, 2, 3, 1, 4, 5).reshape(N * H * W, C * k * k)
    return cols


def col2im(dcols, x_shape, k=3, pad=1):
    N, C, H, W = x_shape
    dx_pad = np.zeros((N, C, H + 2 * pad, W + 2 * pad), dtype=np.float32)
    dcols_reshaped = dcols.reshape(N, H, W, C, k, k).transpose(0, 3, 1, 2, 4, 5)
    for i in range(k):
        for j in range(k):
            dx_pad[:, :, i : i + H, j : j + W] += dcols_reshaped[:, :, :, :, i, j]
    return dx_pad[:, :, pad:-pad, pad:-pad]


def maxpool2x2_forward(x):
    N, C, H, W = x.shape
    x_reshaped = x.reshape(N, C, H // 2, 2, W // 2, 2)
    out = x_reshaped.max(axis=(3, 5))
    mask = x_reshaped == out[:, :, :, None, :, None]
    return out, (x.shape, mask)


def maxpool2x2_backward(dout, cache):
    x_shape, mask = cache
    N, C, H, W = x_shape
    dout_expanded = dout[:, :, :, None, :, None]
    dx_reshaped = mask * dout_expanded
    return dx_reshaped.reshape(x_shape)


class GestureCNN:
    def __init__(self, num_classes: int, seed: int = SEED):
        rng = np.random.default_rng(seed)
        self.params = {
            "W1": (rng.standard_normal((8, 3 * 3 * 3)) * np.sqrt(2.0 / 27)).astype(np.float32),
            "b1": np.zeros(8, dtype=np.float32),
            "W2": (rng.standard_normal((16, 8 * 3 * 3)) * np.sqrt(2.0 / 72)).astype(np.float32),
            "b2": np.zeros(16, dtype=np.float32),
            "W3": (rng.standard_normal((16 * 16 * 16, 64)) * np.sqrt(2.0 / 4096)).astype(np.float32),
            "b3": np.zeros(64, dtype=np.float32),
            "W4": (rng.standard_normal((64, num_classes)) * np.sqrt(2.0 / 64)).astype(np.float32),
            "b4": np.zeros(num_classes, dtype=np.float32),
        }
        self.m = {k: np.zeros_like(v) for k, v in self.params.items()}
        self.v = {k: np.zeros_like(v) for k, v in self.params.items()}
        self.t = 0

    def forward(self, x):
        N = x.shape[0]
        # Conv1 + ReLU + Pool1
        col1 = im2col(x, 3, 1)
        z1 = (col1 @ self.params["W1"].T + self.params["b1"]).reshape(N, 64, 64, 8).transpose(0, 3, 1, 2)
        a1 = np.maximum(0, z1)
        p1, pool1_cache = maxpool2x2_forward(a1)

        # Conv2 + ReLU + Pool2
        col2 = im2col(p1, 3, 1)
        z2 = (col2 @ self.params["W2"].T + self.params["b2"]).reshape(N, 32, 32, 16).transpose(0, 3, 1, 2)
        a2 = np.maximum(0, z2)
        p2, pool2_cache = maxpool2x2_forward(a2)

        # Dense1 + ReLU
        flat = p2.reshape(N, -1)
        z3 = flat @ self.params["W3"] + self.params["b3"]
        a3 = np.maximum(0, z3)

        # Dense2 (logits)
        logits = a3 @ self.params["W4"] + self.params["b4"]
        cache = (x.shape, col1, z1, p1, pool1_cache, col2, z2, p2, pool2_cache, flat, z3, a3)
        return logits, cache

    def backward(self, logits, y, cache):
        (x_shape, col1, z1, p1, pool1_cache, col2, z2, p2, pool2_cache, flat, z3, a3) = cache
        N = logits.shape[0]

        # Softmax + Cross-Entropy
        shifted = logits - logits.max(axis=1, keepdims=True)
        exp_scores = np.exp(shifted)
        probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
        loss = -np.log(probs[np.arange(N), y] + 1e-8).mean()

        dlogits = probs.copy()
        dlogits[np.arange(N), y] -= 1.0
        dlogits /= N

        grads = {}
        grads["W4"] = a3.T @ dlogits
        grads["b4"] = dlogits.sum(axis=0)
        da3 = dlogits @ self.params["W4"].T

        dz3 = da3 * (z3 > 0)
        grads["W3"] = flat.T @ dz3
        grads["b3"] = dz3.sum(axis=0)
        dp2 = (dz3 @ self.params["W3"].T).reshape(p2.shape)

        da2 = maxpool2x2_backward(dp2, pool2_cache)
        dz2 = da2 * (z2 > 0)
        dz2_col = dz2.transpose(0, 2, 3, 1).reshape(-1, 16)
        grads["W2"] = dz2_col.T @ col2
        grads["b2"] = dz2_col.sum(axis=0)
        dcol2 = dz2_col @ self.params["W2"]
        dp1 = col2im(dcol2, p1.shape, 3, 1)

        da1 = maxpool2x2_backward(dp1, pool1_cache)
        dz1 = da1 * (z1 > 0)
        dz1_col = dz1.transpose(0, 2, 3, 1).reshape(-1, 8)
        grads["W1"] = dz1_col.T @ col1
        grads["b1"] = dz1_col.sum(axis=0)

        return loss, grads

    def step_adam(self, grads, lr=LR, b1=0.9, b2=0.999, eps=1e-8):
        self.t += 1
        for k in self.params:
            self.m[k] = b1 * self.m[k] + (1 - b1) * grads[k]
            self.v[k] = b2 * self.v[k] + (1 - b2) * (grads[k] ** 2)
            m_hat = self.m[k] / (1 - b1 ** self.t)
            v_hat = self.v[k] / (1 - b2 ** self.t)
            self.params[k] -= lr * m_hat / (np.sqrt(v_hat) + eps)

    def predict(self, x):
        logits, _ = self.forward(x)
        return logits.argmax(axis=1)


def main():
    print(f"Loading dataset from {DATA_DIR}...")
    X, y, classes = load_dataset(DATA_DIR)
    print(f"Loaded {len(X)} images across {len(classes)} classes: {classes}")

    X_train, y_train, X_val, y_val = stratified_split(X, y)
    print(f"Train: {len(X_train)} | Val: {len(X_val)}")

    model = GestureCNN(num_classes=len(classes))
    rng = np.random.default_rng(SEED)
    best_val_acc = 0.0
    best_params = None

    t0 = time.time()
    for epoch in range(1, EPOCHS + 1):
        perm = rng.permutation(len(X_train))
        epoch_loss = 0.0
        batches = 0

        for i in range(0, len(X_train), BATCH_SIZE):
            idx = perm[i : i + BATCH_SIZE]
            xb, yb = X_train[idx], y_train[idx]
            logits, cache = model.forward(xb)
            loss, grads = model.backward(logits, yb, cache)
            model.step_adam(grads)
            epoch_loss += loss
            batches += 1

        train_acc = (model.predict(X_train) == y_train).mean()
        val_acc = (model.predict(X_val) == y_val).mean()
        if val_acc >= best_val_acc:
            best_val_acc = val_acc
            best_params = {k: v.copy() for k, v in model.params.items()}

        print(
            f"Epoch {epoch:02d}/{EPOCHS} | "
            f"Loss: {epoch_loss / batches:.4f} | "
            f"Train Acc: {train_acc * 100:.1f}% | "
            f"Val Acc: {val_acc * 100:.1f}%"
        )

    elapsed = time.time() - t0
    MODEL_OUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez(MODEL_OUT, **best_params)
    META_OUT.write_text(json.dumps({"classes": classes, "img_size": IMG_SIZE, "best_val_acc": float(best_val_acc)}, indent=2))
    print(f"\nTraining complete in {elapsed:.1f}s. Best Val Acc: {best_val_acc * 100:.1f}%")
    print(f"Saved model to {MODEL_OUT}")
    print(f"Saved metadata to {META_OUT}")


if __name__ == "__main__":
    main()

