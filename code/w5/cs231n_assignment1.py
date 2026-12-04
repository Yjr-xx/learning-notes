#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
CS231n assignment 1 · 四个分类器的实现与对比

覆盖：
    1. kNN（向量化距离矩阵）
    2. 多类 SVM（hinge loss，naive 与 vectorized 两种实现并做梯度检查）
    3. Softmax（交叉熵，同样两版实现）
    4. 两层神经网络（ReLU + softmax，手写反向传播 + SGD）

数据：CIFAR-10（10 类，32×32×3）

用法：
    python cs231n_assignment1.py --data-root <cifar-10-batches-py 所在目录>
    python cs231n_assignment1.py --data-root ... --train-size 5000 --test-size 500
"""

import argparse
import os
import pickle
import sys
import time

import numpy as np

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass


# ══════════════════════════════════════════════════════════
# 数据
# ══════════════════════════════════════════════════════════
def load_cifar_batch(path):
    with open(path, "rb") as f:
        d = pickle.load(f, encoding="latin1")
    X = d["data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1).astype(np.float32)
    y = np.array(d["labels"])
    return X, y


def load_cifar10(root):
    xs, ys = [], []
    for i in range(1, 6):
        X, y = load_cifar_batch(os.path.join(root, f"data_batch_{i}"))
        xs.append(X)
        ys.append(y)
    X_train = np.concatenate(xs)
    y_train = np.concatenate(ys)
    X_test, y_test = load_cifar_batch(os.path.join(root, "test_batch"))
    return X_train, y_train, X_test, y_test


# ══════════════════════════════════════════════════════════
# 1. kNN
# ══════════════════════════════════════════════════════════
class KNearestNeighbor:
    """L2 距离 + 多数投票。距离矩阵用 ||a-b||² = ||a||² + ||b||² - 2ab 向量化。"""

    def train(self, X, y):
        self.X_train = X
        self.y_train = y

    def predict(self, X, k=1, num_loops=0):
        if num_loops == 0:
            dists = self.compute_distances_no_loops(X)
        elif num_loops == 1:
            dists = self.compute_distances_one_loop(X)
        else:
            dists = self.compute_distances_two_loops(X)
        return self.predict_labels(dists, k=k)

    def compute_distances_two_loops(self, X):
        num_test, num_train = X.shape[0], self.X_train.shape[0]
        dists = np.zeros((num_test, num_train))
        for i in range(num_test):
            for j in range(num_train):
                dists[i, j] = np.sqrt(np.sum((X[i] - self.X_train[j]) ** 2))
        return dists

    def compute_distances_one_loop(self, X):
        num_test, num_train = X.shape[0], self.X_train.shape[0]
        dists = np.zeros((num_test, num_train))
        for i in range(num_test):
            dists[i, :] = np.sqrt(np.sum((self.X_train - X[i]) ** 2, axis=1))
        return dists

    def compute_distances_no_loops(self, X):
        x2 = np.sum(X ** 2, axis=1, keepdims=True)              # (N, 1)
        t2 = np.sum(self.X_train ** 2, axis=1, keepdims=True).T  # (1, M)
        cross = X @ self.X_train.T                               # (N, M)
        dists = np.sqrt(np.maximum(x2 + t2 - 2 * cross, 0))
        return dists

    def predict_labels(self, dists, k=1):
        num_test = dists.shape[0]
        y_pred = np.zeros(num_test, dtype=self.y_train.dtype)
        for i in range(num_test):
            closest = np.argsort(dists[i])[:k]
            labels = self.y_train[closest]
            y_pred[i] = np.bincount(labels).argmax()
        return y_pred


# ══════════════════════════════════════════════════════════
# 2. 多类 SVM
# ══════════════════════════════════════════════════════════
def svm_loss_naive(W, X, y, reg):
    """非向量化版本，用来对照梯度。"""
    dW = np.zeros_like(W)
    num_train = X.shape[0]
    loss = 0.0
    for i in range(num_train):
        scores = X[i] @ W
        correct = scores[y[i]]
        for j in range(W.shape[1]):
            if j == y[i]:
                continue
            margin = scores[j] - correct + 1.0
            if margin > 0:
                loss += margin
                dW[:, j] += X[i]
                dW[:, y[i]] -= X[i]
    loss /= num_train
    dW /= num_train
    loss += reg * np.sum(W * W)
    dW += 2 * reg * W
    return loss, dW


def svm_loss_vectorized(W, X, y, reg):
    """向量化版本：一次算出所有样本的 scores 与 margin。"""
    num_train = X.shape[0]
    scores = X @ W                                   # (N, C)
    correct = scores[np.arange(num_train), y][:, None]
    margins = np.maximum(0, scores - correct + 1.0)
    margins[np.arange(num_train), y] = 0             # 正确类不计入
    loss = np.sum(margins) / num_train + reg * np.sum(W * W)

    binary = (margins > 0).astype(np.float32)
    binary[np.arange(num_train), y] = -np.sum(binary, axis=1)
    dW = X.T @ binary / num_train + 2 * reg * W
    return loss, dW


# ══════════════════════════════════════════════════════════
# 3. Softmax
# ══════════════════════════════════════════════════════════
def softmax_loss_naive(W, X, y, reg):
    dW = np.zeros_like(W)
    num_train = X.shape[0]
    loss = 0.0
    for i in range(num_train):
        scores = X[i] @ W
        scores -= scores.max()                       # 数值稳定
        exp = np.exp(scores)
        probs = exp / np.sum(exp)
        loss += -np.log(probs[y[i]])
        probs[y[i]] -= 1.0
        dW += np.outer(X[i], probs)
    loss = loss / num_train + reg * np.sum(W * W)
    dW = dW / num_train + 2 * reg * W
    return loss, dW


def softmax_loss_vectorized(W, X, y, reg):
    num_train = X.shape[0]
    scores = X @ W
    scores -= scores.max(axis=1, keepdims=True)
    exp = np.exp(scores)
    probs = exp / np.sum(exp, axis=1, keepdims=True)
    loss = -np.sum(np.log(probs[np.arange(num_train), y])) / num_train + reg * np.sum(W * W)

    dscores = probs.copy()
    dscores[np.arange(num_train), y] -= 1.0
    dW = X.T @ dscores / num_train + 2 * reg * W
    return loss, dW


# ══════════════════════════════════════════════════════════
# 4. 两层神经网络
# ══════════════════════════════════════════════════════════
class TwoLayerNet:
    """Affine → ReLU → Affine → Softmax。手写反向传播。"""

    def __init__(self, input_dim, hidden_dim, num_classes, weight_scale=1e-3, seed=0):
        rng = np.random.default_rng(seed)
        self.params = {
            "W1": rng.normal(0, weight_scale, (input_dim, hidden_dim)),
            "b1": np.zeros(hidden_dim),
            "W2": rng.normal(0, weight_scale, (hidden_dim, num_classes)),
            "b2": np.zeros(num_classes),
        }

    def loss(self, X, y=None, reg=0.0):
        W1, b1 = self.params["W1"], self.params["b1"]
        W2, b2 = self.params["W2"], self.params["b2"]

        h_in = X @ W1 + b1
        h = np.maximum(0, h_in)                      # ReLU
        scores = h @ W2 + b2

        if y is None:
            return scores

        # softmax + 交叉熵
        scores -= scores.max(axis=1, keepdims=True)
        exp = np.exp(scores)
        probs = exp / np.sum(exp, axis=1, keepdims=True)
        N = X.shape[0]
        loss = -np.sum(np.log(probs[np.arange(N), y])) / N
        loss += reg * (np.sum(W1 * W1) + np.sum(W2 * W2))

        # 反向
        dscores = probs.copy()
        dscores[np.arange(N), y] -= 1.0
        dscores /= N
        grads = {}
        grads["W2"] = h.T @ dscores + 2 * reg * W2
        grads["b2"] = np.sum(dscores, axis=0)
        dh = dscores @ W2.T
        dh[h_in <= 0] = 0                             # ReLU 门控
        grads["W1"] = X.T @ dh + 2 * reg * W1
        grads["b1"] = np.sum(dh, axis=0)
        return loss, grads

    def train(self, X, y, X_val, y_val, epochs=10, batch_size=200,
              learning_rate=1e-3, reg=1e-4, verbose=False):
        num_train = X.shape[0]
        history = []
        for epoch in range(epochs):
            idx = np.random.permutation(num_train)
            for start in range(0, num_train, batch_size):
                batch = idx[start:start + batch_size]
                loss, grads = self.loss(X[batch], y[batch], reg=reg)
                for k in self.params:
                    self.params[k] -= learning_rate * grads[k]
            train_acc = np.mean(self.loss(X) .argmax(axis=1) == y)
            val_acc = np.mean(self.loss(X_val).argmax(axis=1) == y_val)
            history.append((epoch + 1, train_acc, val_acc))
            if verbose:
                print(f"  epoch {epoch + 1}: train {train_acc:.4f}  val {val_acc:.4f}")
        return history


# ══════════════════════════════════════════════════════════
# 主流程
# ══════════════════════════════════════════════════════════
def main():
    ap = argparse.ArgumentParser(description="CS231n assignment 1 四个分类器")
    ap.add_argument("--data-root", required=True, help="cifar-10-batches-py 目录")
    ap.add_argument("--train-size", type=int, default=5000)
    ap.add_argument("--test-size", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    np.random.seed(args.seed)
    print("=" * 64)
    X_train, y_train, X_test, y_test = load_cifar10(args.data_root)
    print(f"数据 {X_train.shape} / {X_test.shape}")

    # 取子集（CPU 友好）
    Xtr = X_train[:args.train_size].reshape(args.train_size, -1) / 255.0
    ytr = y_train[:args.train_size]
    Xte = X_test[:args.test_size].reshape(args.test_size, -1) / 255.0
    yte = y_test[:args.test_size]
    print(f"使用 {Xtr.shape[0]} 训练 / {Xte.shape[0]} 测试，展平后维度 {Xtr.shape[1]}")
    print("=" * 64)

    results = {}

    # ── 1. kNN ────────────────────────────────────────────
    print("\n① kNN")
    knn = KNearestNeighbor()
    knn.train(Xtr, ytr)
    t0 = time.time()
    dists = knn.compute_distances_no_loops(Xte)
    t_dist = time.time() - t0
    print(f"  距离矩阵 {dists.shape}，向量化耗时 {t_dist:.2f}s")
    for k in (1, 5, 10):
        t0 = time.time()
        pred = knn.predict_labels(dists, k=k)
        acc = np.mean(pred == yte)
        print(f"  k={k:2d}: 准确率 {acc:.4f}  ({time.time() - t0:.2f}s)")
        results[f"kNN k={k}"] = acc

    # 三种实现的耗时对比（小样本）
    small_n = min(50, Xte.shape[0])
    t0 = time.time(); knn.compute_distances_two_loops(Xte[:small_n]); t2 = time.time() - t0
    t0 = time.time(); knn.compute_distances_one_loop(Xte[:small_n]); t1 = time.time() - t0
    t0 = time.time(); knn.compute_distances_no_loops(Xte[:small_n]); t0v = time.time() - t0
    print(f"  距离计算耗时（{small_n} 个测试样本）：双层循环 {t2:.3f}s / 单层 {t1:.3f}s / 无循环 {t0v:.3f}s")

    # ── 2. SVM ────────────────────────────────────────────
    print("\n② 多类 SVM")
    W = np.random.randn(Xtr.shape[1], 10) * 0.0001
    loss_n, grad_n = svm_loss_naive(W, Xtr[:200], ytr[:200], 0.1)
    loss_v, grad_v = svm_loss_vectorized(W, Xtr[:200], ytr[:200], 0.1)
    print(f"  naive loss {loss_n:.6f}  vectorized loss {loss_v:.6f}  差 {abs(loss_n - loss_v):.2e}")
    print(f"  梯度最大差异 {np.max(np.abs(grad_n - grad_v)):.2e}")

    # ── 3. Softmax ────────────────────────────────────────
    print("\n③ Softmax")
    loss_n, grad_n = softmax_loss_naive(W, Xtr[:200], ytr[:200], 0.1)
    loss_v, grad_v = softmax_loss_vectorized(W, Xtr[:200], ytr[:200], 0.1)
    print(f"  naive loss {loss_n:.6f}  vectorized loss {loss_v:.6f}  差 {abs(loss_n - loss_v):.2e}")
    print(f"  梯度最大差异 {np.max(np.abs(grad_n - grad_v)):.2e}")

    # 小规模训练看两者收敛差异
    for name, loss_fn in (("SVM", svm_loss_vectorized), ("Softmax", softmax_loss_vectorized)):
        Wt = np.random.randn(Xtr.shape[1], 10) * 0.001
        lr, reg, epochs = 1e-3, 1e-2, 30
        bs = 200
        for _ in range(epochs):
            idx = np.random.permutation(Xtr.shape[0])
            for s in range(0, Xtr.shape[0], bs):
                b = idx[s:s + bs]
                _, g = loss_fn(Wt, Xtr[b], ytr[b], reg)
                Wt -= lr * g
        acc = np.mean((Xte @ Wt).argmax(axis=1) == yte)
        print(f"  {name} 训练 {epochs} epoch 后测试准确率 {acc:.4f}")
        results[f"{name}（线性）"] = acc

    # ── 4. 两层网络 ───────────────────────────────────────
    print("\n④ 两层神经网络")
    split = int(Xtr.shape[0] * 0.9)
    net = TwoLayerNet(Xtr.shape[1], 128, 10, weight_scale=1e-2, seed=args.seed)
    t0 = time.time()
    history = net.train(Xtr[:split], ytr[:split], Xtr[split:], ytr[split:],
                        epochs=120, batch_size=200, learning_rate=2e-3, reg=1e-4)
    t_train = time.time() - t0
    for ep, tr, va in history:
        print(f"  epoch {ep:2d}: train {tr:.4f}  val {va:.4f}")
    nn_acc = np.mean(net.loss(Xte).argmax(axis=1) == yte)
    print(f"  训练耗时 {t_train:.2f}s，测试准确率 {nn_acc:.4f}")
    results["两层网络 (128 隐层)"] = nn_acc

    # ── 汇总 ──────────────────────────────────────────────
    print("\n" + "=" * 64)
    print("汇总")
    print("=" * 64)
    for k, v in results.items():
        print(f"  {k:<24} {v:.4f}")
    print("=" * 64)


if __name__ == "__main__":
    main()
