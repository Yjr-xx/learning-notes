#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
手写 self-attention（纯 numpy）

不依赖任何深度学习框架，实现：
    1. 数值稳定的 softmax
    2. 缩放点积注意力  Attention(Q,K,V) = softmax(QK^T / sqrt(d_k)) V
    3. 单头自注意力（含 QKV 线性投影）
    4. 多头自注意力（切分 → 各自算 → 拼回 → 再投影）
    5. 正弦位置编码
    6. causal mask（解码器用，位置 t 只能看到 ≤ t）

运行：
    python self_attention.py

会打印各步的张量形状与一个可复核的注意力权重矩阵，并在末尾做断言校验。
"""

import sys

import numpy as np

# Windows 控制台默认 GBK，打印 ✅ 会抛 UnicodeEncodeError
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass


def softmax(x, axis=-1):
    """数值稳定版 softmax：先减去该轴最大值，避免 exp 溢出。"""
    shifted = x - np.max(x, axis=axis, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=axis, keepdims=True)


def scaled_dot_product_attention(Q, K, V, mask=None):
    """缩放点积注意力。

    Q, K, V 形状均为 (B, T, d_k)。
    mask 为布尔数组，True 表示可见，False 表示屏蔽（置为 -1e9）。
    返回 (输出, 注意力权重)，形状 (B, T, d_k) 与 (B, T, T)。
    """
    d_k = Q.shape[-1]
    scores = Q @ K.swapaxes(-1, -2) / np.sqrt(d_k)      # (B, ..., T, T)
    if mask is not None:
        scores = np.where(mask, scores, -1e9)
    weights = softmax(scores, axis=-1)
    return weights @ V, weights


def sinusoidal_position_encoding(seq_len, d_model):
    """正弦位置编码，返回 (seq_len, d_model)。

    偶数维用 sin(pos / 10000^(2i/d_model))，奇数维用 cos(同参数)。
    不同频率让每个位置在所有维度上得到唯一的"指纹"。
    """
    positions = np.arange(seq_len)[:, None]                       # (T, 1)
    dims = np.arange(0, d_model, 2)                               # (d/2,)
    angle_rates = 1.0 / np.power(10000.0, dims / d_model)
    angles = positions * angle_rates                              # (T, d/2)

    pe = np.zeros((seq_len, d_model))
    pe[:, 0::2] = np.sin(angles)
    pe[:, 1::2] = np.cos(angles)
    return pe


class SelfAttention:
    """单头自注意力：输入 (B, T, d_model)，输出 (B, T, d_model)。"""

    def __init__(self, d_model, d_k=None, seed=0):
        self.d_model = d_model
        self.d_k = d_k or d_model
        rng = np.random.default_rng(seed)
        # 三个投影矩阵分别生成 Q / K / V；缩放 0.1 让初始数值不至于太大
        self.W_q = rng.normal(0, 0.1, (d_model, self.d_k))
        self.W_k = rng.normal(0, 0.1, (d_model, self.d_k))
        self.W_v = rng.normal(0, 0.1, (d_model, self.d_k))
        self.W_o = rng.normal(0, 0.1, (self.d_k, d_model))

    def forward(self, x, mask=None):
        Q = x @ self.W_q
        K = x @ self.W_k
        V = x @ self.W_v
        context, weights = scaled_dot_product_attention(Q, K, V, mask)
        return context @ self.W_o, weights


class MultiHeadAttention:
    """多头自注意力：把 d_model 切成 h 份并行计算，再拼接投影回 d_model。"""

    def __init__(self, d_model, num_heads, seed=0):
        assert d_model % num_heads == 0, "d_model 必须能被 num_heads 整除"
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        rng = np.random.default_rng(seed)
        # 一次性生成 d_model × d_model 的投影，随后按头切开
        self.W_q = rng.normal(0, 0.1, (d_model, d_model))
        self.W_k = rng.normal(0, 0.1, (d_model, d_model))
        self.W_v = rng.normal(0, 0.1, (d_model, d_model))
        self.W_o = rng.normal(0, 0.1, (d_model, d_model))

    def forward(self, x, mask=None):
        B, T, _ = x.shape
        h, d_k = self.num_heads, self.d_k

        # (B, T, d_model) → (B, T, h, d_k) → (B, h, T, d_k)
        def split_proj(x, W):
            proj = x @ W
            return proj.reshape(B, T, h, d_k).transpose(0, 2, 1, 3)

        Q = split_proj(x, self.W_q)
        K = split_proj(x, self.W_k)
        V = split_proj(x, self.W_v)

        context, weights = scaled_dot_product_attention(Q, K, V, mask)

        # (B, h, T, d_k) → (B, T, h, d_k) → (B, T, d_model)
        merged = context.transpose(0, 2, 1, 3).reshape(B, T, self.d_model)
        return merged @ self.W_o, weights


def causal_mask(seq_len):
    """下三角为 True：位置 i 只能看到 j ≤ i。"""
    return np.tril(np.ones((seq_len, seq_len), dtype=bool))[None, :, :]


def main():
    np.set_printoptions(precision=4, suppress=True)
    B, T, d_model, heads = 2, 5, 16, 4

    rng = np.random.default_rng(42)
    x = rng.normal(0, 1, (B, T, d_model))
    print(f"输入 x            : {x.shape}")

    # ── 位置编码 ──────────────────────────────────────────────
    pe = sinusoidal_position_encoding(T, d_model)
    print(f"位置编码 PE       : {pe.shape}")
    print(f"  PE[0, :4] = {pe[0, :4]}")
    print(f"  PE[1, :4] = {pe[1, :4]}")
    x_pe = x + pe[None, :, :]
    print(f"加入位置编码后    : {x_pe.shape}")

    # ── 单头 ──────────────────────────────────────────────────
    single = SelfAttention(d_model, seed=1)
    out_single, w_single = single.forward(x_pe)
    print(f"\n单头输出          : {out_single.shape}")
    print(f"单头注意力权重    : {w_single.shape}（每行和为 1）")
    print(f"  第 0 个样本第 0 行: {w_single[0, 0]}")
    print(f"  行和 = {w_single[0].sum(axis=-1)}")

    # ── 多头 ──────────────────────────────────────────────────
    multi = MultiHeadAttention(d_model, heads, seed=2)
    out_multi, w_multi = multi.forward(x_pe)
    print(f"\n多头输出 (h={heads})  : {out_multi.shape}")
    print(f"多头注意力权重    : {w_multi.shape}（B, h, T, T）")
    print(f"  第 0 个头第 0 行: {w_multi[0, 0, 0]}")

    # ── causal mask ───────────────────────────────────────────
    mask = causal_mask(T)
    out_causal, w_causal = multi.forward(x_pe, mask=mask)
    print(f"\n加 causal mask 后 : {out_causal.shape}")
    print(f"  第 0 行（只能看自己）: {w_causal[0, 0, 0]}")
    print(f"  第 2 行（可看 0,1,2）: {w_causal[0, 0, 2]}")

    # ── 断言校验 ──────────────────────────────────────────────
    assert out_single.shape == (B, T, d_model)
    assert out_multi.shape == (B, T, d_model)
    assert np.allclose(w_single.sum(axis=-1), 1.0), "注意力权重每行必须和为 1"
    assert np.allclose(w_multi.sum(axis=-1), 1.0)

    # causal：位置 t 之后的权重必须为 0
    upper = np.triu(np.ones((T, T), dtype=bool), k=1)
    assert np.allclose(w_causal[..., upper], 0.0), "causal mask 未生效"

    # 数值稳定性：输入量级放大后 softmax 不应溢出
    big = np.array([[1000.0, 1001.0, 999.0]])
    s = softmax(big)
    assert np.isfinite(s).all() and np.isclose(s.sum(), 1.0)

    # 多头在 h=1 时，若权重一致，应与单头等价
    single_h1 = MultiHeadAttention(d_model, 1, seed=3)
    single_ref = SelfAttention(d_model, seed=3)
    single_h1.W_q, single_h1.W_k, single_h1.W_v, single_h1.W_o = (
        single_ref.W_q, single_ref.W_k, single_ref.W_v, single_ref.W_o)
    o1, _ = single_h1.forward(x)
    o2, _ = single_ref.forward(x)
    assert np.allclose(o1, o2, atol=1e-10), "h=1 时应与单头一致"

    print("\n✅ 全部断言通过")


if __name__ == "__main__":
    main()
