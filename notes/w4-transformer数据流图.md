# Transformer Block 数据流图

记法：B = batch，T = 序列长度，d_model = 隐藏维，h = 头数，d_k = d_model / h。

## 整体流程

```
token ids (B, T)
    │
    ▼  查表
embedding (B, T, d_model)
    │
    + 位置编码 PE (T, d_model)
    │
    ▼
┌───────────────── Transformer Block × N ─────────────────┐
│                                                          │
│   x (B,T,d_model)                                        │
│    │                                                     │
│    ├──► LayerNorm ──► Multi-Head Self-Attention ──┐      │
│    │                        │                     │      │
│    │                   attn_out (B,T,d_model)     │      │
│    │                                              │      │
│    └──────────── + 残差 ◄─────────────────────────┘      │
│                     │                                    │
│                     ▼ x1                                 │
│    ├──► LayerNorm ──► FFN (Linear→GELU→Linear) ──┐       │
│    │                    中间维 4·d_model          │      │
│    └──────────── + 残差 ◄─────────────────────────┘      │
│                     │                                    │
└─────────────────────┼────────────────────────────────────┘
                      ▼
              x_out (B, T, d_model)
                      │
          ┌───────────┴───────────┐
          ▼                       ▼
   取 [CLS] 位置做分类      逐位置映射用于序列标注
```

## 每一步的张量形状

| 步骤 | 张量 | 形状 | 说明 |
|---|---|---|---|
| 1. 输入 | token ids | (B, T) | 整数索引，不是向量 |
| 2. 嵌入 | x | (B, T, d_model) | 查表，每 token 一个向量 |
| 3. 位置编码 | PE | (T, d_model) | 与 x 相加，广播到 batch 维 |
| 4. QKV 投影 | Q, K, V | 各 (B, T, d_model) | 三个独立的线性层 |
| 5. 切多头 | Q | (B, h, T, d_k) | d_k = d_model / h |
| 6. 打分 | scores | (B, h, T, T) | QKᵀ / √d_k |
| 7. 归一化 | A | (B, h, T, T) | 沿最后一维 softmax，每行和 = 1 |
| 8. 加权求和 | context | (B, h, T, d_k) | A · V |
| 9. 合并多头 | merged | (B, T, d_model) | 转置回 (B,T,h,d_k) 再拼 |
| 10. 输出投影 | attn_out | (B, T, d_model) | 乘 W_o |
| 11. 残差 | x1 | (B, T, d_model) | x + attn_out |
| 12. FFN | ffn_out | (B, T, d_model) | 中间维放大到 4·d_model 再压回 |

## 对应到手写代码

| 步骤 | 代码位置 |
|---|---|
| softmax | `softmax()`，先减最大值再取 exp |
| 缩放点积 | `scaled_dot_product_attention()`，`Q @ K.swapaxes(-1,-2) / sqrt(d_k)` |
| 单头 | `SelfAttention.forward()`，QKV 三个投影 + 输出投影 |
| 多头 | `MultiHeadAttention.forward()`，reshape→transpose→算→拼回 |
| 位置编码 | `sinusoidal_position_encoding()`，偶数维 sin、奇数维 cos |
| causal mask | `causal_mask()`，下三角为 True，其余置 -1e9 |

## 几个关键点

**为什么要除以 √d_k**
Q 和 K 的每个分量独立、均值 0 方差 1 时，点积的方差约为 d_k。d_k 越大点积数值越大，softmax 会被推到极端（几乎 one-hot），梯度接近 0。除以 √d_k 把方差拉回 1。

**位置编码为什么不能省**
self-attention 对输入顺序是置换不变的：把 token 打乱，输出只是跟着打乱，模型本身感知不到"谁在前面"。位置编码给每个位置一个唯一的向量指纹，才能区分顺序。实测 `PE[0,:4] = [0, 1, 0, 1]`、`PE[1,:4] = [0.8415, 0.5403, 0.311, 0.9504]`，不同位置取值不同。

**多头的意义**
单头只能学一种"关注模式"。切成 h 个头后，每个头在自己的 d_k 子空间里独立算注意力，可以分别关注不同位置关系（近邻、远距离、语法依赖等），最后拼接再投影。计算量与单头大模型相当，但表达能力强于单头。

**残差和 LayerNorm 的作用**
残差让梯度有一条直通路径，深层网络才训得动；LayerNorm 在每个 token 的特征维上做归一化，稳定数值。两者顺序（Pre-LN 还是 Post-LN）会影响训练稳定性，本图用的是 Pre-LN。

**causal mask**
解码器不能看到未来 token。把上三角位置置为 -1e9 再 softmax，这些位置的权重就是 0。实测 T=5 时第 0 行权重 `[1,0,0,0,0]`，第 2 行 `[0.2713 0.3218 0.4069 0 0]`——只在前三个位置有分配。

## ViT 怎么接进来

图像先切成固定大小的 patch（如 16×16），每个 patch 展平后当成一个 token，过线性层映射到 d_model，再加位置编码，之后就走上面的流程。区别只在于"token 从哪来"：NLP 是词表查表，ViT 是 patch 卷积。

---

*W4 笔记 · self-attention 手写实现配套*
