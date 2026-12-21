# 学习笔记 · 遥感场景图生成方向

三峡大学 · 王文彬老师课题组（学习阶段）

## 这里放什么

- 每周学习笔记
- 命令备忘与踩坑记录
- 公开论文的阅读笔记

## 不放什么（安全红线）

- 组会 PPT 原文、老师未发表论文的细节、师兄的内部工作进展
- 服务器地址、账号、密码、API key
- 受限数据集的原始数据

## 目录

```
notes/        每周笔记（W1-W24）
```

## 笔记索引

| 文件 | 内容 |
|---|---|
| `notes/w1-环境与git.md` | Python 环境（venv 是什么）、tensor 是什么、git 四步、安全铁律 |
| `notes/w1-python补课.md` | 六项基础语法的真实进度（1 项已过 / 1 项半会 / 3 项未开始）+ 三个坑 |
| `notes/w1-linux命令速查.md` | ssh/scp/rsync、ps/top/df -h、tmux、tail -f、nvidia-smi（未实操的三项已标注） |
| `notes/w1-sarnet-reading.md` | SARNet 200 字理解笔记 + 四条自检|
| `notes/w2-python六项收尾.md` | Python 六项语法补完：三个必记点、两个编码坑、自测四问 |
| `notes/w2-cifar10训练循环.md` | **手写训练循环四步原理**（前向/损失/反向/更新）+ 实测 53.10% + 四个坑 |
| `notes/w2-l20五项补做.md` | L20 服务器五项实操：建目录/传代码/建环境/tmux/断线重连，含实机环境差异 |
| `notes/w3-star精读.md` | STAR 精读：数据集八个数、MR/mMR/HMR 指标口径、CAC 三级、消融关键数、OBB 对比 |
| `notes/w3-faster-rcnn对比.md` | 单阶段 vs 两阶段六项自述、Faster R-CNN 五步、四个必须懂的词、失败案例三条、遥感 OBB 差异 |
| `notes/w4-transformer数据流图.md` | Transformer block 全流程：每步张量形状、除 √d_k / 位置编码 / 多头 / 残差各自解决什么、ViT 怎么接 |
| `notes/w4-imp引言笔记.md` | IMP 引言：SGG 输出的三元组、同一对目标不同关系、场景图与消息传递 |
| `notes/w5-cs231n-assignment1.md` | CS231n assignment 1：四个分类器实测对比（kNN/SVM/Softmax/两层网络）、调参曲线、向量化耗时、梯度校验 |
| `notes/w5-dota数据集.md` | DOTA：2806 图 / 15 类 / 188282 实例、8 自由度四边形标注、与 STAR 的任务层级差别 |
| `notes/w6-llm-api工程化.md` | LLM API 工程化：七条清单逐条落点、429 退避实测、temperature 0 与 1 的输出差异、token 与成本口径 |
| `notes/w6-cs231n全量50000.md` | 全量 50,000 张对照：两层网络 36.6%→41.2%、线性 SVM 只涨 0.1 个百分点、耗时涨 33% |
| `notes/w7-star数据与环境.md` | W7：组内 STAR 包实测（142 GB / 1,273 张 / 权重 13.4 GB）、Prompt 工程三版对照（v1 合规 0/20 → v2 20/20）、STAR 环境跑通（264 张测试图，0.81 s/img） |

## 代码

| 路径 | 内容 |
|---|---|
| `code/w2/train_cifar10.py` | CIFAR-10 手写训练循环（不依赖训练框架），实测验证准确率 53.10% |
| `code/w2/练习.py` | Python 六项语法练习，六关全通过 |
| `code/w2/原始成绩.csv` | 上面练习的输入（6 行成绩） |
| `code/w2/scores.csv` | 上面练习的产出（读 CSV → 排序 → 加等级列 → 写 CSV） |
| `code/w2/loss.csv` | CIFAR-10 三轮训练的 loss / 准确率记录 |
| `code/w2/loss_curve.txt` | 终端 ASCII loss 曲线（不依赖 matplotlib） |
| `code/w2/detect.py` | YOLO 目标检测脚本（W3 使用） |
| `code/w4/self_attention.py` | 手写 self-attention（纯 numpy，不依赖框架）：softmax、缩放点积、单头/多头、位置编码、causal mask，附断言校验 |
| `code/w5/cs231n_assignment1.py` | CS231n assignment 1：kNN（三种距离实现）、SVM、Softmax、两层神经网络，含梯度校验与准确率对比 |
| `code/w7/prompt_eval.py` | W7 Prompt 工程：20 条摘要 × 3 版 prompt，算 JSON 合规率 / 字段齐全率 / token 与成本 |
| `notes/w1_practice.py` | 第一个跑通的脚本：认识 tensor 的 shape/dtype/device |

