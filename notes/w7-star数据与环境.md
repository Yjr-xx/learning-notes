# W7 · STAR 数据实测与环境起步

> 对应周报「计划 2」。这周第一次在 L20 上真动手：先看组里的数据到底有多少，再拷过来，同时开始装环境。

## 一、组内两份 STAR 包：实测数字

| 项 | 实测 | 怎么测的 |
|---|---|---|
| `/data/hsf/data/benchmark` | **142 GB** | `du -sh` |
| `/data/cyh/benchmark` | **142 GB** | `du -sh` |
| `STAR_img` | **120 GB / 1,273 张** | `du -sh` + `ls \| wc -l`（1,273 与官方 DATASET.md 一致） |
| 三份权重 | 4.0 + 4.7 + 4.7 = **13.4 GB** | `OBB_swin_L_OBD.pth` / `LOBB_RPCM_PredCls.pth` / `LOBB_RPCM_SGDet.pth` |
| glove | 4.8 GB（另有 glove.zip 3.4 GB） | `du -sh` |
| 标注 / 属性 JSON | 65–297 MB 不等 | `object.json` `relationship.json` `attributes.json` `STAR_*_v1.json` |

结论：**数据不用再从官网下**。组内两份包内容完整，拷到 `/data2/yjr/STAR_SGG` 即可（rsync，已到位 137 GB / 142 GB）。

## 二、环境：先摸清底牌再装

在 L20 上查到的实机情况：

| 项 | 实测 | 对安装的影响 |
|---|---|---|
| GPU | 3 × NVIDIA L20 46068 MiB | 够用 |
| 系统 python | 3.10.12 | 不符合官方要求的 3.8 |
| conda | `/opt/anaconda3/bin/conda` 可用 | 建了 `/home/yjr/envs/star`（Python **3.8.20**） |
| gcc | 11.4.0 | 比官方那个年代的 7/8 新，可能对老 CUDA 代码不友好 |
| nvcc | 只有 **CUDA 12.2 / 12.4**，**没有 11.0** | 这是本周发现的真卡点：`torch 1.7.1+cu110` 的扩展（apex、mmcv-full）要匹配 11.0 的 nvcc |

进行中的动作：`pip install torch==1.7.1+cu110 torchvision==0.8.2+cu110`（wheel 1.16 GB，下载中）。

下周准备：用 conda 装 `cuda-nvcc` 11 或从 conda-forge 拿 toolkit 绕开 nvcc 版本问题；若仍不行，记下卡点和已尝试的办法。

## 三、时间与顺序上的经验

1. **先 `du -sh` 再拷**——142 GB 用 rsync 拷了十几分钟，先看空间（`/data2` 5.5 T 剩余）能避免中途失败。
2. **先查 nvcc 再装 torch**——这周的教训是：先装 torch 后才发现系统只有 CUDA 12.x，等于多绕一步。下次装任何要编译的库之前，先把 `nvcc --version` / `gcc --version` / `python -V` 三行贴出来。
3. **用 conda 隔离**：不碰已有 `~/venv/sgg`（Python 3.12 + torch 2.5.1，W3 建的），新建一个 py3.8 环境放 STAR 的老依赖。

## 四、未完成

- Prompt 工程：20 条摘要集与三版 prompt 已备好（arXiv 检索取前 20 条），但项目目录里的 DeepSeek 密钥返回 401、另一处配置缺 `base_url`，真实调用没跑成——下周补。
- STAR 环境：torch 还在下载，mmcv/mmdet/mmrotate/apex 都没装。
- 检测分支第一张图：还没跑。
