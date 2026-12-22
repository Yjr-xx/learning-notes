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

结论：**数据不用再从官网下，也不必拷**。组内两份包内容完整，用软链接指向即可：`ln -s /data/hsf/data/benchmark /data2/yjr/STAR_SGG`。2026-12-22 按老师反馈改：自己 rsync 拷的 142 GB 已删，软链只读、不改源数据（`/data2` 占用从 143 GB 降到 1.3 GB）。

## 二、环境：先摸清底牌再装

在 L20 上查到的实机情况：

| 项 | 实测 | 对安装的影响 |
|---|---|---|
| GPU | 3 × NVIDIA L20 46068 MiB | 够用 |
| 系统 python | 3.10.12 | 不符合官方要求的 3.8 |
| conda | `/opt/anaconda3/bin/conda` 可用 | 建了 `/home/yjr/envs/star`（Python **3.8.20**） |
| gcc | 11.4.0 | 比官方那个年代的 7/8 新，可能对老 CUDA 代码不友好 |
| nvcc | 只有 **CUDA 12.2 / 12.4**，**没有 11.0** | 这是本周发现的真卡点：`torch 1.7.1+cu110` 的扩展（apex、mmcv-full）要匹配 11.0 的 nvcc |

已装好：`torch 1.7.1+cu110`（`import torch` 实测 1.7.1+cu110），下一个要攻克的是编译依赖。

下周准备：用 conda 装 `cuda-nvcc` 11 或从 conda-forge 拿 toolkit 绕开 nvcc 版本问题；若仍不行，记下卡点和已尝试的办法。

## 三、时间与顺序上的经验

1. **先查组里有没有，别急着拷**——已有的数据集用 `ln -s` 软链接指向（老师 12-22 的提醒），rsync 142 GB 既费时间又占空间；确实要下载之前再先用 `du -sh` 看空间。
2. **先查 nvcc 再装 torch**——这周的教训是：先装 torch 后才发现系统只有 CUDA 12.x，等于多绕一步。下次装任何要编译的库之前，先把 `nvcc --version` / `gcc --version` / `python -V` 三行贴出来。
3. **用 conda 隔离**：不碰已有 `~/venv/sgg`（Python 3.12 + torch 2.5.1，W3 建的），新建一个 py3.8 环境放 STAR 的老依赖。

## 四、Prompt 工程（已完成）

同一批 20 条摘要（arXiv 检索「scene graph generation」前 20 条）× 3 版 prompt，共 60 次真实调用（temperature 固定 0）：

| 版本 | 可解析为 JSON | 四字段齐全 | 平均 token/次 | 约美元/次 |
|---|---|---|---|---|
| v1 只给任务描述 | 0/20 | 0/20 | 454.6 | 0.00031 |
| v2 加 system 字段约束 | 20/20 | 20/20 | 298.4 | 0.00012 |
| v3 = v2 + few-shot | 20/20 | 20/20 | 367.9 | 0.00014 |

结论：合规率从 0 到 1 靠的是 system 里那一句字段约束，顺带 token 还省 34%；few-shot 没有增益，反而多 23% token。v1 会自己发明「研究目标/研究问题」这种 Markdown 表头。

## 五、STAR 环境（已跑通）

编译链按顺序解的几处坑：`Unknown CUDA arch (8.9)` → 设 `TORCH_CUDA_ARCH_LIST=8.0`；缺 `cuda_runtime.h` / `thrust/complex.h` / `cusparse.h` → conda 装 `cuda-cudart-dev`、`cuda-thrust`、`cuda-libraries-dev`；gcc 11 与 nvcc 11.4 不兼容（`__malloc__` 报错）→ conda 装 gcc 9.5 建软链；`apex` 目录是空 submodule → 写最小桩（`float_function` 透传、`initialize` 返回二元组）；mmrotate 的 mmcv 版本上限 1.6.0 → 改 1.8.0；numpy 1.24.4 → 降回 1.23.5；`roted_RS` 只有 `.pyc` → 复制到同级可直接导入；`GLOVE_DIR` 要指向 `/data2/yjr/STAR_SGG/glove`。

跑通命令（L20 上）：

```bash
PYTHONPATH=/home/yjr/code/SGG-ToolKit \
python tools/relation_train_net.py \
  --config-file configs/e2e_relation_X_101_32_8_FPN_1x_trans_base.yaml \
  --mm_config configs/RSOBB/STAR_obb_predcls_sgcls.py \
  --mm_weight /data2/yjr/STAR_SGG/OBB_swin_L_OBD.pth \
  Only_test True test_outpath /home/yjr/star_test_out \
  GLOVE_DIR /data2/yjr/STAR_SGG/glove
```

结果：264 张测试图，总 4 分 19 秒（0.81 s/img），输出 `/home/yjr/star_test_out/eval_results.pytorch`（3.3 GB）与 `visual_info.json`（第一张 `0004.png` 给出 269 个目标框）。

## 六、教训（2026-12-22，老师周报后反馈）

原话：已有的数据集不用拷贝，太占地方了，可以修改代码路径直接读别人的数据，或者用 `ln -s` 软链接到自己路径下，只是不能改（也不需要改）数据。

做法：`rm -rf /data2/yjr/STAR_SGG`（删 142 GB 拷贝）→ `ln -s /data/hsf/data/benchmark /data2/yjr/STAR_SGG`；`paths_catalog.py` 的 `DATA_DIR` 不用改（软链透明）；经软链可读 1,273 张图、h5 存在、写权限 False（只读）。

下次规则：**先 `ls /data` 看有没有 → 有就 `ln -s`，不 rsync**。
