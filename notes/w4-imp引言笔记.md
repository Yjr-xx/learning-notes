# IMP 引言笔记 · SGG 输出的三元组

论文：*Scene Graph Generation by Iterative Message Passing*
Danfei Xu, Yuke Zhu, Christopher B. Choy, Li Fei-Fei（Stanford）｜CVPR 2017｜arXiv:1701.02426

## 三句话

**一、SGG 的输出是三元组 `<subject, predicate, object>`。** 主体和客体各是一个带类别标签的边界框，predicate 是连接这两个框的有向边上的关系标签。原文的定义是：object instance 由 bounding box 加类别标签刻画，relationship 由两个框之间的有向边加关系谓词刻画。

**二、三元组的区别全在 predicate 上。** 同一对目标、同样的两个框，关系不同就是两条不同的三元组：`<man, feeding, horse>`（人喂马）和 `<man, standing by, horse>`（人站在马旁边）里，人和马的位置几乎一样，唯一差别是中间那个关系词。这正是论文开头强调的——一个完美的检测器也分不出这两张图，因为检测器只认物体，不看关系。

**三、三元组连起来组成场景图：节点是物体实例，边是关系。** 节点上带类别，边上带关系谓词，属性也挂在节点上。论文的做法是把这张图当成序列，用 RNN 在节点与边之间反复传递消息（message passing），用整体上下文修正那些只看局部会判错的关系。

## 文中的例子（Fig. 1）

| 三元组 | 含义 |
|---|---|
| `<man, feeding, horse>` | 人喂马 |
| `<man, wearing, glasses>` | 人戴眼镜 |
| `<man, holding, bucket>` | 人拿着桶 |
| `<horse, eat from, bucket>` | 马从桶里吃 |

## 与后续工作的关系

IMP 是 SGG 这条线上较早的端到端做法。它确立了「场景图 = 物体节点 + 关系边」这个表示，也提出了「局部预测不够、需要上下文联合推理」这个核心问题——后面的 MotifNet、VCTree、GPS-Net 都在换更适合传消息的结构（LSTM → 树 → 图），但问题设定是从这篇开始的。

## 与 STAR 的对照

IMP 处理自然图像：一张图几十个物体，框是水平框。

STAR 处理大幅面卫星影像：单图最多 6,800 个物体，候选对 4,000 万，框是旋转框。IMP 那套「把所有物体两两配对再传消息」的做法在这个量级上行不通，所以 STAR 才需要先做配对剪枝（PPG）。两者的任务定义一样，规模差三个数量级。

---

*W4 笔记 · 读 IMP 引言*
