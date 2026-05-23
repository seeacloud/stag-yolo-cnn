# 屏下 STag 识别与追踪技术路线图

## 1. 项目目标

在类似 Reactable 的屏下摄像头结构中，实现对已知 STag 集合的高可靠识别和持续运动追踪。

实际光路：

```text
摄像头 + 850nm 滤镜
--- 液晶显示面板
--- marker / STag
```

约束条件：

- marker 会在摄像头视野内移动。
- marker 永远不会相互重叠；如果检测到重叠，应视为检测或追踪错误。
- marker 在摄像头里的像素尺寸不会无限小，最小按 `100 x 100 px` 处理。
- marker 尺寸范围可以手动定义，用于过滤不合理候选。
- 图像低对比、模糊、失焦、受 LCD 纹理和背光影响。
- 必须识别的是已知 STag 集合，生成规则已知。
- 系统不能是黑箱，必须实时显示每个处理阶段。
- 每个阶段参数要可见、可调，并实时影响输出。
- 目标计算机性能较强：多核 CPU、64 GB 内存、RTX 4060。

核心目标：

- 高识别率。
- 高 FPS。
- 不轻易跟丢移动 marker。
- 每一步可解释、可观察、可调参。

## 2. 总体技术路线

采用混合视觉系统：

```text
传统视觉增强
+ reacTIVision / CCV 风格局部阈值
+ 同帧多参数萃取 / Frame-level Parameter Bank
+ YOLO ROI 检测
+ CNN 已知 ID 分类
+ 模板 / 拓扑匹配
+ 光流 / Kalman 持续追踪
+ 多帧时序融合
```

旧技术和新技术分工：

| 模块 | 作用 |
|---|---|
| CCV / reacTIVision 风格阈值 | 从低对比图中拉出 marker 拓扑结构 |
| 同帧多参数萃取 | 用多套参数处理同一帧，萃取不同成像条件下的 marker |
| YOLO | 找 marker 区域，过滤复杂背景 |
| CNN | 从模糊 ROI 中分类已知 STag ID |
| 模板匹配 | 利用已知 STag 集合进行可解释 top-k 比对 |
| 光流 | 帧间连续跟踪 marker 运动 |
| Kalman | 预测、平滑、短暂丢失续航 |
| 时序投票 | 防止单帧误识别导致 ID 跳变 |

关键原则：

```text
YOLO = where
CNN / template = who
optical flow + Kalman = keep it
```

几何先验：

```text
no overlap
minimum marker size >= 100 x 100 px
manual min/max marker size gates
```

这些先验应作为检测、候选过滤和 track association 的硬约束，减少误检和错误 track。

## 2.1 同帧多参数萃取

同一帧里可能同时存在多个 STag，但每个 STag 的亮度、对比度、模糊程度、角度和局部 LCD 干扰都不同。一套全局参数可能只适合其中一部分 marker，甚至会削弱其他 marker 的特征。

因此传统视觉候选生成阶段不应只运行一套参数，而应对同一帧运行一组参数 preset：

```text
Frame F
-> Preset A -> candidates_A
-> Preset B -> candidates_B
-> Preset C -> candidates_C
-> Preset D -> candidates_D
-> Candidate Merger -> merged candidates
```

这个机制可以理解为“同帧多参数萃取”：每套参数像一张滤纸，从复杂画面中萃取出不同条件下更容易显现的 marker。

每个 candidate 必须记录：

- frame id。
- preset id。
- box / center / size。
- stage score。
- topology quality。
- optional ID scores。

候选合并规则：

- 不同 preset 发现的重叠候选，视为同一个 marker 的不同参数结果。
- 同一区域候选合并 ID 分数和质量分数。
- 保留 supporting presets 和 best preset。
- 小于 `100 x 100 px` 的候选默认拒绝。
- 合并后不同 marker 之间仍不应重叠；若重叠，视为异常。

UI 应显示：

```text
Preset A: found 1
Preset B: found 2
Preset C: found 0
Merged: found 3
```

并支持查看某个最终 marker 是被哪些 preset 支持的。

## 3. 图像处理管线

推荐管线：

```text
Raw Camera
-> Grayscale
-> LCD Background / Flatfield Correction
-> Contrast Enhancement
-> CCV / reacTIVision Style Threshold Preset Bank
-> Candidate Merge
-> Highpass / Gradient
-> YOLO ROI Detection
-> ROI Normalize / Warp
-> Template Top-K Matching
-> CNN Classification
-> Optical Flow Tracking
-> Kalman Fusion
-> Temporal ID Voting
-> Final Track Output
```

每个节点必须输出：

- 实时图像。
- overlay，例如框、点、光流、轨迹。
- 参数。
- 耗时。
- score / confidence。
- 失败原因。

## 4. CCV / reacTIVision 风格处理的定位

CCV 和 reacTIVision 是老技术，但对当前场景很有价值。

它们能把低对比、灰蒙蒙的 marker 图像变成强二值拓扑结构，尤其适合：

- 候选区域定位。
- blob / contour 提取。
- 圆环和内部拓扑结构增强。
- 生成 debug view。
- 给模板匹配和 CNN 提供额外通道。

但它们不应该单独决定最终 ID。原因：

- 全图二值化会放大 LCD 纹理、线缆、反光和背景噪声。
- 阈值会丢失灰度中的细微信息。
- 二值图适合定位和拓扑，不一定适合最终识别。

因此采用双路输入：

```text
灰度增强 ROI -> CNN / soft template
二值拓扑 ROI -> contour / topology / candidate matching
```

后续 CNN 可以使用多通道输入：

```text
channel 1: normalized gray
channel 2: CCV binary
channel 3: gradient / highpass
```

## 5. 已知 STag 集合的识别策略

因为待识别集合已知，任务不应按通用 STag 解码处理，而应转成受限集合分类问题：

```text
模糊观测 ROI vs 已知 STag 模板库
```

模板库应包含：

- 理想 STag。
- 不同旋转。
- 不同模糊 sigma。
- 不同低对比度。
- 不同 LCD 纹理扰动。
- 不同阈值化结果。

匹配输出：

- top1 ID。
- top5 ID。
- best score。
- second score。
- margin。
- 是否和 CNN 一致。

确认规则示例：

```text
CNN top1 == template top1
且 margin > threshold
且 temporal score 连续稳定
=> 确认 ID
```

冲突时：

```text
不立即切换 ID
保持 track
等待更多帧累积证据
```

## 6. 移动 marker 追踪策略

识别和追踪必须解耦。

不能每帧都依赖完整识别。正确策略是：

```text
识别成功一次
-> 建立 track
-> 后续主要靠局部追踪和预测维持
-> 识别器定期校正 ID
```

追踪组合：

- KLT optical flow：每帧估计 ROI 位移、旋转、缩放。
- Template tracking：在预测区域内做局部匹配。
- Kalman filter：预测和融合。
- YOLO：定期全图重检测，或在置信度低时找回。
- CNN / template：负责身份确认和重识别。

状态机：

```text
Unconfirmed
-> Confirmed
-> Tracking
-> Lost-short
-> Reidentified / Lost-final
```

ID 切换必须有迟滞：

```text
新 ID 连续 N 帧更可信
且 score margin 足够
才允许切换
```

多目标关联规则：

- 业务约束规定 STag 不会真实重叠。
- detection / track 大面积重叠不是合法状态。
- 如果两个候选框重叠，优先保留与预测位置更一致、置信度更高、尺寸更合理的候选。
- 如果两个 confirmed tracks 重叠，应标记为异常并降低较弱 track 的置信度。
- 如果新 detection 与已有 confirmed track 重叠，应优先用于更新该 track，而不是创建新 track。
- 小于 `100 x 100 px` 的候选默认拒绝，除非用户手动降低最小尺寸阈值。

## 7. 高性能运行架构

目标机器性能较强，因此优先追求高 FPS 和鲁棒性。

推荐线程模型：

```text
CameraCapture thread
-> CPU Preprocess worker pool
-> GPU Inference queue
-> Tracking / Fusion thread
-> UI Render thread
```

策略：

- 摄像头采集不能被 UI 或推理阻塞。
- OpenCV 预处理走 CPU 多线程。
- YOLO / CNN 走 RTX 4060 GPU。
- 光流和 Kalman 每帧运行。
- YOLO 全图检测异步运行。
- CNN 分类按 ROI 批量推理。
- 使用有界队列，积压时丢旧帧保新帧。
- UI 只消费最新 stage output。

关键指标：

- Camera FPS。
- UI FPS。
- 端到端延迟。
- 每阶段耗时。
- 队列深度。
- 丢帧数。
- YOLO / CNN GPU 推理耗时。
- track lost count。
- ID margin / entropy。

## 8. 实时 UI 工作台

UI 是核心能力，不是附属 debug 页面。

要求：

- 每个 pipeline stage 都有实时画面。
- 参数以极简 HUD 形式显示在对应窗口内。
- HUD 不喧宾夺主：无边框、无背景色、轻量文字和 `- / +` 控件。
- 每个窗口有 enable / bypass 开关。
- 每个窗口有 enlarge 按钮，弹出 16:9 大图观察细节。
- 摄像头画面和所有 stage viewport 保持 16:9。
- 调参立即影响该节点和下游节点输出。

推荐 stage grid：

```text
Raw
Gray
LCD Fix
CCV Threshold
Highpass
YOLO ROI
Warped ROI
Template Top-K
CNN
Optical Flow
Kalman
Final Output
```

## 9. 开发阶段路线

### 阶段 0：项目骨架与 UI Mockup

目标：

- 建立项目结构。
- 建立实时 pipeline workbench UI mockup。
- 明确每个 stage 的可视化要求。

当前状态：

- 已建立 `E:\codexbase\stag-yolo-cnn`。
- 已有 UI mockup。
- 已有基础架构文档。

### 阶段 1：离线图像实验

目标：

- 使用真实截图 / 视频帧验证传统视觉增强效果。
- 实现 CCV / reacTIVision 风格阈值节点。
- 实现 ROI 手动裁剪和已知模板 top-k 匹配。

产出：

- 可加载真实帧的离线实验脚本。
- stage 输出图。
- top-k 匹配结果。
- 参数 HUD 映射。

成功标准：

- 手动 ROI 下，正确 ID 进入 top1 或 top3。
- 二值拓扑图能稳定显示 marker 结构。

### 阶段 2：实时摄像头接入

目标：

- 接入 850nm 摄像头。
- 固定曝光、增益、gamma。
- 实时显示 Raw / Gray / LCD Fix / CCV Threshold。

成功标准：

- 实时 FPS 可见。
- 调参后画面立即变化。
- Raw 到 CCV stage 延迟可测。

### 阶段 3：YOLO ROI 检测

目标：

- 标注 marker ROI 数据。
- 训练 YOLO 检测器。
- 在实时 pipeline 中异步运行 YOLO。

成功标准：

- marker 移动时 ROI 召回率高。
- YOLO 不阻塞摄像头采集。
- 低置信度时触发全图重检测。

### 阶段 4：CNN 已知 ID 分类

目标：

- 生成已知 STag 合成训练集。
- 加入真实截图 fine-tune。
- 训练 CNN 对已知集合分类。
- 支持灰度 / binary / gradient 多通道输入。

成功标准：

- 手动 ROI 分类稳定。
- YOLO ROI 分类 top1 / top5 可视化。
- CNN 与模板匹配可交叉验证。

### 阶段 5：持续追踪

目标：

- 实现 KLT 光流。
- 实现局部模板跟踪。
- 实现 Kalman fusion。
- 实现 track 状态机。

成功标准：

- marker 移动时不依赖每帧完整识别。
- 短暂识别失败不会丢 track。
- ID 不出现单帧跳变。

### 阶段 6：高性能优化

目标：

- 多线程 pipeline。
- GPU 推理。
- 批量 ROI 分类。
- 有界队列和丢帧策略。

成功标准：

- 高 FPS。
- 低延迟。
- UI、采集、推理互不阻塞。

### 阶段 7：系统验证

目标：

- 用真实场景视频验证识别率、跟踪稳定性和延迟。
- 记录不同参数 preset 的效果。
- 输出可复现实验报告。

指标：

- ROI recall。
- ID top1 accuracy。
- ID top5 accuracy。
- track lost 次数。
- ID switch 次数。
- 平均 FPS。
- P95 latency。

## 10. 推荐优先级

最高优先级：

1. CCV / reacTIVision style threshold stage。
2. 手动 ROI + 已知模板 top-k 匹配。
3. 实时 UI stage grid + HUD 调参。
4. KLT + Kalman 基础追踪。
5. YOLO ROI。
6. CNN 多通道分类。

原因：

- 先证明真实图像里可用信息足够。
- 再自动化定位和识别。
- 最后压榨硬件做高 FPS 和鲁棒性。

## 11. YOLO / CNN 训练评测闭环

模型训练不能只看 loss，也不能靠随机参数试错。训练系统要像“教学-考试-批改-补课”的闭环。

角色划分：

| 角色 | 工程实体 | 职责 |
|---|---|---|
| 老师 | 标注数据集 | 出题并持有标准答案 |
| 学生 | YOLO / CNN 模型 | 对图片输出检测框或 ID 分类 |
| 批改 | 自动评估脚本 | 计算 TP / FP / FN / IoU / recall / precision / mAP |
| 教练 | 错误分析与建议系统 | 判断模型不会哪类题，给出改进方向 |

### 11.1 数据集分层

数据集应拆成：

```text
train   训练集，课堂练习
val     验证集，常规考试
stress  压力测试集，困难题
video   真实现场视频，实战考试
```

注意：

- 同一段视频的相邻帧高度相似，不能随机拆到 train 和 val，否则等于泄题。
- 应按视频段、场景、采集日期或光照条件分组拆分。
- stress 集应专门放最困难样本。

训练样本覆盖：

- 清晰 / 模糊。
- 亮 / 暗。
- 低对比。
- 运动模糊。
- 失焦。
- 100x100 附近的小 marker。
- 多 marker 同帧。
- 靠近边缘。
- 不同 LCD 显示内容。
- 没有 marker 的负样本。
- 像 marker 的 hard negatives，例如线缆、圆形、反光、边缘。

### 11.2 YOLO 的学习目标

第一阶段 YOLO 只学习：

```text
class = stag
```

不要一开始让 YOLO 识别具体 ID。YOLO 的职责是找 ROI：

```text
YOLO = where
template / CNN = who
```

验收重点：

- 高 recall。
- 低延迟。
- 框稳定。
- 对 `>=100x100 px` marker 不漏检。

建议初始指标：

```text
普通验证集 recall >= 95%
压力集 recall >= 85%
100x100 marker recall >= 90%
false positives / frame < 3
RTX4060 YOLO inference < 10-15 ms
```

### 11.3 自动批改输出

每轮训练后必须输出：

```text
reports/yolo/<run_id>/score.json
reports/yolo/<run_id>/metrics.md
reports/yolo/<run_id>/errors.csv
reports/yolo/<run_id>/missed/
reports/yolo/<run_id>/false_positive/
reports/yolo/<run_id>/low_confidence/
reports/yolo/<run_id>/box_error/
reports/yolo/<run_id>/recommendations.md
```

核心指标：

- precision。
- recall。
- mAP50。
- mAP50-95。
- false positives per frame。
- false negatives per frame。
- size bucket recall。
- brightness bucket recall。
- blur bucket recall。
- multi-marker frame recall。
- inference latency。

### 11.4 错误分桶和改进方向

分数低时，不能让模型随机试错。应按错误类型指导改进。

| 错误类型 | 表现 | 改进方向 |
|---|---|---|
| 小 marker 漏检 | 100-130px recall 低 | 增加小 marker 样本，提高输入分辨率，加入 scale augmentation |
| 模糊漏检 | 清晰能找，模糊找不到 | 增加真实模糊样本，加入 defocus / motion blur 增强 |
| 低对比漏检 | 暗图或低对比图置信度低 | 增加低对比样本，加入 brightness / gamma / contrast 增强 |
| 背景误报 | 线缆、反光、边缘被报成 marker | 增加 hard negative，加入几何门控和拓扑校验 |
| 框偏 | box 不稳定或偏移 | 统一标注规范，检查标注质量，考虑后处理 refine |
| 多 marker 同帧漏检 | 一帧里只识别最清楚的 marker | 增加多 marker 同帧样本，按帧统计 recall |

优先级：

```text
先修数据
再调增强
再调输入分辨率
再调模型大小
最后才做超参数搜索
```

### 11.5 CNN 分类评测

CNN 的任务是已知集合分类：

```text
input: ROI
output: known STag ID top-k
```

评估指标：

- top1 accuracy。
- top3 / top5 accuracy。
- top1-top2 margin。
- entropy。
- 与 template matcher 的一致率。
- 混淆矩阵。

CNN 低分时的诊断：

- 某些 ID 互相混淆：提高 HD level 或增加这些 ID 的困难样本。
- 模糊 ROI 分类差：增加模糊合成与真实模糊样本。
- 二值通道有效但灰度通道无效：使用多通道输入。
- template 和 CNN 冲突多：检查 ROI warp、标注 ID 和模板索引。
