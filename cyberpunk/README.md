# 赛博朋克驾驶场景迁移：阶段结果

截至 2026-12-04，我们在 40 张 KITTI Raw 帧上比较了鲜艳的 **LoRA + Canny ControlNet** 基线与基于同一目标 LoRA 的 **SMS 双分支核心 + 语义权重**。每张三联图从左到右是原图、基线、SMS。所有图片来自不同 drive；选图、排除项和配置见 [数据清单](kitti_raw40/data_manifest.json)与[设置](kitti_raw40/settings.json)。

## 查看结果

- [40 张逐张三联图](kitti_raw40/comparisons/)；[8 页五图总览](kitti_raw40/overview/)。10 号是控制大片路面染色的候选正例，32 号是明显重复纹理的反例。
- [完整实验沿革与判断](STAGE_REVIEW_2026-12-04.md)；[逐图 LPIPS/CFSD](kitti_raw40/metrics/per_image.csv)；[指标汇总](kitti_raw40/metrics/summary.json)。
- [冻结的图像生成代码](pipeline/)；[Slurm 作业脚本](jobs/kitti_raw40.sbatch)；[指标计算代码](evaluation/)。

## 设置和结论

两组共用 `cyberpunk/r4/step180` 目标 LoRA（权重 0.62）、Canny ControlNet（1.22）、CFG 7 和 832×256 输入。基线为 30 步 DPM-Solver/Karras、img2img strength 0.75。SMS 从**原图 latent** 开始，图像学习率 0.04，500 步时间计划运行到第 300 步，fake LoRA 每图重置。**本次 SMS 频谱约束关闭**（`lambda_dct=0`），不能称为完整 SMS 的最终验证。作业 `1102454` 在 `critical` 的 1×A40 上完成，用时 1:31:26。

LPIPS 均值基线 0.549924、SMS 0.552162（20 张改善／20 张退化）；CFSD 均值基线 0.662840、SMS 1.008940（14 张改善／26 张退化）。SMS 偶尔收敛大片霓虹溢色，却常引入描边和点阵，**目前没有整体优于基线的证据**。这 40 张是阶段性 KITTI Raw 样本，不是预定的 BDD100K 正式测试；尚未做人工盲评或车道/车辆标注评估。

仓库保存的是全尺寸 JPEG 审阅副本和复现所需的配置/代码，不包含 KITTI 原始帧、模型权重、全部中间图和原始 PNG。完整产物保留在 fuyj `/public/home/fuyj2026/cs290-cyberpunk/runs/kitti-raw40-1102454/`；本地副本在 `work/cs290-cyberpunk-transfer/results-1102454/`。JPEG 与原始 PNG 的哈希对应关系见[图像清单](kitti_raw40/image_manifest.json)；指标用原始输出计算。
