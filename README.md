# CS290U 2.2 街景晴天→雨天迁移

本仓库记录 BDD100K 小测的实际运行代码、结果和下一步实验。目标是在形成可信雨天外观的同时，保留道路、车道、车辆及建筑结构。

> **赛博朋克驾驶场景迁移阶段结果（2026-12-04）**：已完成 40 张 KITTI Raw 的 LoRA+Canny 与语义版 SMS 对照，以及 LPIPS/CFSD 配对计算。[查看实验沿革、40 张审阅图与代码](cyberpunk/README.md)。此分支使用另一份赛博朋克 LoRA，与下述雨天小测分开记录。

**截至 2026-11-30 的结论：**同一份雨天 LoRA 下，LoRA + Canny ControlNet 产生更清晰、更明显的湿路面和阴雨光照，但部分图改变了道路或车辆。原图起步的 SMS 有时更接近原始布局，却经常出现雨滴状模糊，部分图仍像晴天。两张图的参数诊断尚未找到兼顾雨效、清晰度和结构的设置。以上是图像观察，尚无盲评或自动质量指标。[查看结果与图例](docs/Results_2026-11-30.zh-CN.md)。

## 已完成和进行中

| 阶段 | Slurm 作业 | 状态 | 实际内容 |
| --- | --- | --- | --- |
| LoRA 训练 | 1092775 | 训练完成，首次推理在加载 LoRA 时失败 | 160 张雨天图训练 600 步，权重保留 |
| 首次完整对照 | 1093664 | 完成，2:51:16 | 复用已训 LoRA，对 20 张晴天图各生成 Canny、SMS 和三联图 |
| 第一次 SMS 诊断 | 1094675 | 完成，1:25:51 | 2 张图 × 3 种设置，保存优化中的阶段图 |
| 困难样本试验 | 1095788 | 2026-11-30 13:30 开始运行，结果待核验 | 3 张困难图 × 2 种设置，其中一组测试 Canny 图接 SMS |

作业状态是文档形成时的快照。当前已出图的两轮结果见[实验记录](docs/Results_2026-11-30.zh-CN.md)，研究问题、后续消融与评价标准见[更新后的技术方案](docs/Technical_Plan.zh-CN.md)。

## 已实际运行的设置

- 数据：BDD100K 的 160 张白天雨天城市街道训练图和 20 张白天晴天城市街道验证图，互不重叠，统一为 768×432。
- 底座：SD 1.5；Canny 条件模型为 lllyasviel/control_v11p_sd15_canny。模型与数据修订版本保存在运行目录。
- LoRA：600 步训练后固定同一检查点，SHA256 为 65622c8f877aaac764bd10d758edf63b90fa885f246d2bbd7e9859733fab3f43，推理有效权重 0.8。
- Canny 基线：DDIM 30 步、Img2Img strength 0.75、ControlNet 权重 0.8、CFG 7.0、FP16。
- 首次 SMS：从原始晴天图的潜变量开始，500 步、图像学习率 0.1、频谱内容权重 0.0005、CFG 4.5、FP32。它和 Canny 基线是两条独立流程。
- 第一次诊断：同一 LoRA，输入改为原文脚本的短边 512；比较原参数、学习率 0.03、内容权重 0.002。
- 困难样本：sms_hardcase.py 一组从原图开始，降低内容权重到 0.0001；另一组从 Canny 输出初始化，以原图作内容参照，学习率 0.03、内容权重 0.002。这一组合是本项目的新试验，不是 SMS 论文的原始流程。

pilot.py 已包含实际解决离线 LoRA 加载失败的 weight_name 修复。sms_diagnostic.py 和 sms_hardcase.py 记录后续两轮小试验。vendor/ 保留原方法的核心代码及来源说明。雨天小测仅上传少量缩小的结果图；赛博朋克阶段上传 40 张全尺寸 JPEG 审阅副本。仓库不上传 BDD100K/KITTI 原图、模型权重或全部中间结果。

## 在集群运行原始小测

先查看集群账户手册，并查询当时可用的分区与 GRES。2026-11-30 已验证的单卡参数为 --gres=gpu:NVIDIAA40:1。hexm 使用个人账户，critical 使用 hexm-critical 账户；配额和队列状态会变化，应以当前 Slurm 查询为准。

    bash setup_env.sh
    work="$PWD/runs/pilot01"
    .venv/bin/python prepare.py --hub --work "$work"
    .venv/bin/python pilot.py models --work "$work"
    bash submit.sh --check "$work" "$PARTITION" "$ACCOUNT"
    bash submit.sh --submit "$work" "$PARTITION" "$ACCOUNT"

--check 只做文件与 Slurm 预检。--submit 才会提交原始单 A40、6 小时作业。实际环境为 Python 3.11、PyTorch 2.5.1+cu121，GPU 节点 NVIDIA 驱动 615.71.09。作业开始先验证 CUDA，再训练或复用 LoRA，然后顺序运行两条推理流程。运行目录已有 submission/job_id 时不会重复提交。

## 参考

- [BDD100K](https://github.com/bdd100k/bdd100k) 与[使用的数据镜像](https://huggingface.co/datasets/dronefreak/BDD100K)
- [SMS 论文](https://openaccess.thecvf.com/content/ICCV2025/html/Jiang_Balanced_Image_Stylization_with_Style_Matching_Score_ICCV_2025_paper.html)与[原始代码](https://github.com/showlab/SMS)
- [Diffusers 0.30.0 LoRA 训练脚本](https://github.com/huggingface/diffusers/blob/v0.30.0/examples/text_to_image/train_text_to_image_lora.py)
