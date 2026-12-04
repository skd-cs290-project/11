# fuyj CS290 赛博朋克项目

- Conda 环境：`cs290`（Python 3.11.11、PyTorch 2.5.1+cu121）
- 项目：`~/cs290-cyberpunk/CS290-main`（私有仓库 `skd-cs290-project/CS290` 的 main，提交 `8d9f590`）
- 实验协议：项目的 `docs/EXPERIMENT_PROTOCOL_LORA_CONTROLNET_SMS.zh-CN.md`（协议分支提交 `74092dd`）
- 汇报 PPT：`~/cs290-cyberpunk/Cyberpunk_Driving_Scenes_Framework_EN.pptx`
- SMS 原作者代码：`~/cs290-cyberpunk/SMS-upstream`，仅作参考；赛博朋克项目尚未接入 SMS。

使用：

```bash
conda activate cs290
cd ~/cs290-cyberpunk/CS290-main
python -m unittest discover -s pipeline -q
python pipeline/verify_release.py
```

项目的 SD 1.5 和 Canny 模型目录链接到此前雨天实验的本地模型缓存，避免重复占用约 5.4 GB。项目内已放入赛博朋克 LoRA 检查点和公开 IP-Adapter 权重。登录节点无 GPU；尚未提交 GPU 作业或验证 CUDA 实际运行。

`CS290-main` 使用 `diffusers==0.35.2` 等依赖；上游 SMS 仓库锁定更旧的依赖。不要直接在 `cs290` 环境里安装 `SMS-upstream/requirements.txt`，集成时需先处理版本兼容。
