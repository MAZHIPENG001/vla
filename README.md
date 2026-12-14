# VLA

## 安装环境（uv）

安装好 [uv](https://docs.astral.sh/uv/getting-started/installation/)、Git、C++ 编译器和匹配的 CUDA Toolkit 后，克隆仓库并执行：
```
# uv
curl -LsSf https://astral.sh/uv/install.sh | sh
mkdir -p ~/.config/uv
nano ~/.config/uv/uv.toml

<!-- 
[[index]]
name = "tsinghua"
url = "https://pypi.tuna.tsinghua.edu.cn/simple"
default = true 
-->
uv pip install requests -v
```
```bash
cd vla
uv venv --python 3.11
source .venv/bin/activate
# pip install torch==2.8.0 torchvision==0.23.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu126
uv pip install setuptools==81.0.0 wheel ninja packaging
uv pip install -r requirements.txt
uv pip install flash-attn --no-build-isolation
uv pip install -e .
```

适用于 Linux x86_64；当前开发环境为 PyTorch 2.11.0 / CUDA 12.8。
先将 PyTorch 装进上面激活的 `.venv`，再安装其余依赖。`requirements.txt` 不指定 PyTorch 版本或 CUDA 源；
其他依赖仍可能要求兼容的 torch 版本。PyTorch3D、DeepSpeed 和 FlashAttention 使用已安装的 torch 编译。
仅使用默认 SDPA 时可跳过 FlashAttention 安装；`train_starvln.py` 仍需要它。

以后进入项目只需 `source .venv/bin/activate`，直接使用 `python`、`accelerate`、`hf` 等命令。
依赖在 `requirements.txt` 中维护，不需要 `uv lock` 或 `uv sync`。
提交源码、`requirements.txt`、`pyproject.toml` 和 `.python-version`；`.venv`、模型、数据集和训练输出不提交。
仅使用数据浏览/质检工具时，见 [数据工具说明](data_process/README.md)。

## 模型和数据的存储位置

默认直接在项目内保存，`playground/` 已被 Git 忽略：

```bash
mkdir -p playground/Pretrained_models playground/Datasets
```

需要使用其他磁盘时，可自行将 `playground` 指向该磁盘目录；不要删除已有模型或数据。
换电脑后应检查示例 YAML/训练脚本中的模型、数据集、输出路径，以及 NCCL 网卡和 WandB 配置，
将 `/root/gpufree-data` 等旧机器路径改为新机器上的位置。

## WandB

```bash
wandb login
# 不上传训练日志时，在训练前设置：
export WANDB_MODE=disabled
```

## 环境验证:模型
### 预训练大语言模型下载
```
echo 'export MODELSCOPE_TOKEN="你的Token"' >> ~/.bashrc
source ~/.bashrc
cd ./playground/Pretrained_models
modelscope download \
    --model MaZp001/vla \
    --local_dir . \
    --include \
        "Qwen3-VL-4B-Instruct/*" \
    --token "$MODELSCOPE_TOKEN"
```
```bash
# VLM
python vla/model/modules/vlm/Qwen.py
# VLA
python vla/model/framework/VLM4A/QwenPI.py
python vla/model/framework/VLM4A/QwenGR00T.py
```
## 数据集验证
### 示例数据集下载 -- LIBERO
```bash
# 如网络需要，可在当前终端设置 Hugging Face 镜像：
# export HF_ENDPOINT=https://hf-mirror.com
export DATA_ROOT="$PWD/playground/Datasets/LEROBOT_LIBERO_DATA"
mkdir -p "$DATA_ROOT"

hf download IPEC-COMMUNITY/libero_spatial_no_noops_1.0.0_lerobot --repo-type dataset --local-dir "$DATA_ROOT"/libero_spatial_no_noops_1.0.0_lerobot
hf download IPEC-COMMUNITY/libero_object_no_noops_1.0.0_lerobot  --repo-type dataset --local-dir "$DATA_ROOT"/libero_object_no_noops_1.0.0_lerobot
hf download IPEC-COMMUNITY/libero_goal_no_noops_1.0.0_lerobot    --repo-type dataset --local-dir "$DATA_ROOT"/libero_goal_no_noops_1.0.0_lerobot
hf download IPEC-COMMUNITY/libero_10_no_noops_1.0.0_lerobot      --repo-type dataset --local-dir "$DATA_ROOT"/libero_10_no_noops_1.0.0_lerobot
# or
modelscope download --dataset MaZp001/vla_data --local_dir "$DATA_ROOT"

# Copy modality.json to each subset
for d in "$DATA_ROOT"/*/; do
  cp examples/LIBERO/train_files/modality.json "$d/meta/"
done
```
```bash
python vla/dataloader/lerobot_datasets.py --config_yaml examples/LIBERO/train_files/starvla_cotrain_libero.yaml
```

## 模型训练

先修改脚本中的模型、数据、输出目录、NCCL 网卡与 WandB 配置，再执行：

```bash
bash examples/LIBERO/train_files/run_libero_train.sh
```

Value Model 独立训练、断点续训和优势阈值校准见 [RECAP 训练指南](vla/model/modules/recap/README.md)。
默认冻结 Qwen 主干，仅训练 Value Head；支持 bf16、单卡、DDP 和现有 DeepSpeed 配置。

## 用配置开关启用 RECAP

`QwenOFT`、`QwenPI`、`QwenPI_v3` 共用 [RECAP 策略逻辑](vla/model/modules/recap/policy.py)。同一基座只需要一个模型类。以 G2 的 PI v3 为例，在包含完整 RECAP 参数的任务配置中设置以下字段。

```yaml
framework:
  name: QwenPI_v3
  advantage_conditioning:
    enabled: true
```

普通训练将 `enabled` 设为 `false` 或省略该节，模型不加载 critic，数据加载器不请求在线优势。开启时需要提供下文的价值模型和阈值。用完整 RECAP 配置做普通训练时，请另设 `run_id`，以免覆盖实验结果。G2 提供两份预设，普通配置省去了价值模型参数。

## G2 原始数据的 RECAP 训练与离线推理

按 [π*0.6 附录 F](docs/pistar06.pdf) 的后训练流程，使用仓库已有的 Qwen 价值模型和 开启 RECAP 的 QwenOFT 策略。G2 原始目录可直接使用，跳过 LIBERO 数据准备。以下命令从仓库根目录依次执行。

### 1. 准备数据和模型

先完成上面的环境安装。在 [recap.yaml](examples/G2/train_files/recap.yaml) 中确认两个 `base_vlm` 分别指向本地 Qwen3-VL-2B-Instruct（价值模型）和 Qwen3-VL-4B-Instruct（策略）。前两条 Python 命令只需要数据，不加载权重。

```bash
cd /home/jycm0051/vla
uv pip install h5py
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
CFG=examples/G2/train_files/recap.yaml
python -m examples.G2.prepare "$CFG"
python -m examples.G2.check
```

[episodes.json](examples/G2/train_files/episodes.json) 默认列出 `playground/data/baidu/20261117163448_XS_OF_S4_P141_R1_move3`。每条轨迹需要 `record/aligned_joints.h5` 和三路 `camera/<名称>/<名称>.h265`、同名时间戳 txt。预处理按各相机纳秒时间戳精确匹配，缓存头部、左腕、右腕 RGB 到 `playground/g2_cache`。示例为 201 帧。自检用第一条超过 50 帧的样本和临时模拟标签检查成功、失败、干预、阈值与末尾边界，不修改清单。

### 2. 补充真实标注并校验

编辑清单，每条完整轨迹一个对象。新增轨迹、替换原始数据或调整相机顺序后重新运行 prepare。保持各目录末级名称唯一。清单顺序决定从 0 开始的 episode 编号。

- `path` 相对于 `data_root_dir`，`task_index` 为稳定的非负整数。示例取自元数据的 task_id 4，对应阈值键 `g2:4`。
- `instruction` 填真实任务指令，`success` 填布尔值 true 或 false，完整轨迹填 `truncated: false`。原数据的采集校验字段无法证明任务成功。默认空指令和 null 结果会阻止正式训练。剔除截断或结果未知的片段。
- `interventions` 使用对齐后的帧号，例如 `[[20, 35]]` 表示第 20 到 34 帧为人工纠正，无干预填 `[]`。
- 单条样本只适合调通流程。正式训练建议每个任务收集多条成功、失败和纠正轨迹，将 `recap.training.validation_fraction` 从 0 调至例如 0.1，按轨迹划分验证集。

```bash
python -m vla.training.train_recap_value --config_yaml "$CFG" --check_data
python -m vla.training.label_recap_advantages --config_yaml "$CFG" --check_data
```

### 3. 训练价值函数

```bash
python -m vla.training.train_recap_value --config_yaml "$CFG" --device cuda
```

默认冻结视觉语言骨干，训练 201 档价值头。每个非终止步奖励为 -1，成功终止为 0，失败终止为 -500，统一除以 4096 后累加剩余回报。500 和 4096 是示例超参数，按任务失败成本及最长轨迹调整，保证回报落在 [-1, 0]。改变奖励或观测尺度后重新训练并校准。

### 4. 计算优势并按任务校准正负条件

```bash
python -m vla.training.label_recap_advantages --config_yaml "$CFG" \
  --checkpoint playground/g2_value/final/critic.pt --device cuda
cat playground/g2_labels/metadata.json
head -n 3 playground/g2_labels/scores.jsonl
```

每帧优势等于从当前帧起最多 50 步的奖励和，加上第 50 步后的价值，再减当前价值。到达终点时未来价值取 0。每个任务默认按约 40% 正样本校准，优势超过阈值或属于人工干预时判正。分数并列和干预会改变实际比例。逐帧结果在 scores.jsonl，二值标签在 `playground/g2_cache/meta/advantage_labels.jsonl`。重新校准请指定新的 `--set recap.labeling.output_dir=...`，若要替换已有二值标签，在 --set 前加 `--overwrite_labels`。

### 5. 用校准后的配置训练 VLA

直接使用上一步生成的完整配置，其中已有 critic 路径和任务阈值。训练时冻结 critic，按批重新计算条件，随机丢弃 30% 的条件。离线标签用于检查。以下示例使用两张 GPU。

```bash
WANDB_MODE=disabled accelerate launch \
  --config_file vla/config/deepseeds/deepspeed_zero2.yaml --num_processes 2 \
  vla/training/train_starvla.py --config_yaml playground/g2_labels/config.yaml
```

### 6. 在缓存观测上推理

```bash
python -m examples.G2.eval_files.infer examples/G2/eval_files/inference.yaml
```

在 [inference.yaml](examples/G2/eval_files/inference.yaml) 选择 episode、frame 和 advantage（positive、negative 或 unconditional）。默认读取 `playground/Checkpoints/g2_oft/final_model/pytorch_model.pt`。保留校准配置和 critic 文件供模型初始化，预测时固定使用指定条件。输出 `playground/g2_actions.npy` 为 8×16 绝对位置，顺序是 HDF5 原序的 14 个双臂关节、左夹爪、右夹爪。状态和动作训练时分别按关节 π、夹爪 1 缩放，预测后还原。动作块从当前帧开始，末尾重复最后一帧。未建模腰、头、底盘。该脚本只做离线预测，不下发控制指令。

下一轮可把新采集并标注的执行轨迹加入清单，重复以上步骤。为各轮设置独立的价值与校准输出目录、策略 run_id 和标签路径，推理配置同步指向新产物。

## G2 的 QwenPI_v3 普通训练与 RECAP 训练

两套配置共用三路 RGB、16 维状态、8×16 动作块和 1024 维 LayerwiseFM 动作头，训练参数相同。先按上面的 G2 第 1、2 步准备缓存和清单。两套配置都要填真实指令，普通版无需填写成功、截断和干预标注。确认 YAML 的 `base_vlm` 路径可用。以下示例从仓库根目录启动，使用两张 GPU 训练策略。

### 普通版 QwenPI_v3

[普通配置](examples/G2/train_files/qwenpi_v3.yaml) 直接用示范动作训练。可先运行 `python -m examples.G2.check_pi`，用缓存观测、模拟视觉语言特征和模拟 critic 在 CPU 检查两种模型的前向、反向和采样。

```bash
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
WANDB_MODE=disabled accelerate launch \
  --config_file vla/config/deepseeds/deepspeed_zero2.yaml --num_processes 2 \
  vla/training/train_starvla.py --config_yaml examples/G2/train_files/qwenpi_v3.yaml
```

### QwenPI_v3 开启 RECAP

[RECAP 配置](examples/G2/train_files/qwenpi_recap_v3.yaml) 需要完整轨迹和真实结果。依次检查数据、训练 critic、校准任务阈值，最后用生成的 `config.yaml` 训练策略。策略训练时冻结 critic，在线计算优势条件，保留 v3 的状态编码、逐层投影和流匹配动作头。

```bash
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
PI_CFG=examples/G2/train_files/qwenpi_recap_v3.yaml
python -m vla.training.train_recap_value --config_yaml "$PI_CFG" --check_data
python -m vla.training.train_recap_value --config_yaml "$PI_CFG" --device cuda
python -m vla.training.label_recap_advantages --config_yaml "$PI_CFG" \
  --checkpoint playground/g2_pi_value/final/critic.pt --device cuda
cat playground/g2_pi_labels/metadata.json
WANDB_MODE=disabled accelerate launch \
  --config_file vla/config/deepseeds/deepspeed_zero2.yaml --num_processes 2 \
  vla/training/train_starvla.py --config_yaml playground/g2_pi_labels/config.yaml
```

两套模型都可用上面的离线推理脚本。将 `examples/G2/eval_files/inference.yaml` 的两个路径按下表成对修改。普通版忽略 advantage，RECAP 版默认使用 positive。

| 模型 | config | checkpoint |
| --- | --- | --- |
| QwenPI_v3 | `examples/G2/train_files/qwenpi_v3.yaml` | `playground/Checkpoints/g2_pi_v3/final_model/pytorch_model.pt` |
| QwenPI_v3 + RECAP | `playground/g2_pi_labels/config.yaml` | `playground/Checkpoints/g2_pi_recap_v3/final_model/pytorch_model.pt` |

## 模型测评-LIBERO
### Step 0: Set up the LIBERO environment
Create a separate conda environment for the LIBERO simulator:

```bash
conda create -n libero python=3.10 -y
conda activate libero
pip install mujoco==3.2.3
# Clone and install LIBERO
git clone https://github.com/Lifelong-Robot-Learning/LIBERO.git
cd LIBERO && pip install -e . && cd ..

# Install eval dependencies
pip install tyro matplotlib mediapy websockets msgpack numpy==1.24.4
```
### Step 1: Download a checkpoint
```bash
cd ./playground/Pretrained_models
modelscope download \
    --model MaZp001/vla \
    --local_dir . \
    --include \
        "StarVLA/Qwen3-VL-OFT-LIBERO-4in1/*" \
    --token "$MODELSCOPE_TOKEN"
```
### Step 2: Start the policy server (Terminal 1 — starVLA env)
在项目根目录设置 checkpoint，并用 `--gpu-id` 选择推理卡，无需修改脚本：
```bash
conda deactivate
source .venv/bin/activate

export CKPT=playground/Pretrained_models/StarVLA/Qwen3-VL-PI-LIBERO-4in1/checkpoints/steps_100000_pytorch_model.pt
TRANSFORMERS_VERBOSITY=error bash examples/LIBERO/eval_files/run_policy_server.sh --gpu-id 7
```
state 默认输入模型；启动日志中的 `include_state` 应为 `True`。
LIBERO 状态为当前帧的 8 维 EEF 位置、axis-angle 旋转向量和双指 qpos。
只有明确按无 state 训练的模型才使用 `INCLUDE_STATE=false` 启动服务端。
修改配置或更新服务端代码后需要重启，完整核对记录见 [评测排查记录](docs/libero_eval_audit.md)。
### Step 3: Run evaluation (Terminal 2 — LIBERO env)
RTC 异步连续控制、PI 前缀 Inpainting 和 `RTC_*` 启动参数见 [LIBERO RTC 使用说明](docs/RTC.md)。

在第二个终端设置 LIBERO 路径，并选择仿真渲染卡：
```bash
conda deactivate
source .venv/bin/activate

export CKPT=playground/Pretrained_models/StarVLA/Qwen3-VL-PI-LIBERO-4in1/checkpoints/steps_100000_pytorch_model.pt
export LIBERO_HOME=/mnt/data/3dgs/mzp/LIBERO
export LIBERO_PYTHON="$PWD/.venv/bin/python"
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
bash examples/LIBERO/eval_files/eval_libero.sh --gpu-id 7
```

两个脚本均支持 `--gpu-id N`（也接受 `--gpu-id=N`）或环境变量 `GPU_ID=N`。
优先级为命令行参数 → `GPU_ID` → `CUDA_VISIBLE_DEVICES` 中的首个 GPU 编号 → `0`。
例如，也可用 `GPU_ID=2 bash examples/LIBERO/eval_files/run_policy_server.sh`。
编号填写单张卡的非负整数；推理和仿真可共用 2 号卡，也可分别指定不同卡，两端 `PORT` 必须一致。
仿真入口同时绑定 CUDA 和 EGL 渲染设备，具体编号说明与直接运行 Python 的用法见 [LIBERO 评测说明](examples/LIBERO/eval_files/README.md)。
