# A3 Qwen 饼干抓放 Agent

用 Qwen 看三路相机画面，选择下一批从哪一列抓、抓几块、放进哪个盒子，或者先移动腕相机补看。三摄 RGB-D 定位器把相机画面转成可执行的候选动作，左臂控制器负责连续抓放。该版本运行在 MuJoCo 仿真中，无需训练或下载 π0.5 权重。

[先看一次在线 Qwen 抓完 20 块（MP4）](examples/live-qwen-partial-gaps.mp4) · [看双盒补看恢复（MP4）](examples/two-boxes-recovery.mp4) · [动作记录](examples/historical_live_qwen.json)

第一段录像来自缺块场景，种子为 `1907426813`。Qwen 依次选择「抓 7 块 → 补看源盒 → 抓 7 块 → 抓 3 块 → 补看源盒 → 抓 3 块」，原生得分 **20/20**。六次在线调用合计 **7,690 tokens**，其中输入 7,616、输出 74。可以边看录像边对照动作记录里的源列和落点。

## 快速运行 Qwen

以下命令在本仓库根目录执行，使用 Linux、Python 3.12 和 Git。无显示器的服务器需要可用的 EGL 渲染环境。有桌面显示的机器可沿用默认渲染后端。

**1. 安装仿真器与运行依赖**

```bash
python3.12 -m venv .venv
source .venv/bin/activate
git clone https://github.com/Eter0109/a3_dual_arm_sim.git .deps/a3_dual_arm_sim
git -C .deps/a3_dual_arm_sim checkout --detach 2c36be484fe4f3eb5abc1c73c03597a887ef68fd
python -m pip install -r requirements.txt -e .deps/a3_dual_arm_sim
```

仿真器提交已固定。入口会核对原生评分代码和场景配置的哈希。若已有该提交的源码，可以通过 `--sim-root /path/to/a3_dual_arm_sim` 使用自己的副本。

**2. 配置支持图像输入的 OpenAI 兼容接口**

```bash
read -r -p "API base URL（含 /v1）: " OPENAI_BASE_URL
read -r -s -p "API key: " OPENAI_API_KEY; printf '\n'
export OPENAI_BASE_URL OPENAI_API_KEY
export OPENAI_MODEL='qwen-token-plan/qwen3.8-flash'
```

模型名须与网关提供的名称一致。每次决策会向该接口发送一张带标记的三摄合成图和候选动作。密钥只从环境变量读取。若运行在无显示器的 NVIDIA 服务器，可先执行 `export MUJOCO_GL=egl`。

**3. 启动一回合**

```bash
python run.py --mode agent --task two-boxes --seed 1365382907 --output runs/qwen-two-boxes
```

双盒任务要求每盒各放五块。若要让在线 Qwen 挑战第一段录像的布局，可改用以下命令。在线回复可能随服务端模型版本而变化。可选的 `--view-feedback` 会告诉 Qwen 每个视角的盒沿可见情况，以及上一轮补看后增加或失去了哪些候选。

```bash
python run.py --mode agent --task 2x10-partial-gaps --seed 1907426813 --output runs/qwen-partial-gaps
```

### 没有 API 时怎么试

```bash
# 用相同候选和执行器，由规则选择动作。可先用它检查 MuJoCo、相机和显示驱动。
python run.py --mode rule --seed 1907426813 --output runs/rule-two-boxes

# 复现视频中的双盒回合。前两次复用历史 Qwen 选择，此后用规则。
python run.py --mode replay --seed 1365382907 --output runs/replay-two-boxes
```

两条命令均无需 API key。回放会核对候选、提示词和画面的哈希。跨机器渲染差异可能使画面哈希不同，此时程序会报告分歧；可以用 `rule` 或 `agent` 正常运行。一次命令对应一个新目录，可通过 `python run.py --help` 查看选项。

## Qwen 在哪一步做决定

| 阶段 | 系统具体做什么 |
|---|---|
| 标定和定位 | 开局由左臂带动腕相机进行主动手眼标定，右臂保持初始姿态。正面、左腕、右腕三路 RGB-D 共同估计源盒、目标盒和饼干排列。 |
| 生成候选 | 根据实测物体、夹爪入口、可达性、目标空位和任务配额，枚举本批可搬的 1–10 块。双盒任务中，每盒五块的配额会进一步限制候选。 |
| **Qwen 选动作** | 输入为三摄合成图、各盒进度、动作历史和候选表。模型可以选择搬运（例如 `M/5/S2/T1C1`，从源盒第 2 列取五块放到目标盒 1 第 1 列），也可以选择观察源盒（`OS`）或某个目标盒（如 `OT1`）。代码仅接受菜单内的选择。 |
| 左臂执行 | 用新画面复核所选目标，随后接近、对准、闭爪并抬起。控制器结合夹爪反馈和 RGB-D 确认夹持情况，规划插入、张爪和撤离。关节控制循环在本机执行。 |
| 验收和换盒 | 根据目标盒内的饼干位置、数量、夹爪撤离和多帧稳定性确认本批。双盒换批时若源盒入口丢失，先返回上次看清入口的腕部姿态，再用新画面选下一抓。该恢复动作由控制器自动触发。 |

控制器使用相机、标定、机器人反馈和已知物体尺寸。原生 benchmark 使用仿真状态独立计分。原生任务可能在最后一次张爪时就判定成功，因此日志分别保存原生分数和控制器完成视觉验收的批数。

## 官方 18 项抓放成绩

**18 项都跑通过。** 第一轮通过了 9 项；改进标定、抓取数量和放盒方式后，另外 9 项也在原来的布局上通过了。每项都用种子 0，前两项用高级随机化，其余用基础档。下表汇总开发过程中实际跑出的成绩；仓库当前版本尚未一次性复跑全部 18 项。

| 序号 | 抓放任务 | 第一次跑 | 已通过的结果 |
|---:|---|---|---|
| 1 | 普通 2×5，高级随机化 | 0/10 | 10/10 |
| 2 | 普通 2×10，高级随机化 | 0/20 | 20/20 |
| 3 | 整列缺失，装 2×5 | 10/10 | 10/10 |
| 4 | 整列缺失，装 2×10 | 20/20 | 20/20 |
| 5 | 每列开头和中间都有缺口，装 2×5 | 10/10 | 10/10 |
| 6 | 每列开头和中间都有缺口，装 2×10 | 15/20 | 20/20 |
| 7 | 从多列凑齐 10 块 | 10/10 | 10/10 |
| 8 | 从多列凑齐 20 块 | 15/20 | 20/20 |
| 9 | 源盒里只剩 10 块，全部搬走 | 0/10 | 10/10 |
| 10 | 源盒里只剩 20 块，全部搬走 | 5/20 | 20/20 |
| 11 | 部分饼干倾斜，装 2×5 | 10/10 | 10/10 |
| 12 | 部分饼干倾斜，装 2×10 | 20/20 | 20/20 |
| 13 | 整排饼干倾斜，装 2×5 | 10/10 | 10/10 |
| 14 | 整排饼干倾斜，装 2×10 | 20/20 | 20/20 |
| 15 | 盒里已有 5 块，补齐到 10 块 | 补入 5/5 | 补入 5/5 |
| 16 | 双目标盒，每盒恰好放 5 块 | 每盒放了 10 块，未过 | 每盒 5 块 |
| 17 | 目标盒旋转后，装满 10 块 | 0/10 | 10/10 |
| 18 | 随机预装，本次已有 7 块，补齐到 10 块 | 补入 0/3 | 补入 3/3 |

表中 `15/20` 表示要求搬 20 块，实际得到 15 分。双盒按每盒数量判定，两个盒子都必须恰好放 5 块。[查看 18 项的官方任务名、分数和通过记录](examples/official-18-results.json)

## 从哪里读代码

| 入口 | 作用 |
|---|---|
| [run.py](run.py) | 组装控制器、选择决策模式、运行一回合并写出结果。 |
| [batch_decider.py](policy/batch_decider.py) | Qwen 提示词、动作编码、返回值校验、规则基线。修改模型如何选动作从这里开始。 |
| [batch_decision_policy.py](policy/batch_decision_policy.py) | 生成带标记的三摄画面，为每个可用目标盒组合搬运动作和观察动作。 |
| [live.py](policy/live.py) | OpenAI 兼容视觉请求、流式回复和 token 记录。 |
| [variable_policy.py](policy/variable_policy.py) | 可变数量抓取、夹持检查、插入和释放后验收。 |
| [tray_stage_recovery.py](policy/tray_stage_recovery.py) | 分开处理目标盒验收与源盒补看，使用新观测继续操作。 |
| [sensor/](sensor/) | RGB-D 几何定位、手眼标定与左臂控制基础模块。 |

## 回合输出

- `episode.json` 保存原生得分、各盒计数、完整成功标志、视觉验收批数以及 API 调用统计。API 调用未返回 token 数时，查看 `unmetered_calls`，不能把未计量当零消耗。
- `batch_decisions.jsonl` 记录各轮候选、选择和模式。`events.json` 包含控制阶段和补看事件。
- `front.mp4` 是正面相机回放。在线模式的 `api.json` 和 `api_*.jpg` 分别保存调用摘要和实际发给模型的画面。
- 在采用 cgroup v2 配额的共享 Linux 服务器上，可设置 `A3_SHARED_CGROUP=1` 启用内存余量检查。GPU 设备沿用部署环境的 CUDA/EGL 绑定。

仿真器和基础传感控制代码来自 [A3 双臂仿真项目](https://github.com/Eter0109/a3_dual_arm_sim)。版本与来源见 [NOTICE](NOTICE.md) 和 [simulator.lock.json](simulator.lock.json)。
