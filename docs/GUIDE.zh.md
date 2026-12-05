# uLM-28M 学习指南：训练、优化、部署

这份指南把大模型开发的整条流水线拆成五段：**运行 → 训练 → 评测 → 优化 → 部署**，每一段都对应仓库里的一个文件夹和几条命令。
建议边读边跑：所有命令都在仓库根目录、`conda activate ulm` 之后执行。

```
定目标 → 数据 → 分词器 → 模型结构 → 预训练 → 指令微调(SFT) → 评测 → 格式转换/推理优化 → 部署
                                                         ↑                                   │
                                                         └──── 评测和部署的结果，决定下一轮改什么 ────┘
```

开发的原则只有一条：**先有基线，一次只改一处，改完马上复测。**

---

## 1. 先定目标：uLM 要优化的是什么

uLM-28M 不负责把问题答完整，它只负责**马上说出前 4–8 个词**，再由大模型接着往下说（见 `deploy/collab_demo.py`）。
所以它的指标是：

- 开头出现得多快（首个 token、8 个词的耗时）；
- 开头够不够通顺、方向对不对，能不能让大模型顺着接下去。

单独答题的分数不是重点：论文里它零样本平均只有 0.390，ARC-Challenge 0.252，接近四选一的随机水平，这是预期之内的。
**目标决定了后面每一步怎么优化**：如果把它当聊天机器人去追准确率，方向就错了。

---

## 2. 模型长什么样

代码：`ulm/common.py` 的 `llama_config()`（训练用的标准 Llama 写法），以及官方实现 `models/uLM-28M/modeling_swen.py`（813 行）。

一次前向计算：

```
token id → 词嵌入（查表 12,288 × 512）
         → 8 个相同的层，每层：RMSNorm → 注意力 → 残差相加 → RMSNorm → 前馈网络 → 残差相加
         → 最后一层 RMSNorm → 输出头（和词嵌入共用同一张表）→ 12,288 个词各自的打分（logits）
```

参数都花在哪里（加起来正好是 28,844,544）：

| 部分 | 计算 | 参数量 | 占比 |
| --- | --- | --- | --- |
| 词嵌入（输出头共用） | 12,288 × 512 | 6,291,456 | 22% |
| 注意力：q、o 各 512×512；k、v 各 512×128 | 8 层 × 655,360 | 5,242,880 | 18% |
| 前馈网络（SwiGLU）：3 × 512 × 1,408 | 8 层 × 2,162,688 | 17,301,504 | 60% |
| RMSNorm | 17 × 512 | 8,704 | <0.1% |

几个关键设计：

- **分组查询注意力（GQA）**：8 个查询头共用 2 组键/值（`num_key_value_heads=2`）。k、v 只有 q 的四分之一大，推理时的 KV 缓存也小 4 倍。
- **旋转位置编码（RoPE，底数 1e6）**：把“第几个位置”转进 q 和 k 里，见 `modeling_swen.py` 的 `apply_rotary_pos_emb`。
- **因果遮罩**：每个位置只能看见它之前的 token，这是“预测下一个词”的前提。
- **共享词嵌入**：输入查表和输出打分用同一张 12,288 × 512 的表，省下 630 万个参数。

论文的五个尺寸（`train/train.py --variant`）参数量与论文完全一致：512-8（28.84M）、384-8（17.11M）、256-16（14.43M）、384-16（29.50M）、256-8（8.79M）。

> 小发现：这个结构和 Llama 一模一样，所以 `models/uLM-28M` 和 `models/uLM-28M-llama` 的权重文件**逐字节相同**，
> 转换只换了 `config.json`。这也是本仓库能直接用标准 `LlamaForCausalLM` 训练和部署的原因。

---

## 3. 推理：模型怎么一个词一个词地说话

代码：`ulm/generate.py`（不到 80 行，就是全部推理过程）。

1. **套聊天模板**（`encode`）：问题变成
   `<|im_start|>system\nYou are a helpful assistant<|im_end|>\n<|im_start|>user\n问题<|im_end|>\n<|im_start|>assistant\n`。
   模板见 `models/*/chat_template.jinja`。训练时用什么格式，推理时就必须用什么格式。
2. **分词**：文字 → token id（12,288 个词的 BPE 词表）。
3. **循环生成**（`generate`）：
   - 把 token 送进模型，得到最后一个位置的 logits；
   - **选下一个词**（`pick`）：贪心（取最大）用于测试；采样先除以温度 0.5，再在累积概率 0.9 以内的候选里抽（top-p）；
   - **KV 缓存**：`past_key_values` 保存之前所有 token 的 k、v，下一步只需要算 1 个新 token；
   - 停止条件：生成 `<|im_end|>`（id 2）、凑够 8 个词，或者达到 32 个 token。

动手：

```bash
python inference/ulm_run.py check                          # 贪心回答必须与模型卡逐 token 一致
python inference/ulm_run.py ask "How do vaccines work?"    # 采样，8 个词的开头 + 耗时
python inference/ulm_run.py bench 20                       # 延迟基线：首个 token、8 个词各要多久
```

---

## 4. 训练：模型怎么学会这些参数

### 4.1 学习目标只有一个：猜下一个 token

`train/train.py` 的 `TokenData.batch` 把每条数据变成输入 `x` 和目标 `y`，`y` 就是 `x` 整体左移一位。
损失是每个位置“猜下一个 token”的交叉熵（`loss_sum`）。不该计入损失的位置标成 `-100`：

- 补齐长度用的填充；
- SFT 时，system 和 user 部分（模型不需要学会“说用户的话”，只学怎么回答）。

### 4.2 数据准备（`train/prepare_data.py`）

1. 读入各种格式的对话（OpenAI、ShareGPT、Alpaca、UltraChat、MOSS），统一成 user/assistant 轮次；
2. 过滤：只留英文（词表是英文为主），去重；
3. 套聊天模板、分词，超长的对话按轮次切开（每段都重新带上 system 开头）；
4. `--mask` 时额外记录哪些 token 属于助手回复；
5. 写出 `tokens.bin`（uint16）、`index.npy`（每条的起点）、`mask.bin`、`val/`（验证集）和 `meta.json`（统计）。

自己的数据：每行一个对话，格式见 `train/examples/my_chats.jsonl`：

```json
{"messages": [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]}
```

### 4.3 训练循环（`train/train.py` 的 `while step < total`）

每一步：

1. 取一个全局批次（默认 64 条），拆成若干微批次（`--micro_batch`，显存不够就调小，结果不变）；
2. 前向 → 损失 → 反向传播，梯度在微批次之间累加；
3. 梯度裁剪到 1.0（防止偶发的大梯度把训练带偏）；
4. AdamW 更新参数（betas 0.9/0.95，权重衰减 0.1）；
5. 学习率按 `ulm/common.py` 的 `lr_at`：前 2% 的步数线性预热，然后余弦下降到峰值的 10%；
6. 定期记录日志、算验证集损失、保存 `last/`（中断后用同一条命令重跑就能续训）。

GPU 上默认用 bf16 自动混合精度，速度快、显存减半。

### 4.4 预训练、SFT、微调：同一套代码，三处不同

| | 预训练 | 指令微调（SFT） | 用自己的数据微调 |
| --- | --- | --- | --- |
| 数据 | 1.485B tokens 的对话（UltraChat、MOSS、LinkSoul） | Magpie，323M tokens | 你的对话，几十到几万条 |
| 哪些位置算损失 | 全部 | 只算助手回复 | 只算助手回复 |
| 起点 | 随机初始化 | 预训练的结果 | 已发布的 uLM-28M |
| 学习率 / 长度 | 5e-4 / 1024 | 1e-4 / 512 | 建议 5e-5 / 512（数据少，步子要小） |
| 时间（DGX Spark，粗估） | 约一天 | 几个小时 | 几分钟到一小时 |

```bash
# 用自己的数据微调（例子数据只有 32 条，只用来演示流程）
python train/prepare_data.py --out data/sft_mine --max_len 512 --mask --val_size 20 --source mine=train/examples
python train/train.py --data data/sft_mine --out runs/mine --init models/uLM-28M-llama \
    --lr 5e-5 --seq 512 --loss_on assistant --batch 16 --micro_batch 8
python inference/ulm_run.py chat --model-dir runs/mine/final
```

### 4.5 怎么看训练日志（`runs/*/log.jsonl`）

| 字段 | 含义 | 正常的样子 |
| --- | --- | --- |
| `loss` | 训练损失 | 从头训练时从 ln(12,288) ≈ 9.4 开始，持续下降 |
| `val_loss` / `val_ppl` | 验证集损失 / 困惑度 | 跟着下降；训练损失降而验证损失升 = 过拟合 |
| `lr` | 当前学习率 | 先升后降 |
| `grad_norm` | 梯度大小 | 前期大，逐渐变小；突然暴涨要警惕 |
| `tok_per_s` | 每秒处理的 token | 衡量训练速度，用来估算总时间 |

常见问题：显存不够（`Killed` / OOM）→ 调小 `--micro_batch`；损失不降 → 学习率可能太大或数据格式不对（用 `prepare_data.py --inspect` 看看）。

---

## 5. 评测：两类指标都要看

1. **质量**：`eval/zero_shot.py` 跑论文的五个零样本基准（需要 `pip install lm-eval==0.4.13`）。

   | 尺寸 | HellaSwag | PIQA | BoolQ | ARC-C | OBQA | 平均 |
   | --- | --- | --- | --- | --- | --- | --- |
   | 512-8（论文） | 0.285 | 0.572 | 0.598 | 0.252 | 0.242 | 0.390 |

2. **系统**：`inference/ulm_run.py bench` 测延迟；`check` 做回归测试（只对未改动的模型适用）。

任何一次修改（训练、量化、换格式），两类指标都复测一遍，再决定留不留。

---

## 6. 优化：三类，别混在一起

| 类别 | 改的是什么 | 例子 | 代价 |
| --- | --- | --- | --- |
| 质量优化 | 模型“说什么” | 换数据、微调、蒸馏大模型的回答 | 要重新训练 |
| 效率优化 | 多快、多大 | bf16、量化、KV 缓存、编译、批处理 | 可能悄悄改变回答 |
| 系统优化 | 怎么分工 | 本地说开头、云端接着说；开头取几个词 | 要设计整个系统 |

uLM 这篇论文真正的贡献在**系统优化**这一层。

效率优化的实测（`optimize/benchmark.py`，云端 CPU 4 线程，10 个问题，贪心生成 12 个 token）：

| 版本 | 大小 | 12 个 token 用时 | 与 fp32 回答相同 |
| --- | --- | --- | --- |
| fp32 | 115.4 MB | 179 ms | 10/10 |
| bf16 | 57.7 MB | 193 ms（CPU 上不更快；GPU 上会快） | 10/10 |
| int8（动态量化） | 54.1 MB | 134 ms | 2/10 |

结论：**每做一次效率优化都要复测质量**；对这么小的模型，8 位量化已经会改变措辞。在你要部署的设备上重新跑：

```bash
python optimize/benchmark.py              # GPU：fp32 和 bf16
python optimize/benchmark.py --device cpu # CPU：再加上 int8
```

其他可以试的效率优化：`torch.compile`（`train.py --compile` 用于训练）、更短的开头（`--words 4`）、
官方代码手写的注意力换成 PyTorch 的融合算子（Llama 版本已默认使用）。

---

## 7. 部署

1. **用 Llama 格式**（`models/uLM-28M-llama`，由 `optimize/convert_to_llama.py` 生成）：不需要自定义代码，
   transformers、vLLM、llama.cpp/Ollama（转 GGUF）、ONNX、ExecuTorch（手机）都支持 Llama 结构。
2. **论文的部署方式**（`deploy/collab_demo.py`）：本地 uLM 先输出开头，大模型（默认本机 Ollama，任何 OpenAI 兼容接口都行）
   接着往下写，提示词与作者的演示程序一致。脚本会打印两边的延迟，让你直观看到“抢先开口”的效果：

   ```bash
   ollama-start                                                       # 先启动 Ollama
   python deploy/collab_demo.py "How do vaccines work?"               # 默认大模型 qwen2.5:7b-instruct
   python deploy/collab_demo.py --big-model qwen2.5:32b-instruct --chat
   ```

3. **网页聊天框**（`deploy/chat_app.py` + `deploy/chat.html`）：同样的协作方式，做成浏览器里的聊天界面。
   绿色高亮的是本机 uLM 说出的开头，后面是大模型的续写，每条回答下面显示两边的耗时；右上角可切换“只用 uLM”。

   ```bash
   python deploy/chat_app.py                                  # 在 Spark 上启动，监听 127.0.0.1:7860
   ssh -J jumper-server-linux -L 7860:127.0.0.1:7860 target-server-DGX
   # 在 Mac 上另开一个终端：把 Spark 的 7860 端口转发到 Mac，然后用浏览器打开 http://127.0.0.1:7860
   ```

   它是怎么写的（三层，各管一件事）：
   - **浏览器**（`chat.html`）：保存对话历史，把消息 POST 到 `/api/chat`，边收边显示；
   - **服务器**（`chat_app.py`，只用 Python 标准库）：先用 uLM 生成开头并立刻发回，再把“接着这个开头往下写”的请求转给大模型，
     收到一段转发一段；
   - **流式传输**：用 server-sent events，每个事件一行 `event:` 加一行 `data:`（`opening`、`delta`、`done`、`error`）。

4. **还没做的**：uLM 本身转 GGUF 放进 Ollama、手机端（ExecuTorch）、vLLM 批量服务。

---

## 8. 建议的练习顺序

1. `ulm_run.py check` 跑通，读懂 `ulm/generate.py`；
2. `ulm_run.py bench` 和 `eval/zero_shot.py` 建立基线；
3. `optimize/benchmark.py` 看效率优化的代价；
4. 用自己的数据微调（4.4 的命令），复测；
5. 用最小的 256-8 从头完整训练一遍（`--variant 256-8 --scale_steps`），再训 512-8；
6. `deploy/collab_demo.py` 体验本地加云端协作，再尝试其他部署方式。

## 9. 文件速查

| 想了解 | 看这里 |
| --- | --- |
| 模型结构 | `models/uLM-28M/modeling_swen.py`、`ulm/common.py` |
| 推理过程 | `ulm/generate.py` |
| 数据怎么变成 token | `train/prepare_data.py` |
| 训练循环、损失、学习率 | `train/train.py`、`ulm/common.py` 的 `lr_at` |
| 评测 | `eval/zero_shot.py` |
| 格式转换、效率优化 | `optimize/` |
| 部署 | `deploy/collab_demo.py`、`deploy/chat_app.py`、`deploy/chat.html` |
