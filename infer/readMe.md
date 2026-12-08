### 一、 框架核心目标

**核心痛点**：原始 IBISAgent 依赖 Qwen2.5-VL 输出第一轮（Turn-1）坐标点，该点位常出现偏差，导致 SAM2 初始 Mask 完全偏离目标（IoU=0），且后续多轮难以纠正。
**当前目标**：利用具有强大医学视觉先验的 R2-Seg / BiomedParse 替代 Qwen，生成更准的初始 Mask、BBox 或 Center Point，**验证其能否为 IBISAgent 提供更好的 Turn-1 初始化**。

---

### 二、 核心分割流程 (Pipeline)

脚本 (`biomedparse_init_ibis_infer.py`) 的端到端执行逻辑分为以下 7 步：

1. **失败样本过滤**：读取原始基础 Agent 的 `results.json`，强制筛选出完全失败（`IoU = 0`）的困难样本进行靶向测试。
2. **提示词归一化 (Prompt Normalization)**：将 MeCoVQA 数据集中的口语化自然语言（如 "segment the pancreas"）转换为 BiomedParse 能够识别的医学实体标签（如 `["pancreas"]`）。
3. **适用类别筛选 (Category Filtering)**：若开启 `--compatible_only`，系统会主动滤除 BiomedParse 表现不佳的类别（如病灶、脊椎、肠道等），仅保留解剖结构清晰的大器官（如肝、脾、肾、肺）。
4. **视觉模型推理 (BiomedParse Inference)**：输入原图和归一化后的标签，BiomedParse 输出每个候选类别对应的二维概率热力图（Probability Mask）。
5. **连通域提取与打分 (Component Scoring)**：
* 二值化：按设定阈值（默认 `0.5`）将概率图转为二值图。
* 提取：提取所有连通域，并**仅保留最大连通域**。
* 打分：基于平均概率、面积占比、边缘惩罚（贴近图像边缘扣分）计算得分，选出全局最高分作为**最佳候选目标 (Best Candidate)**。


6. **生成 Turn-1 Mask**：根据参数 `--init_mode`，将最佳候选目标转化为最终的第一轮预测掩码（详见第三部分）。
7. **指标计算与保存**：计算预测掩码与 Ground Truth (GT) 的 IoU 和 Dice 指标，保存各阶段的可视化图片及指标 JSON。

---

### 三、 支持的 Turn-1 初始化模式

通过 `--init_mode` 参数控制第一轮掩码的生成方式：

* **模式 1：`biomed_mask`（当前主用）**
* **逻辑**：直接将 BiomedParse 选出的最佳连通域作为 Turn-1 Mask。
* **目的**：验证 BiomedParse 模型自身的零样本医学分割能力。不需要加载 SAM2。


* **模式 2：`sam_box**`
* **逻辑**：提取 BiomedParse 连通域的边界框（BBox），稍微外扩后作为 Prompt 输入给 SAM2，由 SAM2 生成 Mask。
* **目的**：验证“BiomedParse 负责粗定位 + SAM2 负责边界细化”的协同效果。需要配置 `--sam2_path`。


* **模式 3：`sam_point**`
* **逻辑**：提取 BiomedParse 连通域的中心点作为 Positive Point 输入给 SAM2。
* **目的**：对标原始 IBISAgent（Qwen 提供单点），验证 BiomedParse 找点是否比 Qwen 更准。需要配置 `--sam2_path`。



---

### 四、 核心输出结果解析

运行结果保存在 `--output_dir` 目录下，重点关注以下内容：

1. **量化指标 (`results_biomedparse_init.json`)**
* 记录每个样本的 Turn-1 IoU/Dice、选择的中心点和 BBox。
* `__summary__` 字段统计了全局平均 IoU/Dice，以及 `iou_gt_0`、`iou_gt_0_5` 等分段及格率，是**判断模型好坏的核心依据**。


2. **可视化中间件 (`samples/` 目录)**
* `biomedparse_init_prob.png`：模型对目标的原始响应热力图。
* `biomedparse_selected_mask.png`：经过阈值筛选并提取出的最大连通域。
* `turn_1_state.png`：原图与最终 Turn-1 Mask 的叠加图（直观检查分割位置）。


3. **GT 审核日志 (`gt_audit/`)**
* 用于人工排查：当 IoU 极低时，对比预测框与 GT 框，判断是模型分错了，还是数据集 GT 标注存疑（如左右器官歧义）。



---

### 五、 推荐运行命令与实验对照

为了科学评估，建议控制变量跑满三组模式并对比 `mean_iou`：

```bash
# 基础命令：BiomedParse 直出 Mask (需在指定环境下运行)
PYTHONPATH=/share/home/huafuchen01/zl/R2Seg-main:/share/home/huafuchen01/zl/R2Seg-main/detectron2-xyz-main:$PYTHONPATH \
python biomedparse_init_ibis_infer.py \
  --results_json /share/home/huafuchen01/huangwei/XiongYiming/IBISAgent/IBISAgent/infer/results_MeCoVQA_test/results.json \
  --test_json /share/home/huafuchen01/huangwei/XiongYiming/data/MeCoVQA-G+/test.json \
  --data_root /share/home/huafuchen01/huangwei/XiongYiming/data/MeCoVQA-G+ \
  --r2seg_root /share/home/huafuchen01/zl/R2Seg-main \
  --output_dir /share/home/huafuchen01/huangwei/XiongYiming/IBISAgent/results_biomedparse_mask_compatible50 \
  --device cuda:2 \
  --max_samples 50 \
  --compatible_only \
  --init_mode biomed_mask

```

*注：若测试 `sam_box` 或 `sam_point` 模式，请修改 `--init_mode` 并补充 `--sam2_path /path/to/sam2_checkpoint.pt` 参数。*

---

### 六、 现有局限与后续优化方向

当前框架已跑通主流程，但指标受限于以下几个瓶颈，可作为后续改进重点：

1. **连通域选择策略过于简陋**：当前仅提取“最大连通域”，容易导致左右器官混淆或丢失多实例目标。**改进思路**：保留 Top-K 连通域，或引入器官面积先验、位置先验进行综合筛选。
2. **Prompt 与 GT 粒度错配**：用户可能只给 `kidney`，但 GT 只标注了 `left kidney`。**改进思路**：精细化 `norm_prompt` 映射字典，增强对左右方位词的解析。
3. **Turn-1 联合策略升级**：目前仅使用 Box 或 Point 激活 SAM2。**改进思路**：在 `--init_mode` 中新增 `mask_sam` 模式，即将 BiomedParse 的 Mask 直接作为 SAM2 的 Prior Mask 输入，提供更丰富的拓扑信息。