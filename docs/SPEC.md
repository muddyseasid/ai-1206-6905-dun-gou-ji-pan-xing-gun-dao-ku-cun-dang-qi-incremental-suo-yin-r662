# `tbm_cutter_index` 模块契约与数学规格说明

## 1. 数据输入契约与空值哨兵清单

### 1.1 滚刀磨损增量事件 (`CutterWearDelta`)
| 字段 | 类型 | 单位/约束 | 说明 |
|---|---|---|---|
| `cutter_id` | `str` | 非空字符串，保留前导零 | 滚刀编号（如 `"0042-C01"`），禁止转为整数 |
| `event_seq` | `int` | `>= 1` | 车间采集序号 |
| `depot_code` | `str` | 非空字符串 | 机务段/仓库编码（如 `"DEPOT-03"`） |
| `cutter_type` | `str` | `center_twin` / `face_single` / `gage_cutter` | 盘形滚刀安装位型 |
| `ring_diameter_mm` | `float` | `[380.0, 560.0]` | 刀圈外径（mm） |
| `blade_width_mm` | `float` | `[12.0, 32.0]` | 刀刃宽度（mm） |
| `track_radius_mm` | `float` | `[120.0, 4200.0]` | 刀盘安装轨距半径（mm） |
| `wear_mm` | `float` | `[0.0, 45.0]` | 累计径向磨损量（mm） |
| `ucs_mpa` | `float` | `[5.0, 320.0]` | 适配岩石单轴抗压强度（MPa） |
| `quartz_pct` | `float` | `[0.0, 1.0]` | 适配岩体石英含量比例 |
| `cai_abrasivity` | `float` | `[0.1, 6.5]` | 岩石 Cerchar 磨蚀指数 |
| `avail_start` | `int` | Unix 秒，`avail_start < avail_end` | 可调拨档期半开区间起点 `[avail_start, avail_end)` |
| `avail_end` | `int` | Unix 秒 | 可调拨档期半开区间终点 |

### 1.2 空值哨兵与异常隔离原因码
集中定义的空值哨兵集合（不区分大小写）：`{"", "-", "--", "n/a", "na", "null", "none", "未知", "待检", "tbd", "nan", "inf", "-inf"}`。
任何数值字段命中哨兵均不可强转为 `0.0`，必须写入隔离列表并附带对应原因码：
- `NULL_SENTINEL_VALUE`：数值字段命中空值哨兵
- `INVALID_NUMERIC_FORMAT`：非合法浮点数或非有限值（`NaN`/`Inf`）
- `PHYSICAL_RANGE_VIOLATION`：尺寸、磨损或抗压强度超出物理包络区间
- `INVALID_HALF_OPEN_WINDOW`：`avail_start >= avail_end`
- `DUPLICATE_IDEMPOTENT_SKIP`：幂等键与负载摘要均完全一致的重复事件
- `DUPLICATE_KEY_CONFLICT`：同一幂等键 `cutter_id@event_seq#depot_code` 但负载摘要不同

## 2. 检索、校准与评测数学定义

### 2.1 多路召回 RRF 与 IPS 加权
给定词项检索 BM25 得分序列与岩层特征向量余弦相似度序列，先分别按 `(-score, cutter_id)` 降序得到严格排名 $\text{rank}_{\text{bm25}}(d) \ge 1$ 与 $\text{rank}_{\text{vec}}(d) \ge 1$，倒数秩融合得分为：
$$\text{RRF}(d) = \frac{w_{\text{bm25}}}{k + \text{rank}_{\text{bm25}}(d)} + \frac{w_{\text{vec}}}{k + \text{rank}_{\text{vec}}(d)}$$
当启用曝光位置偏置纠偏时，对历史复用位次 $p_d \ge 1$ 施加逆倾向因子 $(p_d)^{\gamma}$，其中 $\gamma \in [0, 1]$，确保尾部高适配滚刀不被头部高频常用刀永久掩盖。

### 2.2 半开检修窗口与墓碑过滤
请求安装窗口 $[r_s, r_e)$ 与滚刀可调拨窗口 $[a_s, a_e)$、检修锁定窗口 $[l_s, l_e)$ 均遵循左闭右开语义：
- 档期覆盖条件：$a_s \le r_s$ 且 $r_e \le a_e$
- 检修冲突条件：$r_s < l_e \land l_s < r_e$；当 $r_s = l_e$ 或 $r_e = l_s$ 时判定为无交集放行。

### 2.3 平移 LogSumExp、批不变标准化与 OOD 自由能
对特征向量 $\mathbf{x} \in \mathbb{R}^6$ 使用预拟合参考统计量 $(\boldsymbol{\mu}_{\text{ref}}, \boldsymbol{\sigma}_{\text{ref}})$ 执行逐样本独立标准化：
$$z_j = \frac{x_j - \mu_{\text{ref},j}}{\sqrt{\sigma_{\text{ref},j}^2 + \varepsilon}}$$
在批处理推理中通过显式掩码 `mask[i] in {0, 1}` 隔离补齐位，绝对禁止跨样本计算批均值/方差，保证单条推理与拼批推理的最大绝对误差 `< 1e-9`。

对类别原始分数 $\mathbf{s} = (s_1, \dots, s_C)$ 与温度系数 $T > 0$，设 $m = \max_c (s_c / T)$：
$$\text{LogSumExp}(\mathbf{s} / T) = m + \ln \sum_{c=1}^{C} \exp\left(\frac{s_c}{T} - m\right), \quad p_c = \frac{\exp(s_c/T - m)}{\sum_{j=1}^{C} \exp(s_j/T - m)}$$
自由能得分 $E(\mathbf{s}) = -T \cdot \text{LogSumExp}(\mathbf{s}/T)$；若 $E(\mathbf{s}) > \tau_E$ 或标准差距离 $\max_j |z_j| > \tau_z$，判定为领域外工单（`REJECT_OOD`）。

### 2.4 空集安全检索评测指标
针对单条查询真值集合 $R$ 与检索返回序列 $H_K$：
- 若 $|R| = 0$ 且 $|H_K| = 0$：标记 `EMPTY_BOTH`，各项指标记 `0.0`，不计入有效均值分母；
- 若 $|R| = 0$ 且 $|H_K| > 0$：标记 `NO_RELEVANT_GT`，Recall/NDCG/MRR 记 `0.0` 并累加 `no_relevant_queries`；
- 若 $|R| > 0$ 且 $|H_K| = 0$：标记 `EMPTY_HITS`，Recall/NDCG/MRR 记 `0.0` 并累加 `empty_hit_queries`（计入可评测查询分母）。
- 有效查询的 $\text{NDCG}@K = \frac{\text{DCG}@K}{\text{IDCG}@K}$，其中 $\text{IDCG}@K > 0$ 由 $|R| > 0$ 保证。

## 3. 乐观锁与配置指纹传播契约
- SQLite WAL 事务使用 `BEGIN IMMEDIATE` 获取写锁，核验 `UPDATE epoch_meta SET active_epoch=?, generation=generation+1, config_hash=? WHERE id=1 AND generation=?`；影响行数为 `0` 时抛出 `StaleGenerationError`（HTTP `409`）。
- 策略配置指纹 `config_hash` 为政策关键参数规范 JSON 的 SHA-256 前 16 位十六进制串。切换/回滚或策略变更后，同步更新 `module_cache_state` 并失效下游模块内存缓存。
