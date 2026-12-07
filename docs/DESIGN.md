# 盾构机盘形滚刀库存档期增量索引发布与故障撤单回滚设计文档

## 1. 项目定位与核心目标
- **应用领域**：AI/ML - 搜索与推荐（索引增量发布与撤单回滚）
- **工程定位**：面向地铁盾构机务滚刀库存与换刀档期的增量索引发布、在线多路检索与故障回滚引擎，基于 SQLite WAL 事务版本表与原子 JSON 快照实现世代视图一致切换。
- **目标场景**：地铁盾构机务工程师与备件调度员在连续掘进换刀作业期间，接收来自车间探伤台账的刃环磨损增量流，构建按刀盘轨距、刃宽与岩石单轴抗压强度分段组织的倒排与特征索引；当发生偏磨、崩刃或轴承密封漏油故障时，立即签发撤单墓碑并原子回滚至上一稳定世代。

## 2. 系统模块划分与调用入口
| 子系统模块 | 核心职责 | 对外入口 | 核心实现 | 测试套件 |
|---|---|---|---|---|
| `cutter_delta_intake` | 滚刀磨损增量清洗、前导零保形、空值哨兵拦截与幂等冲突隔离 | `CLI intake` / `POST /api/intake/clean` | `src/tbm_cutter_index/cutter_delta_intake/` | `tests/test_cutter_delta_intake.py` |
| `track_ring_inv_idx` | 刀盘轨距/刃宽/岩石抗压倒排段构建、Upsert 增量合并与配置缓存校验 | `POST /api/index/stage` | `src/tbm_cutter_index/track_ring_inv_idx/` | `tests/test_track_ring_inv_idx.py` |
| `spall_abort_tombstone` | 偏磨/崩刃/密封漏油墓碑标记、半开检修窗口过滤与回滚恢复 | `CLI abort` / `POST /api/tombstone/abort` | `src/tbm_cutter_index/spall_abort_tombstone/` | `tests/test_spall_abort_tombstone.py` |
| `cutter_window_match` | BM25 + 岩层向量余弦 RRF 融合召回与半开档期窗口过滤 | `CLI search` / `POST /api/search/cutters` | `src/tbm_cutter_index/cutter_window_match/` | `tests/test_cutter_window_match.py` |
| `ring_life_scorer` | 平移 LogSumExp 温度校准、批不变性评分与领域外工单自由能拒识 | `POST /api/score/ring-life` | `src/tbm_cutter_index/ring_life_scorer/` | `tests/test_ring_life_scorer.py` |
| `cutter_epoch_switch` | SQLite WAL 乐观锁世代切换/回滚与跨模块配置指纹失效传播 | `CLI publish` / `POST /api/epoch/switch` | `src/tbm_cutter_index/cutter_epoch_switch/` | `tests/test_cutter_epoch_switch.py` |
| `tbm_index_journal` | 哈希链审计凭证台账记录、摘要缓存与原子 JSON 替换导出 | `GET /api/journal/entries` / `POST /api/journal/export` | `src/tbm_cutter_index/tbm_index_journal/` | `tests/test_tbm_index_journal.py` |
| `cutter_hit_metrics` | 离线召回率、MRR、NDCG 与校准桶分片统计（空集安全保护） | `CLI eval` / `POST /api/eval/metrics` | `src/tbm_cutter_index/cutter_hit_metrics/` | `tests/test_cutter_hit_metrics.py` |

## 3. 关键边界条件与防错设计
| 边界场景 | 潜在风险 | 本项目设计策略 | 代码实现 | 验证测试 |
|---|---|---|---|---|
| 检修锁定与可预约档期边界重合 | 闭区间判定导致同一时刻被重复归属或漏放行 | 统一采用左闭右开半开区间 `[start, end)` 与严格区间交集判定 | `src/tbm_cutter_index/spall_abort_tombstone/service.py` | `tests/test_spall_abort_tombstone.py::TestSpallAbortTombstone::test_half_open_maintenance_window_boundary` |
| 并发发版/回滚窗口写入竞争 | 滞后请求无条件覆盖较新世代指针 | SQLite WAL `BEGIN IMMEDIATE` 校验 `expected_generation`，不匹配即回滚并拒绝 | `src/tbm_cutter_index/cutter_epoch_switch/service.py` | `tests/test_cutter_epoch_switch.py::TestCutterEpochSwitch::test_stale_generation_switch_rejected` |
| 极端岩石抗压与磨损异常放大原始 Logits | 直接 `exp(x)` 上溢为 `inf`/`nan` 或下溢成 `0/0` | 减局部最大值 `max(logits)` 的平移 LogSumExp 与在线 Softmax 重缩放 | `src/tbm_cutter_index/ring_life_scorer/service.py` | `tests/test_ring_life_scorer.py::TestRingLifeScorer::test_extreme_logits_logsumexp_stability` |
| 无相关真值或零命中检索查询评测 | 朴素 `hits / len(rel)` 与 `dcg / idcg` 触发除零异常 | 区分四类切片状态，返回 `0.0` 并单独统计空集分母数 | `src/tbm_cutter_index/cutter_hit_metrics/service.py` | `tests/test_cutter_hit_metrics.py::TestCutterHitMetrics::test_empty_hits_and_all_negative_no_div_zero` |
| 异常地层超压/超磨蚀或非标刀盘尺寸输入 | 未校准模型给出高置信放行 | 温度缩放校准配合自由能阈值与马氏/标准差 Z 距离双门限拒识 | `src/tbm_cutter_index/ring_life_scorer/service.py` | `tests/test_ring_life_scorer.py::TestRingLifeScorer::test_ood_work_order_rejected_and_ece_improves` |
| BM25 词项分与岩层余弦相似度量纲悬殊 | 直接相加被单路尺度垄断且受首屏位置偏差干扰 | 采用尺度无关的 RRF 秩融合与基于曝光位次的 IPS 逆倾向加权 | `src/tbm_cutter_index/cutter_window_match/service.py` | `tests/test_cutter_window_match.py::TestCutterWindowMatch::test_rrf_scale_invariance_and_ips_debias` |
| 单条工单评分与补齐拼批评分结果漂移 | 批内均值方差污染导致同一样本在不同批次得分改变 | 锁定预拟合参考均值/方差并对批内无效槽位做显式掩码隔离 | `src/tbm_cutter_index/ring_life_scorer/service.py` | `tests/test_ring_life_scorer.py::TestRingLifeScorer::test_batch_invariance_single_vs_padded_batch` |
| 策略参数更新或回滚后下游继续命中旧缓存 | 新旧索引段、召回参数与导出摘要错配 | 基于 `config_hash` 的级联失效注册与缓存键强校验，失配即强制重建 | `src/tbm_cutter_index/cutter_epoch_switch/service.py` | `tests/test_cutter_epoch_switch.py::TestCutterEpochSwitch::test_config_hash_invalidates_downstream_caches` |

## 4. 核心一致性与工程不变式
- **世代单调与传播一致性**：`epoch_meta.generation` 严格单调递增（每次切换或回滚加 1）；`config_hash` 由策略参数摘要计算得出，变更时同步写入 `module_cache_state` 并广播失效 `track_ring_inv_idx`、`cutter_window_match` 与 `tbm_index_journal` 缓存，防止跨世代混读。
- **幂等与确定性重放**：同一 `(cutter_id, event_seq, depot_code)` 若负载摘要一致则幂等跳过并计数；若负载摘要冲突则进入隔离区并标注 `DUPLICATE_KEY_CONFLICT`。所有排序均以确定性二次键 `cutter_id` 收敛。
- **故障安全隔离语义**：严重机械故障（`SEAL_OIL_LEAK`、`HUB_CRACK`、`BEARING_SEIZE`）标记为安全锁定墓碑，在世代回滚时仍保持阻断状态直至机务复检（`record_reinspection(passed=True)`，须刀号与故障码精确对应）通过；复检失败或故障不匹配均不得解禁。
- **回滚裁决与多窗生效**：回滚沿 `parent_epoch` 链解析被跳过的全部世代，跳过代的普通撤单一律撤销并恢复档期；同一代同一故障的多个半开检修窗以 `window_id` 独立保留、逐窗过滤。目标代索引中找不到锁定刀时，安全锁按 `RETAINED_ORPHAN_SAFETY_LOCK`  fail-closed 保留并列入台账 `orphaned_locks`/`affected_cutter_ids`，绝不因归属未清而删锁（避免放出重新入库的故障刀）；全部逐窗裁决写入哈希链 `ROLLBACK` 台账。
- **切换失败即原版检索**：世代 CAS 是回滚提交点，墓碑裁决与缓存失效均在 CAS 成功之后执行；`StaleGenerationError`/缺失目标快照时不触碰墓碑与检索缓存，在线检索保持回滚前原版结果。

## 5. 当前范围与运行边界
- 纯 Python 3.11 标准库离线自足运行，使用内置 SQLite WAL 与标准库 `ThreadingHTTPServer`，不依赖任何第三方 Python 包或外部网络权重服务。
- 已知非目标范围：不包含跨机房分布式共识（如 Raft）或 GPU 张量并发推理；单机多进程并发写入通过 SQLite WAL `BEGIN IMMEDIATE` 锁串行化协调。
