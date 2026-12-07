> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# 盾构机盘形滚刀库存档期增量索引发布与故障撤单回滚引擎 (`tbm_cutter_index`)

面向地铁盾构机务段与维保调度系统的纯 Python 3.11 标准库后端服务，负责盘形滚刀（中心双联滚刀、正面单刃滚刀、边缘刮/滚刀）刃环磨损增量流清洗、刀盘轨距与岩层抗压倒排分段索引构建、偏磨崩刃/密封漏油撤单墓碑与世代回滚、多路召回 RRF 融合与半开档期窗口过滤、批不变性寿命置信校准与领域外工单拒识、以及检索命中离线评测与台账导出。

## 目录结构

```text
.
├── configs/
│   ├── tbm_index_policy.json       # BM25/RRF/校准/OOD/物理限值策略配置
│   └── rock_strata_profiles.json   # 典型地铁地层抗压与耐磨参数档案
├── docs/
│   ├── DESIGN.md                   # 系统模块划分、防错策略与工程不变式
│   └── SPEC.md                     # 数据契约、数学公式、错误码与接口规格
├── sample_data/
│   ├── cutter_wear_deltas.json     # 含正常流、幂等重放、冲突键、空值哨兵与越界脏数据
│   ├── spall_abort_events.json     # 偏磨/崩刃/密封漏油撤单与半开检修锁定窗样例
│   └── tbm_search_queries.json     # 正常地层检索、窗口边界、OOD 拒识与评测真值集
├── src/tbm_cutter_index/
│   ├── wal_db.py                   # SQLite WAL 持久化与 BEGIN IMMEDIATE 乐观锁存储
│   ├── coordinator.py              # 跨模块业务编排器
│   ├── http_service.py             # 标准库 ThreadingHTTPServer JSON API 路由
│   ├── cli.py                      # argparse 命令行入口
│   ├── cutter_delta_intake/        # 增量流清洗、哨兵检测与幂等去重隔离
│   ├── track_ring_inv_idx/         # 刀盘轨距/刃宽/抗压倒排段构建与增量合并
│   ├── spall_abort_tombstone/      # 崩刃撤单墓碑、半开检修窗与回滚恢复
│   ├── cutter_window_match/        # BM25 + 岩层向量 RRF 多路召回与档期过滤
│   ├── ring_life_scorer/           # 平移 LogSumExp 校准、批不变评分与 OOD 拒识
│   ├── cutter_epoch_switch/        # 世代原子切换/回滚与 config_hash 失效传播
│   ├── tbm_index_journal/          # 哈希链审计台账与原子 JSON 快照导出
│   └── cutter_hit_metrics/         # Recall@K / NDCG@K / MRR 与空集安全评测
└── tests/                          # 8 个独立模块单元测试 + 端到端回归测试
```

## 快速启动与验证

本工程仅使用 Python 3.11 标准库，无需安装任何第三方依赖。

### 1. 运行全套单元测试

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v
```

### 2. CLI 演练正常链路与退化场景

```bash
# 正常增量入库、建段发布、多路召回、校准打分、评测与台账导出
PYTHONPATH=src python3 -m tbm_cutter_index.cli demo --data-dir sample_data

# 脏数据隔离、冲突拒绝、崩刃撤单回滚、OOD 拒识与空集评测保护
PYTHONPATH=src python3 -m tbm_cutter_index.cli degraded --data-dir sample_data
```

回滚裁决支持跳过代次的普通撤单撤销、同代同故障多检修窗逐窗生效、渗油等安全锁凭对应故障复检通过解禁，以及目标代找不到锁定刀时的孤儿锁 fail-closed 保留；裁决结果（含 `affected_cutter_ids` 受影响刀号与逐窗 `decisions`）写入 `ROLLBACK` 哈希链台账并随 `/api/epoch/rollback` 响应返回。复检登记：

```bash
PYTHONPATH=src python3 -m tbm_cutter_index.cli reinspect \
  --db-path /tmp/tbm_cutter_index.sqlite3 \
  --cutter-id 0042-F05 --fault-code SEAL_OIL_LEAK --result passed \
  --inspector INSPECTOR-WANG --note "更换浮动密封复检合格"
# HTTP: POST /api/tombstone/reinspect （别名 /api/tombstone/reinspection）
#       GET  /api/tombstones
```

世代切换 CAS 失败（`409 STALE_GENERATION_CONFLICT`）时不改动墓碑与检索缓存，原版检索保持可用。

### 3. 启动 HTTP 服务（默认端口 `8000`，Compose 映射 `19405:8000`）

```bash
PYTHONPATH=src python3 -m tbm_cutter_index.cli serve --host 0.0.0.0 --port 8000
# 检查健康状态与路由清单
curl -s http://127.0.0.1:8000/healthz
curl -s http://127.0.0.1:8000/routes
```

### 4. 容器构建与运行

```bash
docker compose up --build -d
curl -s http://127.0.0.1:19405/healthz
docker compose down --remove-orphans
```
