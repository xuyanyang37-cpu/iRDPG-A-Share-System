# iRDPG A-Share System

**Version: 1.0.1 — research prototype**

面向沪深北 A 股的量化研究工程，覆盖数据特征、共享时序编码、组合决策、回测、风险控制、模型候选评估和模拟订单台账。

> **算法与实盘边界：** 原 v1.0.1 训练入口是 recurrent-window DDPG 风格基线。新增的 src/irdpg/rl/irdpg_agent.py 是独立的 iRDPG 算法研究实现，包含循环 Actor-Critic、示范行为克隆、可选 Q-filter、目标网络和 episode 优先回放；它尚未完成原论文数据/环境/奖励的逐项复现实验。当前回测为简化周期回测，不是交易所撮合引擎。模拟券商只写本地订单记录，不连接任何真实券商。项目不保证盈利。

## v1.0.1 内容

- CSV 数据契约校验与按时间排序
- 基于历史 OHLCV 的技术特征计算
- GRU + Multi-Head Attention 共享资产编码器
- 组合 Actor、Critic 与 CPU Replay Buffer
- 组合环境：交易成本、滑点、持仓数和单票权重限制
- 独立回测引擎：净值、收益、波动率、近似 Sharpe、最大回撤
- 风险管理器：单票/持仓数/总敞口限制、日亏损和回撤熔断
- 模型候选评估、晋级记录与 Champion 元数据回滚目标
- 本地模拟订单台账（不会发送真实订单）
- 单元测试基础

## 目录

\`\`\`
config.yaml
requirements.txt
pytest.ini
src/irdpg/
  config.py
  data/schema.py
  features/technical.py
  models/networks.py
  rl/replay_buffer.py
  env/portfolio_env.py
  backtest/engine.py
  risk/controls.py
  evolution/manager.py
  trading/paper_broker.py
  train.py
tests/
\`\`\`

## 安装

Python 3.10/3.11：

\`\`\`bash
python -m venv .venv
# Windows
.venv\\Scripts\\activate
# Linux/macOS
source .venv/bin/activate
pip install -r requirements.txt
\`\`\`

## 数据格式与训练

训练 CSV 每行代表一个股票在一个时间点的特征与下一期收益，至少包含：

- \`date\`：观测时点
- \`symbol\`：股票代码
- \`next_return\`：从该观测时点之后开始计算的下一周期收益率
- \`config.yaml\` 的 \`feature_columns\` 所列特征

\`\`\`bash
python -m src.irdpg.train --data data/train.csv --config config.yaml
\`\`\`

注意：当前训练窗口构造器使用 CSV 全区间共同股票池，保证资产维度固定，但会带来幸存者偏差风险。正式全市场训练需要按日期维护 point-in-time 股票池、退市样本、资产掩码和行业分类版本。训练脚本是研究基线，不是完整 iRDPG 论文复现。

## 技术特征

\`add_technical_features(frame)\` 接收 \`date,symbol,close,volume\`（可选 turnover），计算 ret_1/5/20、20期波动率、均线偏离和成交量 Z 分数。特征只使用当前及历史行；调用方仍需保证输入数据本身没有未来信息。

## 回测与风险控制

\`src.irdpg.backtest.engine.run_backtest\` 接收二维目标权重和对齐的未来收益。它使用简化佣金、卖出印花税和滑点假设。实际费率、过户费、交易时段、涨跌停、停牌、ST、T+1、最小交易单位、成交量冲击、复权和公司行为必须根据市场与券商规则补齐。

\`RiskManager\` 提供组合权重约束与账户熔断；调用方必须在每次下单前执行风控，并在账户净值变化后更新风控状态。

## 模型进化

\`EvolutionManager\` 根据样本外回测指标和压力测试标记记录候选模型，满足门槛时更新 Champion 元数据。它不会自动部署模型，更不会连接实盘。晋级门槛应基于多段滚动样本外结果，而不是单次回测。

## 模拟盘

\`PaperBroker\` 仅将模拟订单写入 JSONL 文件，不具备真实成交回报、撤单、资金冻结或券商连接能力。

## 测试

\`\`\`bash
pytest -q
\`\`\`

## 数据源接入路线

优先接入获得授权的券商行情接口。AKShare/Tushare 可作为研究数据补充，但需核实接口字段、更新频率、调用限制和授权范围。五档盘口/逐笔数据通常需要 Level-2 或券商授权。“主力资金流向”属于基于成交数据的估算，不是交易所提供的主力账户身份字段。

## iRDPG 算法实现（新增研究模块）

论文定义的 iRDPG 是 imitative Recurrent Deterministic Policy Gradient，不是 PPO。当前新增文件：

- src/irdpg/rl/irdpg_agent.py：GRU Actor/Critic、target 网络、OU 探索、确定性策略梯度、BC 损失与可选 Q-filter。
- src/irdpg/rl/irdpg_replay.py：按完整 episode 存储并采样连续序列的优先回放，示范 episode 受保护。
- src/irdpg/rl/irdpg_trainer.py：先收集 Dual Thrust 示范并预训练，再进行 off-policy rollout；示范动作与 BC 标签可分离。
- src/irdpg/rewards/differential_sharpe.py：按论文公式计算差分夏普奖励。
- src/irdpg/experts/dual_thrust.py：Dual Thrust 长仓/现金示范及仅用于训练标签的 hindsight 专家目标。
- src/irdpg/env/ashare_portfolio_env.py：A 股日线环境，含 T+1、100 股整手、停牌/涨跌停锁单掩码及费用参数。
- src/irdpg/evaluation/walk_forward.py：扩展窗口样本外切分和绩效指标。
- examples/train_ashare_irdpg.py：单次时间切分训练与样本外比较。
- examples/walk_forward_ashare.py：滚动样本外 iRDPG 与等权再平衡基准比较。
- tests/test_irdpg_core.py、tests/test_irdpg_research_modules.py、tests/test_ashare_env.py：算法、奖励、专家标签和 A 股环境测试。

运行测试：

    pytest -q tests/test_irdpg_core.py

算法论文：Liu et al., “Adaptive Quantitative Trading: An Imitative Deep Reinforcement Learning Approach”, AAAI 2020。
作者公开代码：https://github.com/nctu-dcs-lab/iRDPG-for-Quantitative-Trading-on-Stock-Index-Futures

重要：这是对核心机制的 PyTorch 重实现和 A 股组合动作接口适配，不是作者原始期货实验的 bit-for-bit 复现。原文 Dual Thrust 专家策略、期货数据、差分夏普奖励、原始撮合环境和超参数协议尚未全部移植。必须完成 A 股专家策略、严格环境、滚动样本外实验和结果对照后，才能称为 A 股实验复现。

## v1.0.2 后续开发清单

1. A股交易日历、复权和 point-in-time 股票池。
2. 变长资产池 + mask，避免全区间共同股票池造成幸存者偏差。
3. 严格对齐的分钟级事件驱动撮合与 T+1/涨跌停/停牌规则。
4. 与论文原实现逐项做数值对照：优先级/重要性权重细节、burn-in hidden-state 扫描、原始 DSR 奖励和专家策略预处理仍需补齐与验证。
5. 滚动训练/验证/测试、压力测试和统计显著性报告。
6. 授权行情/Level-2 与券商模拟接口适配。
7. 监控、审计日志、密钥管理、限频和人工审批工作流。

## 风险提示

先做历史回测，再做模拟盘；未经充分验证不要连接实盘。程序化交易应遵守交易所、券商及所在地法律法规。任何模型都可能亏损。本项目仅供软件开发与量化研究，不构成投资建议。


### 论文机制与 A 股适配（研究模块）

论文原版的两类模仿学习信号不是同一个东西：

1. **Demonstration Buffer**：由 Dual Thrust 策略生成完整专家轨迹，先写入 replay，并在智能体探索前进行预训练。
2. **Behavior Cloning**：论文另外使用 hindsight intraday-greedy 专家标签；当 Q(h, expert) > Q(h, actor) 时才启用 Q-filter BC 损失。训练器将 expert_policy（示范轨迹动作）和 behavior_cloning_policy（BC 监督标签）分开。
3. **优先级**：按论文 Eq. (10) 使用 episode 平均 TD 误差与 actor 对动作的梯度幅度组合，并对示范 episode 加 epsilon_D bonus；采样使用重要性权重。
4. **奖励**：用账户净收益更新指数矩估计，并将 differential Sharpe ratio 作为 RL reward；净收益和 DSR reward 分开记录。
5. **循环状态**：默认采样完整 episode，从 episode 起点重建 GRU hidden state；若显式传入正的 sequence_length，则只取 episode 前缀以节约内存，不能随机截取中段后假设 hidden state 完整。

论文 BC 的 hindsight 标签依赖已完成的盘中 bar 序列，因此只允许作为训练监督标签，不能作为实时观察特征或上线信号。hindsight_intraday_expert 可对一个交易时段的分钟 OHLC 序列标记最低价做多/最高价做空；当前日线组合示例使用 hindsight_portfolio_targets，以收盘价在当日高低区间的位置构造长仓/现金代理标签，**这是日线近似，不等于论文分钟级 hindsight 专家**。若要严格复现该 BC 教师，必须提供分钟 OHLCV，并按交易日分组生成盘中标签。A 股长仓/现金标签是对期货多空任务的适配，不是论文原动作空间的原样复刻。

### A 股日线实验数据格式

当前组合 Actor 示例最多接收 100 只预筛选候选股；全市场 5000+ 股票应先由独立共享模型/规则生成候选池，再交给组合 Actor，不能直接把 5000 只股票全部作为动作维度。建议先用 8～32 只验证，再扩到 100 只。\n\n准备 market.npz，数组形状：

- dates: [T]，交易日期
- symbols: [N]，股票代码，顺序必须与价格矩阵列一致
- features: [T,N,F]，只用当时可获得的数据计算
- open/high/low/close: [T,N]，未复权、可成交价格
- 可选 suspended/limit_up_locked/limit_down_locked: [T,N] 布尔矩阵

执行单次时间切分：

    python examples/train_ashare_irdpg.py --data market.npz --episodes 100

执行扩展窗口滚动样本外：

    python examples/walk_forward_ashare.py --data market.npz --min-train-periods 756 --test-periods 126 --step-periods 126

滚动脚本每一折只用测试期之前的数据训练，测试期从前一交易日收盘观察开始，在测试首日开盘执行第一笔模拟调仓。报告对比 iRDPG 与等权再平衡组合。正式研究还应增加现金、买入持有、Dual Thrust、PPO/DDPG 等基准，并使用多个随机种子报告均值和置信区间。

### A 股环境边界

当前 A 股环境为**日线级简化模拟器**，按 close[t] 决策、open[t+1] 执行、close[t+1] 估值。它实现了保守的 T+1、整手、停牌/涨跌停锁单开关和可配置费用，但尚未模拟真实盘口排队、部分成交、集合竞价、盘中临时停牌、ST/退市制度细节、公司行为现金分红/配股、行业动态成分和冲击成本模型。涨跌停锁单掩码必须由 point-in-time 交易规则和真实行情数据预先计算，不能简单用固定 10% 覆盖所有股票。

**不要将这个环境称为交易所级撮合引擎。** 它适合先做算法验证和回测框架开发，不适合直接连接实盘。


### 002600（领益智造）单股行情导入

先安装可选行情采集依赖并下载最近约两年（500 个交易日）的日线：

```bash
pip install akshare
python examples/import_002600.py --period 500 --out-dir data/002600
```

脚本从 AkShare 的 A 股日线接口获取 002600，默认使用**不复权 OHLC**，保留原始成交量/成交额 CSV，并生成项目可读取的 `data/002600/market.npz`。特征包含 1/5 日收益、日内收益、振幅、收盘价相对 MA5/20/60、成交量相对 20 日均量；所有滚动特征只使用当日及过去数据。

输出文件：
- `data/002600/002600_daily_unadjusted.csv`：原始日线表，含行情源提供的附加字段。
- `data/002600/market.npz`：单股票面板，`features=[T,1,8]`，OHLC=[T,1]，可直接作为训练/回测脚本输入。

注意：本仓库不会把第三方行情网站展示的少量网页表格拼成伪完整历史数据；请在可访问行情源的本机运行导入脚本，检查最后交易日和行数后再训练。AkShare 是可选依赖，不影响核心算法测试。


### 002600 分钟线导入（1/5/15/30/60 分钟）

```bash
pip install akshare
python examples/import_002600_minutes.py --periods 1 5 15 30 60
```

可单独指定周期和起始时间：

```bash
python examples/import_002600_minutes.py --periods 5 15 --start "2026-01-01 09:30:00"
```

分钟数据保存在 `data/002600/minutes/`，每个周期分别输出 CSV、NPZ 和 `minute_manifest.json`。NPZ 含时间戳、OHLCV、成交额（若行情源提供）及因果分钟特征。**分钟数据与日线 market.npz 分开保存**，因为现有 A 股组合环境是日线执行模拟器；分钟数据后续应接入独立的分钟级事件驱动环境，不能直接当成日线数据训练。

**重要数据源限制**：当前 AkShare 东方财富分钟接口通常只返回近期数据：1 分钟线约最近 5 个交易日，5/15/30/60 分钟线约最近 120 个交易日，具体以每次实际返回为准。脚本会打印真实行数和起止时间，不会伪造更早历史。若要多年分钟线回测，需要购买/接入有授权的历史分钟数据源；1 分钟线不复权，且行情源可能对非最新交易日的开盘字段给出 0，使用前必须做质量检查。参考：[AkShare 分钟接口说明](https://github.com/winterswang/akshare_docs/blob/main/apis/stock_zh_a_hist_min_em.txt)。


### 分钟级 A 股环境与 iRDPG 训练（新增）

分钟 NPZ 已有独立的事件顺序环境，不会覆盖日线环境：

- `src/irdpg/env/ashare_intraday_env.py`：单股票分钟级长仓/现金环境。决策在当前 bar 收盘后作出，下一 bar 开盘执行，再按下一 bar 收盘估值；支持 T+1、100 股整手、费用、滑点、停牌和涨跌停锁单掩码。
- `examples/train_002600_intraday_irdpg.py`：读取分钟导入脚本生成的 NPZ，使用训练区 Dual Thrust 轨迹作为 demonstration，按交易日生成 hindsight intraday BC 标签，训练 iRDPG 并进行时间顺序留出测试。
- `tests/test_ashare_intraday_env.py`：覆盖环境接口、T+1、涨跌停锁单及时间戳校验。

先下载 5 分钟数据，再训练：

```bash
pip install akshare
python examples/import_002600_minutes.py --periods 5
python examples/train_002600_intraday_irdpg.py --data data/002600/minutes/002600_5min.npz --episodes 30
```

可先用较小训练规模验证流程，例如 `--episodes 5 --demo-episodes 2 --pretrain-updates 5`。输出报告默认写入 `intraday_irdpg_oos.json`。

**研究边界：** 当前分钟级训练示例是单股票、单次时间切分的研究基线；不是全市场多股票分钟组合训练，也不是交易所级撮合。hindsight 标签只在训练区生成，不可用于实时决策。盘口排队、部分成交、集合竞价、成交量冲击、分钟涨跌停价计算和多年分钟数据仍需进一步完善。运行前请检查 NPZ 时间范围、异常价格、缺失 bar 和数据源授权；不能把单次测试结果视为稳定收益证明。

## 291 只股票单股持仓 iRDPG 强化学习实验

新增独立入口 examples/train_291_single_stock_irdpg.py，不覆盖监督学习 Run #2。该实验使用 Release data-v1 的 291 只股票日线面板，Actor 输出 291 只股票加现金共 292 个动作权重，A 股环境强制 max_positions=1、max_weight=1.0，允许空仓。

训练链路：
- 4 层 GRU、hidden_dim=256 的循环 Actor-Critic。
- iRDPG off-policy TD 更新、目标网络、OU 探索、episode prioritized replay。
- Dual Thrust 完整专家轨迹预热 + hindsight 行为克隆标签；hindsight 只用于训练监督，不作为实时观测。
- 差分夏普比率作为逐步强化学习奖励。
- 随机 128 交易日训练窗口，64 步截断 BPTT；训练期统计量归一化，避免使用测试期统计量。
- 测试期与单股 20 日动量策略比较，输出 checkpoint、归一化参数、净值曲线和 JSON 报告。

本次修复了一个关键问题：此前 replay 更新把每个交易日的状态单独送入 GRU，训练阶段没有跨交易日反向传播；现在对完整连续 episode 片段按时间顺序执行 GRU，并在 target GRU 中保留前序状态。测试会检查 GRU 与 Actor 参数确实发生更新。

本机执行：

    pip install numpy pandas torch
    python examples/train_291_single_stock_irdpg.py --data panel.npz --episodes 100 --device auto

GitHub Actions 可手动运行 .github/workflows/train-291-single-stock-irdpg.yml，下载并校验 data-v1，训练后上传模型与报告 Artifact。

算力说明：workflow 使用标准 ubuntu-latest runner；该 runner 通常没有 GPU。--device auto 会检测 CUDA，有 GPU 才使用 GPU，否则使用 CPU。不能把普通 GitHub runner 描述为 GPU 训练环境。

研究边界：data-v1 使用当前 SSE50/CSI300 成分股回填历史，存在幸存者偏差；当前日线环境不是交易所级撮合引擎。单次样本外结果不能证明年化收益超过 30% 或最大回撤低于 8%。完成多随机种子 walk-forward 验证前，不应将模型用于实盘。
