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
- src/irdpg/rl/irdpg_trainer.py：先收集专家示范，再进行 off-policy agent rollout 和多次更新。
- tests/test_irdpg_core.py：CPU 回放与更新冒烟测试。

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
