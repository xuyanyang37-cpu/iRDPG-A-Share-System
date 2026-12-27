# AaronKFC 原始 iRDPG 输入与结构对照

参考实现：<https://github.com/AaronKFC/iRDPG-for-Quantitative-Trading-on-Stock-Index-Futures>

## 原始观测输入：14维

核对原仓库 `environment.py` 的 `temp_observation` 和 `market_observation` 后，网络实际收到：

| 顺序 | 输入列 | 原仓库归一化 |
|---:|---|---|
| 1 | normOpen | open / 4000 |
| 2 | normClose | close / 4000 |
| 3 | normHigh | high / 4000 |
| 4 | normLow | low / 4000 |
| 5 | normUpper | Dual-Thrust upper / 4000 |
| 6 | normLower | Dual-Thrust lower / 4000 |
| 7 | normEma_7 | EMA(7) / 4000 |
| 8 | normEma_56 | EMA(56) / 4000 |
| 9 | normRsi | RSI(56) / 100 |
| 10 | normSlowk | STOCH slowK / 100 |
| 11 | normSlowd | STOCH slowD / 100 |
| 12 | normMacd | MACD histogram / 5 |
| 13 | profit | 账户收益通道 |
| 14 | normMargin | 账户保证金 / 初始本金 |

**成交量不是原始网络的输入特征。** 原始 CSV/数据集中可能保存 volume，但原始环境的 `temp_observation` 没有选择 volume。原始技术指标由价格序列计算。当前新增 `src/irdpg/features/reference_irdpg.py` 生成12个市场通道，账户环境再追加2个账户通道，合计14维。成交量可保留在原始数据用于审计或其他实验，但不得悄悄混入原版14维输入。

## 原始网络结构（main_train.py / model.py）

- RNN：默认 GRU，2层，hidden=128，sequence length=15，dropout=0.3。
- Actor：128 -> 256 -> 64 -> 32 -> 2，最后 Softmax。
- Critic：状态 hidden 与 action 分别投影到256维后相加，再经 64 -> 32 -> 1。
- Actor/Critic/RNN 均有 target 网络；OU 探索噪声；target soft update。
- 原始动作空间为2维（期货 long/short），不是多股票 N+1 维组合权重。

## A股适配必须明确区分

1. 单只A股的 long/cash 两动作，是对期货 long/short 的市场制度适配；不是原动作语义原样复制。
2. 多股票组合的 N+1 权重 Actor 是进一步的组合层扩展，不是原始作者网络的原样结构。
3. 用户要求的6层、512隐藏单元属于大模型扩展配置；原始作者默认是2层、128隐藏单元。两者应分别保存配置和实验结果，不可称为原版超参数。
4. 原版 Dual-Thrust 专家示范、Prophetic hindsight BC、episode PER、Q-filter、差分夏普奖励及更新节奏必须独立做组件对照测试。
5. hindsight 标签只可用于训练监督，不可用于实时观察或样本外决策。

## 项目实现状态

- [x] 原始14维市场/账户输入列清单已核对并建立独立特征模块。
- [x] 成交量不再是 reference profile 的必需字段，也不会影响 reference profile 输出。
- [ ] 将 reference profile 接入正式训练入口，并做作者预处理数值 parity。
- [ ] 将单股2动作共享 Actor 与 N+1组合 Actor 分成两个明确训练/导出路径。
- [ ] 对照作者 PER、BC/Q-filter、DSR 和完整训练更新顺序。
- [ ] 完成真实A股数据的时间外验证、多随机种子和未见股票测试。
- [ ] 完成 PyTorch/ONNX/Android 数值一致性测试。

## 可运行测试

```bash
pytest -q tests/test_reference_irdpg_features.py
```

注意：若未安装 TA-Lib，特征模块使用可移植的 pandas/numpy 指标近似实现；要宣称与作者预处理逐值一致，必须在相同输入数据上安装 TA-Lib 并执行逐列容差对照。
