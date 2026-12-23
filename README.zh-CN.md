# Private Fuzzy Matching Core · 隐私保护的跨机构模糊匹配

**双方都不交出数据，名字可以拼错、换语序、换文字，每一次查询都留下签名、可审计的证据。**

[![tests](https://github.com/Dickying5/private-fuzzy-matching-core/actions/workflows/tests.yml/badge.svg)](https://github.com/Dickying5/private-fuzzy-matching-core/actions/workflows/tests.yml)
[![license](https://img.shields.io/badge/license-Apache%202.0-blue)](LICENSE)
![status](https://img.shields.io/badge/status-research%20prototype-orange)

[English](README.md) · 中文说明

银行 A 想知道它正在调查的某个人是不是银行 B 的客户。现实中这个问题要么不能问（隐私和保密法规），要么只能明文问（被调查对象泄露，B 的员工还可能向客户通风报信）。精确哈希也帮不上忙：同一个人在三套系统里可能写成 *Mohammed Al-Hassan*、*Muhammad Alhasan* 和 *محمد الحسن*。

本仓库实现了私密、模糊地回答这个问题的两方协议，以及受监管部署所需的问责层：

- **A 只得到结论**：每个被查对象命中或未命中（三档分支上是命中、灰区、未命中），看不到 B 的记录和簇结构。
- **B 对被查对象一无所知**：不知道查的是谁、属于哪个案件、有没有命中，所以 B 的业务人员无从通风报信。
- **命中之后**，A 拿到一个化名凭证，只有 B 的合规部门能在收到签名、绑定案件的调取请求并用明文复核确认真的匹配后才能解开。
- **每一步都可追责**：签名授权、Merkle 透明日志、回执和联署检查点，监管方不需要任何一方的密钥就能审计。

<p align="center"><img src="docs/figures/overview.svg" alt="各方能知道什么" width="100%"></p>

## 亮点

1. **两套完整的密码学方案，同台对比。** 同态加密路线（CKKS，Python/TenSEAL）和电路 PSI 路线（volePSI `RsCpsi` 加 EMP/ABY 混淆电路，C++），在相同基准上跑。单属性模糊姓名（RLdata10000）上，PSI 路线**快 22 倍且 F1 更高**（7.7 秒对 169.8 秒，F1 0.822 对 0.781）。[详情](docs/EXPLORATION_BRANCHES.md#branch-6-single-attribute-fused-secure-filter-vs-ckks-rldata10000)
2. **真实两方计算下的多语言、多属性筛查。** 带重音和不带重音的拉丁文、阿拉伯文、汉字、缅甸文和混合文字的姓名，加上出生日期、城市、电话，合成一个加权内积。1 万实体、200 条查询的完整加权 PSI 协议达到**精确率 100%、召回率 84.4%**（加文字别名后 86.3%），**200 条查询全部与明文全量扫描结果一致**。[详情](docs/EXPLORATION_BRANCHES.md#branch-7-multi-attribute-weighted-psi-full-protocol-10k-entities--200-queries)
3. **精确整数打分，分块无损有保证。** PSI 路线在 Yao 电路里用 Q16 定点数打分，分块键由精确的整数不等式推出，任何应命中或贴近阈值的记录对都不会在打分前被剪掉；落在容差带内的记录对触发灰区保护，而不是随机判。[详情](docs/ARCHITECTURE_AND_METHODS.md#key-mathematical--engineering-details-track-b2)
4. **先攻击自己的协议，再把洞补上。** 面对不诚实的查询方，原始 CKKS 协议会泄露全部质心坐标（用基向量探测），查询方还能放大查询向量或选择向量来变相降低阈值。每种攻击都有测试：在旧路径上成功，在加固路径上失败。修法是第一轮只给排名（每条查询独立的随机置换和仿射掩码），第二轮加一个乘法深度为 2 的有效性校验，任何越界输入都会解密成符号随机的噪声。[详情](docs/QUERIER_HARDENING.md)
5. **残余泄露有量化。** 对可选的提速开关（分组共享置换）推出了攻击代价：约 `d·s/(s−1)` 条构造查询可把质心恢复到逐坐标仿射变换，因此默认保持安全设置。每一项残余泄露都写明了要用什么手段才能堵上。[详情](docs/QUERIER_HARDENING.md#34-shuffle-groups-speed-switch-off-by-default)
6. **按反洗钱规则设计的问责层。** Ed25519 签名、绑定案件的查询授权（案件号只提交承诺，不明文发送）；RFC 6962 Merkle 透明日志，带签名检查点、回执、包含证明和一致性证明；查询方和可选的监管见证方联署；X25519 托管，只有合规部门能解开命中；调取台做八项检查，其中明文复核杜绝“钓鱼式”调取。批量路径实测额外开销**约 1%**（16.2 秒对 16.0 秒，每批回执约 5 KB，合成数据）。[详情](docs/ACCOUNTABILITY_AND_DISCLOSURE.md)
7. **决策跟着数据走，失败的尝试也写出来。** 对 CKKS 成本来说，簇的均衡比簇的质量更重要；逐字符对齐哈希反而变差；随机投影掉召回。这些和成功结果写在一起，并直接促成了把按键查找的 PSI 定为主线。

## 威胁模型

| 参与方 | 假设 | 能知道 | 靠什么保证 | 尚未解决 |
| :--- | :--- | :--- | :--- | :--- |
| **A，查询方** | 可能偏离协议：构造第一轮向量、放大查询或选择向量、无限次查询 | 每个对象的结论；CKKS 路线上还有第二轮的掩码数值和质心排名 | 第一轮只给排名、第二轮有效性绑定、按主体的额度和一次性票据、签名并绑定案件的授权 | 额度内看起来合法的自适应查询；掩码数值（1 比特输出在三档分支上） |
| **B，名单持有方** | 半诚实 | 谁在查、何时、批次大小、法律依据和用途代码；查的是谁、结果如何都不知道 | CKKS 语义安全或电路 PSI；托管密封给合规部门；日志只存摘要 | 恶意 B（是否扫描了全部名单）；时序和总量元数据 |
| **B 合规部门** | 负责调取，受审计 | 只在收到有效调取请求后得知对象和记录 | 八项检查的调取台；签名并入日志的决定 | 留存和跨境规则属于部署政策 |
| **监管方或见证方** | 诚实审计 | 哈希、代码、签名 | `audit_log()` 第三方核验 | 密钥管理和接入属于部署问题 |

## 架构

<p align="center"><img src="docs/figures/pipeline.svg" alt="匹配流水线" width="100%"></p>

**共用前端。** Unicode 折叠加 `anyascii` 音译把各种文字映射到同一个匹配空间；文字别名为每个实体同时索引本地写法和罗马化写法（1 万实体变成 15,209 个候选）。姓名编码成字符三元组 MinHash 签名，精确字段编码成哈希分块，每块乘以 √wᵢ，于是一次内积就等于加权总分 `S = Σ wᵢ · simᵢ`。权重和阈值在与评测集实体不相交的校准集上冻结。

**路线 A，CKKS**（`core_ckks/`）。B 离线做球面 k-means 并把所有簇补齐到同样大小。第一轮把加密查询路由到前 p 个簇；第二轮在加密 one-hot 选择向量下给这些簇打分，查询以二维分块方式铺满 SIMD 槽位，公钥上下文按会话复用。

**路线 B，电路 PSI**（`core_psi/`）。候选对通过私密按键查找（volePSI 的 `RsCpsi`）得到，输出的是秘密分享的命中标记和载荷，从不打开。Yao 电路（ABY；单属性过滤用 EMP）从分享值重算精确分数，只打开结论。跨分块的状态始终保持秘密分享。

<p align="center"><img src="docs/figures/protocol.svg" alt="加固加问责的 CKKS 批量协议时序" width="100%"></p>

<p align="center"><img src="docs/figures/accountability.svg" alt="透明日志与八项调取检查" width="100%"></p>

## 实验结果

<p align="center"><img src="docs/figures/results.svg" alt="实验结果" width="100%"></p>

数字怎么看：

- RLdata10000 和 1 万多语言多属性的结果来自项目原始实验仓库。数据集和 C++ 构建环境不在本仓库里，暂时无法在这里复跑；让它可复现是路线图第 3 步。
- 加固开销、问责开销和候选损失用的是合成姓名，可以用对应文档里的脚本复跑。它们反映的是同一台云主机上的相对成本，不是生产延迟。
- 这里没有任何结果来自生产数据或线上部署。

完整表格见[英文版 Results 一节](README.md#results)。

## 路线图

2026 年 12 月的决策记录把按键查找的电路 PSI 定为主线，CKKS 冻结为参考实现。按顺序：

1. **先做好明文匹配引擎。** 名字分数从“MinHash 原始值的余弦”换成 Jaccard 估计，加字段级特征（音近折叠、词序无关、出生日期部分得分、缺失字段中性处理）。合成数据上，99% 召回时被送去人工复核的无关查询从 100% 降到 20% 到 49%。再用真实基准校准。
2. **两阶段匹配。** 多个精确键（原始和折叠后名字的 LSH 分段、出生日期）先召回一个小候选集，只对候选集精细打分；定好桶容量和超大桶的拆分规则。
3. **可复现的 PSI 构建。** 锁定版本的 Docker 镜像（volePSI、EMP、打过补丁的 ABY），补齐导出脚本缺的模块，从零复跑 1 万 × 200 基准。
4. **电路内逐条三档输出。** 每条查询开两个比特，去掉整批灰区中止；打分电路迁到仍在维护的库（EMP 或 MP-SPDZ）。
5. **大名单。** 不平衡 PSI 或 PIR，让单条查询成本不随名单变大而上涨；在 1 万和 10 万条名单、1 千和 1 万条查询下实测。
6. **在电路里防恶意查询方。** 电路内输入有效性校验（设计见 [QUERIER_HARDENING.md 第 5 节](docs/QUERIER_HARDENING.md#5-track-b-in-circuit-input-check-design-not-implemented)），换成恶意安全的 OT 扩展。
7. **治理层与协议解耦。** 把额度、透明日志和调取流程移植到 PSI 路线，用电路输出标签作命中凭证。

## 快速开始

```bash
git clone https://github.com/Dickying5/private-fuzzy-matching-core
cd private-fuzzy-matching-core
python -m pip install -r core_ckks/requirements.txt pytest

python -m pytest -q tests
python scripts/bench_querier_hardening.py --records 1000 --queries 20 --probes 3 --groups 0 4 1
```

完整测试共 56 个（含 CKKS 端到端测试和攻击测试），每次推送和 PR 都在 CI 上跑，约一分钟；不装 TenSEAL 时其中 43 个可在一秒内跑完。C++ 路线（`core_psi/`）需要 volePSI、EMP-toolkit 和 ABY，目前 CI 不构建。

## 许可证

[Apache License 2.0](LICENSE)。

---

研究原型。协议还没有经过独立的安全审查，监管假设参照的是常见反洗钱制度的共性，而不是某一法域的条文。两者都完成之前，不要用于真实客户数据。
