# 四仓联合研究 Knowledge Wiki（`scaling-local-optimizers-up`）

本目录是跨四个研究仓库的**总控知识库（Cross-Repository Knowledge Wiki）**，继承 `basic_mind/wiki` 的“判断入页、原件留盘、反例单列、先读后动”约定，解决静态冻结权重 LLM 在长周期多线科研中因上下文压缩（Context Compaction）丢失精确实验基线、反例教训与协作分工的问题。

- **四仓两级联邦 Wiki 职责切分**：
  1. **`scaling-local-optimizers-up/wiki/`**（本仓 · 总控旗舰层）：跨仓科学总纲、四条局部尺度不变律、四仓冻结基线对比、Bitter-Lesson 脚手架总账本与论文矩阵（不堆放单仓阶段参数细则）；
  2. **`streamdna/wiki/`**（具身演化分册）：`S1→S6` 六阶段物理生态规范、3D MuJoCo 跨宇宙盲考协议与 `v7.1 → v9.4` 带 SHA-256 指纹的逐版实验卡（`python3 -IB wiki/tools/wiki.py focus|stages|notes|check`）；
  3. **`bilevel-llm/wiki/`**（连续代谢语言与持久化活体脑分册）：稳态代谢+付费繁育做功原理、`L1→L4` 萨瓦纳多跳食物链与 `Arm C × 3 籽` 探索期主线、GPU 演化厂（单尺度 `N_evol=[256]` 最高锚点 `StreamLM v16`、单变量 `K=4` `v22`、以及**零核心改动突破 `[BL-Gate-3]` 的路线 B 多尺度 `N_evol=[256,1024]` 新标杆 `StreamLM v23` [`2k +1,104.1 / 4k +955.1 / 16k +527.1`]**）vs. CPU+NVMe 零演化实飞发射台（`IFT-1–12`）双轨飞轮、`M=8→96` 同质端口电流不变律、`2/3/4` 字符全 ASCII 单词（最高超盲猜 `466` 万倍，`IFT-12` `v23 s1 @ 16k` `3/3>0` 均值 `90` 万倍、`6` 拍精确组合翻 `3.0–3.5×`）、`IFT-10/12` `1.00 GiB` NVMe `1.05–1.16×` 零衰减稳态、`IFT-11/12` 单脑零捷径认知体检及 `1.00 GiB–1.10T` `4KB` 页 NVMe 活体脑实验卡（`python3 -IB wiki/tools/wiki.py focus|stages|notes|prior|check`）；
  4. **`basic-mind/wiki/`**（3D 身体与语音分册）：亚千字节 3D 断肢自愈、`24-DoF` 灵巧手与 `16 kHz` 内心独白阶段规范、负结果/解释器边界与技术报告封版卡（本地研究主库 `basic_mind/wiki/` 已完整核收 `1P–97P` 共 127 页 + 705 份原件 SHA-256 指纹清零并通过第十二组五轮纠偏；公开仓同步配备轻量只读 `wiki/`）。

## 核心活页

- [**`pages/focus.md` · 当前主线焦点与最近决定**](pages/focus.md)：接手或上下文压缩后必读第一页——总纲“在线适应性”公理、现阶段 100% 聚焦**单脑智人级 DNA 演化**的战略定调、语言演化厂**路线 B 多尺度扩容纪录 `StreamLM v23`（`37b43bf`，零核心改动通过 `[BL-Gate-3]`：盲外推 `2k +1,104.1 / 4k +955.1 / 16k +527.1`）**、单脑体检实飞线 `IFT-1–IFT-12`（`af6c7da` 完结 `v16/v22/v23` 三系 `262k` NVMe 横评）、已封存并完成共存 `1-hop` 证伪的 **`StreamLM v24`**（`45f7128`，双流 `2-wave` `168`-块共享底座 `45.9 min`、`+812.9 @ 2k / +673.1 @ 4k`、`S2 s303 +67.86`），以及已完结封存的纯减法零 `argmax` 连续和弦发声 **`StreamLM v25`**（`seed=202` 零 `argmax` 存在性突破 `L3 +209.68 [seq_l2=32.4%], 2k +556.1`；因 `2/3` 种子塌缩未过 `[BL-Gate-3]` 记入反例，下一步 `v26` 攻克 `3/3` 全籽跨越护城河）。
- [**`pages/critique.md` · 项目经验与 PI 挑刺视角**](pages/critique.md)：提炼自项目实战纠偏的 **5 把挑刺手术刀**（查隐形 `argmax`/两本假账、还原零均值正交线性代数、严守涌现式 Scaling Law 禁监督斜率差、区分真实物理因果与生物产道包袱、单脑优先与亚阈值连续前兆判奇点 $N_c$），开新版本前必做一次反向找茬。
- [**`pages/mechanisms.md` · 跨仓已验真核心物理机制库**](pages/mechanisms.md)：按底层物理问题（内源咿呀发声 `h_bnd` 读出、共享空气轮流跟读、静默多跳与首次边翻转、闭环主动感知、千倍扩脑六不变量、断肢自愈）索引具身线与语言线已解机制，防止跨仓重复造轮子或遗忘已解方案。
- [**`pages/ledger.md` · 跨仓证据与硬反例总账本**](pages/ledger.md)：按版本记录每一轮改变了什么假设、盲测 FP64 核心指标、对应 commit 指纹，以及所有踩过的物理深坑与证伪结论（严禁重蹈已证伪路线）。
- [**`pages/roadmap.md` · 论文矩阵、数学不变量与长期路线**](pages/roadmap.md)：1 篇旗舰大论文 + 1 篇正式论文 + 2 篇技术报告的定稿边界、局部尺度不变律，以及单脑智人级 DNA 演化的下一阶靶心。

## 快速检索命令（零第三方依赖 · 支持跨四仓联邦查重 `prior`）

在 `scaling-local-optimizers-up`（或子仓）根目录运行：

```bash
python3 -IB wiki/tools/wiki.py focus          # 查看跨仓实时焦点 + 本地多 Agent 协作拓扑
python3 -IB wiki/tools/wiki.py critique       # 查看项目经验与 PI 挑刺五刀（新方案开题反向找茬）
python3 -IB wiki/tools/wiki.py mechanisms     # 查看跨仓已验真物理机制库（防遗忘已解机制）
python3 -IB wiki/tools/wiki.py prior 发声 模仿 # 跨四仓联邦检索已解机制、实验卡结论与反例
python3 -IB wiki/tools/wiki.py ledger         # 查看跨仓实验证据与硬反例总账本
python3 -IB wiki/tools/wiki.py roadmap        # 查看论文布局与第一性原理扩容路线
python3 -IB wiki/tools/wiki.py search muP     # 本仓全文交集检索
python3 -IB wiki/tools/wiki.py check          # 校验 Markdown 相对链接完整性与路径卫生门禁
```

> **安全与卫生边界**：所有推入远端的 Wiki 页面仅使用仓库名与相对路径/commit 指纹，严禁写入本地个人路径、服务器 IP 或凭据；本地多 Agent 会话 ID 与硬件挂载拓扑单独存放在被 `.gitignore` 忽略的 `wiki/_local_ops.md` 中，由 `wiki.py focus` 在本地自动合并显示。
