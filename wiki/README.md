# 四仓联合研究 Knowledge Wiki（`scaling-local-optimizers-up`）

本目录是跨四个研究仓库的**总控知识库（Cross-Repository Knowledge Wiki）**，继承 `basic_mind/wiki` 的“判断入页、原件留盘、反例单列、先读后动”约定，解决静态冻结权重 LLM 在长周期多线科研中因上下文压缩（Context Compaction）丢失精确实验基线、反例教训与协作分工的问题。

- **四仓两级联邦 Wiki 职责切分**：
  1. **`scaling-local-optimizers-up/wiki/`**（本仓 · 总控旗舰层）：跨仓科学总纲、四条局部尺度不变律、四仓冻结基线对比、Bitter-Lesson 脚手架总账本与论文矩阵（不堆放单仓阶段参数细则）；
  2. **`streamdna/wiki/`**（具身演化分册）：`S1→S6` 六阶段物理生态规范、3D MuJoCo 跨宇宙盲考协议与 `v7.1 → v9.4` 带 SHA-256 指纹的逐版实验卡（`python3 -IB wiki/tools/wiki.py focus|stages|notes|check`）；
  3. **`bilevel-llm/wiki/`**（连续代谢语言与持久化活体脑分册）：稳态代谢+付费繁育做功原理、`L1→L4` 萨瓦纳多跳食物链与 `Arm C × 3 籽` 探索期主线、GPU 演化厂（`StreamLM v9–v17` 纯净同质主线、单变量 `v22` `K=4` 向量胞体及在跑路线 B 多尺度 `v23`）vs. CPU+NVMe 零演化实飞发射台（`IFT-1–10`）双轨飞轮、`M=8→96` 同质端口电流不变律、`2/3/4` 字符全 ASCII 单词与 `L: 3→4` 未见长度外推（最高超盲猜 `466` 万倍）、反序延迟接地 `3-hop` 演绎、`IFT-10` 未过滤 3 籽 `v22 (K=4)` 较 `v16 (K=1)` `10.1×` `pm-2hL` / `2.0–3.7×` 6 拍首词保持 / `1.00 GiB` NVMe `1.05×` 零衰减稳态、三代连续分叉文化棘轮（`N=262,144` `1.00 GiB` NVMe 超最强单谱系 `+2.00 ± 1.04` 条，`LCB90 > 0`）与双诚实克隆多数核验被动防骗免疫（`Truth - Liar = +15.0 ± 3.2 pp`, `LCB90 = +10.1 pp`）及 `1.00 GiB–1.10T` `4KB` 页 NVMe 活体脑实验卡（`python3 -IB wiki/tools/wiki.py focus|stages|notes|check`）；
  4. **`basic-mind/wiki/`**（3D 身体与语音分册）：亚千字节 3D 断肢自愈、`24-DoF` 灵巧手与 `16 kHz` 内心独白阶段规范、负结果/解释器边界与技术报告封版卡（本地研究主库 `basic_mind/wiki/` 已完整核收 `1P–97P` 共 127 页 + 705 份原件 SHA-256 指纹清零并通过第十二组五轮纠偏；公开仓同步配备轻量只读 `wiki/`）。

## 核心活页

- [**`pages/focus.md` · 当前主线焦点与最近决定**](pages/focus.md)：接手或上下文压缩后必读第一页——总纲“在线适应性”公理、具身 `StreamDNA v9.4` 封版、语言演化厂纯净同质基线 `StreamLM v16–v17` + 单变量 `v22` `K=4` 向量胞体（`a3395d8`；路线 B `N_evol={256,1024}` `v23` 在跑）与持久化实飞线 `IFT-1–IFT-10`（`1.00 GiB` NVMe `52.5%` / `492` 繁育、`M=96` 双/三/四字符全 ASCII 单词最高 `4,664,042×` 盲猜、`IFT-9` 三代文化棘轮与双诚实多数防骗、`IFT-10` 未过滤 3 籽证真 `v22` `10.1×` `pm-2hL`、`2.0–3.7×` 6 拍首词记忆与 `1.00 GiB` NVMe `1.05×` 零皮层衰减）。
- [**`pages/ledger.md` · 跨仓证据与硬反例总账本**](pages/ledger.md)：按版本记录每一轮改变了什么假设、盲测 FP64 核心指标、对应 commit 指纹，以及所有踩过的物理深坑与证伪结论（严禁重蹈已证伪路线）。
- [**`pages/roadmap.md` · 论文矩阵、数学不变量与长期路线**](pages/roadmap.md)：1 篇旗舰大论文 + 1 篇正式论文 + 2 篇技术报告的定稿边界、四条局部尺度不变律（Scale-Invariance Laws），以及通往大规模稀疏动态连接组与终身阅读的四道工程关口。

## 快速检索命令（零第三方依赖）

在 `scaling-local-optimizers-up` 仓库根目录运行：

```bash
python3 -IB wiki/tools/wiki.py focus          # 查看跨仓实时焦点 + 本地多 Agent 协作拓扑
python3 -IB wiki/tools/wiki.py ledger         # 查看跨仓实验证据与硬反例总账本
python3 -IB wiki/tools/wiki.py roadmap        # 查看论文布局与第一性原理扩容路线
python3 -IB wiki/tools/wiki.py search muP     # 多关键词全文交集检索（如: search v9.4 S6）
python3 -IB wiki/tools/wiki.py check          # 校验 Markdown 相对链接完整性与路径卫生门禁
```

> **安全与卫生边界**：所有推入远端的 Wiki 页面仅使用仓库名与相对路径/commit 指纹，严禁写入本地个人路径、服务器 IP 或凭据；本地多 Agent 会话 ID 与硬件挂载拓扑单独存放在被 `.gitignore` 忽略的 `wiki/_local_ops.md` 中，由 `wiki.py focus` 在本地自动合并显示。
