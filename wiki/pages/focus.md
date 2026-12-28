# 当前主线焦点与最近决定（`2026-12-28`）

**总纲第一命题（在线适应性公理）**　**智能的本质不是静态存储的知识，而是单位物理后果下的在线适应率；紧凑数字 DNA 中的每一个比特，都只为最大化在线适应性而存在。** 遵循 *The Bitter Lesson*：**复杂环境、复杂能力、极简同质 DNA**——所有输入输出皆为无名电流（同质端口电流不变律），只给最纯粹的局部物理与量纲守恒律，由 GPU 达尔文演化厂炼出 `< 2 KB` 适应算子，再装入 CPU+NVMe 持久化活体大脑经受百万字节连续实飞与成年体终身演化。

---

## 一、四仓当前冻结基线与双轨飞轮状态

| 仓库 / 轨道 | 最新已验真冻结分支 / Commit | 核心状态 |
|---|---|---|
| `scaling-local-optimizers-up`（旗舰总纲） | `main` | 旗舰大论文 `v1.0`（*Scaling Compact Local Optimizers Up*，已写入**在线适应性开篇公理**）+ 45 天研究演进纪实 + 跨仓 Knowledge Wiki |
| `streamdna`（具身正式论文） | `research/v94-event-atp-scaling` @ `0fd1345`（**已完结封版**） | `v9.4` 双臂 `S1→S6` + `n=128` 2D/3D MuJoCo FP64 盲测全部落盘：Attwell-Laughlin 事件驱动能耗解锁 `S6` 隐藏脑区正扩容（`+8.17` 分，领先 `no_dendrite` `+6.98`），`Hand16-3D` `768/768` 局 `100%` 掌心保持；**具身实验线封版，云端 `5090` 已释放** |
| `bilevel-llm` · **轨道 A：GPU DNA 演化厂**（`RTX 5080`，`Arm C × 3 籽`） | `research/v12-pv-homeostasis-cholinergic-trust` @ `0a82f38`<br>`research/v13-evolved-pv-2hop-rescue` @ `df2a8fd`<br>`research/v14-int8-allornone-multihop` @ `f442767`<br>**`research/v16-coalesced-cuda-evolved-morphogenesis` @ `0e61c70`（单尺度 `N_evol=[256]` 轨道 `[BL-Gate-3]` 永久锁定锚点）**<br>`research/v17-efference-gaba-compositional` @ `3569fbc`<br>`research/v22-pure-bitter-lesson-vector-soma` @ `a3395d8`（单尺度 `K=4` 向量胞体 `2,584 B`）<br>**`research/v23-multiscale-darwinian-vector-soma` @ `37b43bf`（Route-B 多尺度 `N_evol=[256,1024] → 盲推 2k/4k/16k` 扩容纪录保持者，首次零核心改动通过 `[BL-Gate-3] PASS: BEATS_V16_ANCHOR`）**<br>`research/v24-firstshot-relational-edgeswap` @ `45f7128`（已完结封存 · 共享底座 `2-wave` CUDA + `[BL-Gate-3]` PASS + 共存 `1-hop` 证伪反例）<br>`research/v25-continuous-chord-zero-argmax` @ `dcfcaae`（已完结封存 · 零 `argmax` 存在性突破 + `2/3` 种子塌缩 `[BL-Gate-3]` 未晋升反例） | ① **单尺度轨道锚点 `v16`（`2,008 B`, `N_evol=[256]`）**：128T 二维合并 CUDA（`17.5×` 提速）+ `dev_p[0..3]` 自然演化 `49.9%` 深层皮层，`N=4,096` 3 籽均分 **`+644.5`**（单籽 `+1,654.9`）、`N=16,384` **`+409.9`**；`v22`（`K=4, 2,584 B`）实现 `3/3` 全籽存活、`L3` 全正 `+87.3` 与 `100k` 零衰退，并揪出 `N=256` 下 `g_inh≡0` 稳态盲区；<br>② **Route-B 多尺度扩容纪录 `v23`（`37b43bf`，`core/streamlm_v23.hpp` 较 `v22` 零功能改动，`77<=77` 分支、`66<=66` 浮点，`N_evol=[256,1024]` 与盲外推 `[2048,4096,16384]` 严格分账）**：跨过 $N_c$ 奇点在 `N=1,024` 激活 `g_inh > 0` 选压，使 `3/3` 种子 `pv_k*` 一致上调（`14.8 / 17.9 / 20.6`），将 `16k` `g_inh` 从 `0.74` 舒缓至 `0.24`；`N=256` `L1` 盲测均分跃至 **`+382.9`（`3.47× v16`）**，**严格分布外盲外推（`K=48`）在 `N=2,048` 创 `+1,104.1`（`1.59× v16`）、`N=4,096` 达 `+955.1`（`[+1,037.8, +651.8, +1,175.7]` 三籽全部单独超越 `v16` 均分，`1.48× v16`）、`N=16,384`（`2.68` 亿突触）达 `+527.1`（`1.29× v16`、`2.80× v22`）**，盲外推 `L3 @ 4,096` 翻倍至 **`+46.7`（`3hL=19.8%`）**；<br>③ **已完结封存 `StreamLM v24`（`45f7128`）与纯减法零 `argmax` 验证 `StreamLM v25`（反例：`[BL-Gate-3]` 未晋升）**：`v24` 落成 `tools.streamlm_harness` 双流 `2-wave`（`168` 块、`136.8 W`、`45.9 min` 全链），`L1(K=48)` 达 `+812.9 @ 2k / +673.1 @ 4k (> v16)`（`[BL-Gate-3]` PASS），纯净 `S2` 令 `seed=303` 创 `+67.86 (mut=23.7%)`，同时证伪共存不枯竭 `1-hop` 下的单次多跳压力；**`StreamLM v25`（反例：`[BL-Gate-3] FAIL` 未晋升主线）**以纯减法核心（`branches=77 [-2], floats=62 [-4]`、双符号 `elig_post ∈ [-2.5,+2.5]`、`0` 手写 `h_i-rate_i`、`141.5 W`、`30.5 min` 全链）彻底切除外部 `argmax`/`softmax` 改为胞体后梯度声带肌换能器（`u[48+m,0] > speak_th`），在 **`seed=202`** 从零均值冷启跑出首个零 `argmax` 存在性突破（**`L3 +209.68 [dL=+304.53, Repro=0.70, 1h_dom=67.6%, seq_l1=83.5%, seq_l2=32.4%]`、`L3 @ 16k +293.1`、`L1(K=48)` `+556.1 @ 2k / +458.4 @ 4k (46.2% 纯度) / +305.2 @ 16k`、`100k` `38` 繁育 `w127=0.000%`**），但因 `seed=101/303` 在连续和弦多肌毒素下塌入静默石（`-92.2 / -91.2`）致三籽均分 `+91.14 @ 4k / +39.99 @ 16k` 未过 `[BL-Gate-3]`；当前 **`StreamLM v26`（正在运行）** 按五层红队审计一次性修准生态考场（窗末结算封死 `100%` 窗内盲探 Oracle、平滑本体感觉、修复 `chatter_flood` 封嘴与 `L4 mute` RNG 对齐）与 `Stage-A` 训练器（零内部膜电位偷看、恢复 `prev_a` 声学闭环梯度、`q_alpha: 0→1` 终点 100% 收敛至 C++ 硬物理、无损 `DupCheck`），在脑核侧单步彻底删除外部 `speak_th`（`77 branches / 61 floats`，零 `argmax` + 零 `speak_th`）主攻 `3/3` 全籽过 `[BL-Gate-3]`，随后 **`v27`** 再单变量切除听讲期可逆跟读（`x_ext[48..55]≡0`）与 $\pi\in S_8$ |
| `bilevel-llm` · **轨道 B：CPU+NVMe 持久化实飞发射台**（**严格零 DNA 演化 · 里程碑门控体检：跳过中间过渡版，待 `v26+` 去拐杖发声正式突破 `[BL-Gate-3]` 后再开下一轮 `IFT`**） | `research/ift1-persistent-living-brain` @ `d2c59bc`<br>`research/ift2-v13-nvme-unbounded-multichar` @ `4013fdd`<br>`research/ift3-v14-native-int8-multihop-ascii` @ `bbd6ad1`<br>`research/ift4a-adult-cortex-structural-synaptogenesis` @ `a668690`<br>`research/ift4b-decrutched-fullpage-gc` @ `673ff42`<br>`research/ift5-v16-native-morphogenesis-multichar-ascii` @ `c2faa22`<br>`research/ift6-v17-late-deduction-3char-ascii` @ `97fc6e6`<br>`research/ift7-4char-cortical-efference-fork-teaching` @ `ec2e1fb`<br>`research/ift8-v16-reciprocal-socratic-culture` @ `8c39827`<br>`research/ift9-v16-cultural-ratchet-quorum` @ `6fd2fcf`<br>`research/ift10-v22-vecsoma-working-memory-ascii` @ `489b343`<br>`research/ift11-firstshot-edgeswap-echo-schooling` @ `8b2242d`<br>**`research/ift12-v23-multiscale-262k-nvme-scaling` @ `af6c7da`（最新 `v16 / v22 / v23` 三系 `262k` NVMe 与 `M=96` 单脑综合横评基线，`3/3` Bitter-Lesson 门禁全通过）** | ① **`IFT-5–IFT-10`（`c2faa22..489b343`）**：`1M` 字节满 `1.00 GiB` NVMe `Mean 1H=52.5%`（`492` 繁育），`M=96` 双/三/未见四字符全 ASCII 词击穿 **`33.95% / 20.00% / 5.49% (466 万× 盲猜)`**；`IFT-10` 未过滤 3 籽证真 `v22 (K=4)` `6` 拍首词保持翻 `2.0–3.7×`（`25.8%`, `s303 42.3%`）并在满 `1.00 GiB` NVMe 根治 `100k+` 皮层衰减（`actH Ch5/Ch1 = 1.05±0.24×` vs `v16 0.44×`）；（注：`IFT-8/9` 三代分叉文化棘轮 `+2.00±1.04` 条与多数防骗 `+15.0±3.2 pp` 已作为远期乘数封存）；<br>② **`IFT-11`（`8b2242d`，单脑零捷径三维体检）**：证真 `v22` 闭环两步主动工具代理（`R_step1=0`）跨 `4k→65k` 单调升至 **`47.1% (M=8, +36.5 pp)` / `49.0% (M=96, +36.0 pp)`**，同时去虚火坐实旧基因 `1st-shot` 多跳贴近 `W_mask`（靠 `W_RL4` 多次试错）及 `42–100%` 依赖听讲声带强钳位；<br>③ **`IFT-12`（`af6c7da`，`v16 / v22 / v23` 未过滤 3 籽 `M=96` 全 ASCII & `262k` NVMe 头对头实飞，`186–210 ms` 分叉）**：<br>  • **`v23` 夺冠项**：`Stage 2` 20% 组合压力零重训迁移至 `M=96`，使 **`6` 拍 `? Noun Verb` 精确双词保持 `held_exact` 在 `s3 @ 16k/65k` 翻 `3.0–3.5×`（`1.34% [123.7× 盲猜] / 0.52% [48.1×]`）**、`s1 @ 16k` 创 **`hc1=28.34%, held_exact=1.42±0.52%`（`130.6× 盲猜`，`3/3>0`）**；未见 `L=4` 四字符词 `s1 @ 4k/16k` 居三系第 1（**`1.06±0.38%` = `900,078× 盲猜`，`3/3>0`，`s303` 峰值 `1.73%` = `147 万×`**），`262k` NVMe 保持 **`1.16±0.34×` 零衰老 `actH`**（`v23 s1` `g_inh` 减半 `1.25→0.63`）；<br>  • **诚实跨字母表边界**：在 `262k` NVMe `125k` B `M=96` 持续学习（`K: 12→60`）上 **`v22 (s3)` 以 `35.43±5.09%`（`g_inh=0.137`）保住第 1**，`v23 (s3)` 为 `26.49±7.32%`（`g_inh=0.624`），查明在 `M=8` 上调高的 `pv_k*` 遇到 `M=96` 更强边界扇入驱动时令 `s202` 过度招募（`actH=73–120`）；三系 `1st-shot` 关键边翻转均仍 `NOT_PROVEN`（`-3.1..+5.2 pp`），直接印证正在运行的 `StreamLM v24` 的必要性！ |
| `basic-mind`（3D 身体与语音） | `main` @ `e3b3704` · 单仓 Wiki `97P` 封存基线 | `240–552 B` 3D 断肢自愈（$p = 5.02\times 10^{-5}$）、`M=8→64` 零重训扩容、`24-DoF` 灵巧手与 `16 kHz` 内心独白已归档封版停驻 |

---

## 二、已确立的四大系统与科学运行铁律

1. **GPU 演化厂与 CPU+NVMe 实飞台严格分工（SpaceX 飞轮）**：
   - **GPU 线（`StreamLM`）承担 100% 的 DNA 演化**，只在极简、字母表无关的通用电流端口（`M=8`，`Arm C × 3 籽`）上用物理代谢与多跳生态锤炼 `< 2 KB` 局部算子；
   - **CPU+NVMe 线（`IFT`）严格零 DNA 演化、零 DNA 改写**，直接装填 GPU 线出厂的冻结 `.bin` DNA，在持久化 `int8` 与 `1.04B+` NVMe 活体脑上跑百万字节培养与 `M=96+` ASCII 交互实飞，抓出真实生命周期 Max-Q 瓶颈反哺下一代演化环境。
2. **同质端口电流不变律（“所有输入输出都是电流”）**：
   - 因 `C_theta` 与 `L_phi` 在全图完全共享参数且无端口号/层号，`8` 根玩具电流线、`42` 根 ASCII 线与 `96` 根全 ASCII 线在数学上同构（已在 `IFT-2B` 以 `0` 改动 `77.8%` / `74.8×` 盲猜严格证真）。**严禁为特定字符集或外设单独演化专用 DNA**。
3. **硅基活体脑无“衰老期”与艾宾浩斯节省（时间平移不变稳态）**：
   - 硅基持续学习大脑不存在生物“老年衰退”，只有 **① 从 `W=0` 萌发扩容（Bootstrapping）** 与 **② 无衰老稳态运行（Immortal Non-Senescent Steady State）** 两个物理区间；长期不用的孤立冷僻事实自然按艾宾浩斯曲线让出突触动态范围，但保留 1–3 次重现即迅速恢复的深层结构迹（“温故而知新”），同时当前活跃章节在线吸收率保持平坦不退化。
4. **两阶段战略重心锁定（现阶段 100% 攻坚“单脑智人级 DNA 演化”，成年分叉文化留作终局乘数）**：
   - **现阶段唯一核心靶心（Phase 1 · 单体智人级 `StreamDNA / StreamLM` 演化）**：在单颗大脑自身的在线学习、因果推理、感官运动自校准与闭环交互尚未达到智人级个体能力前，**暂停分叉多克隆群体文化支线**，把 GPU 演化厂与 CPU 实飞体检台 100% 聚焦在锤炼**单脑四大智人级在线认知支柱**：
     1. **首次零反馈关系推演与关键边翻转（First-Shot Zero-Feedback & Critical-Edge Swap $D$）**——禁止同题反复奖惩试错背答案；
     2. **真实感官-运动边界自校准（`x_ext[OFF_PHON] ≡ 0` 纯耳蜗输入 + 婴儿咿呀发声听回声 + `1:1` 老师教一句、个体跟读一句）**——切除听讲期外部声带强钳位；
     3. **跨词保序工作记忆（FIFO vs LIFO Compositional Working Memory）**——在 `K=4` 向量胞体已保住 `6` 拍前首词的基础上攻克正序组合读出；
     4. **闭环主动交互（$a_t \to o_{t+1}$ Action-Changes-Observation）**——个体主动试探/提问动作因果改变下一拍环境观测。
   - **涌现式 Scaling Law 纪律（防 Goodhart 铁律）**：跨过 $N_c$ 奇点的等权双尺度 Chinchilla 配比演化（`0.5 F(N=256, K=16) + 0.5 F(N=1024, K=32)`）仅用于消除小脑 `g_inh ≡ 0` 不可观测盲区；**严禁将“斜率差 $F_{\text{large}} - F_{\text{small}}$”直接放入损失函数做人为监督，亦严禁向局部建边公式传入全局宏观深度参数 `n_depth`**——`2k / 4k / 16k+` 的扩容斜率必须作为局部尺度不变律下的**纯粹盲测涌现结果**接受检验。
   - **远期终局系统乘数（Phase 2 · 待单体 DNA 具备智人级能力后启用）**：保留硅基原生 `< 330 ms` 成年连接组分叉（`fork_from()`，不套用生物新生儿 `W=0` 抹除限制）平行探索物理前沿并经真实语音汇流（`IFT-8/9` 已完成机制验证封存）。

---

## 三、诚实单列的“脚手架先验账本”总览

- **具身线 `StreamDNA v9.4`**：**零脚手架**（纯零均值冷启动、无显式乘法外壳、无层号/节点号、跨宇宙 `perm_all` 全端口盲洗牌）。
- **语言线 `StreamLM` 拆拐杖进度**：
  - ~~1. 非零暖启动逻辑门（`24*x_in`、`c_b2`）与外壳 `g_nmda`/`mg_unblock`~~：**已在 `v11` 彻底切除**（100% 零均值高斯冷启动）；
  - ~~2. 全局皮层极值稀疏阈值系数 $\sqrt{\ln(N_{\text{hid}}/2)/\ln 64}$~~：**已在 `v12` 彻底切除并写入 AST 禁令**（`0` 次读取 `N_hid`）；
  - ~~3. 局部 `PV+` 手工常数（`0.90 / 12.5 / 0.02`）与高维米尔斯比幅值衰减~~：**已在 `v13`（演化 `pv_p[0..1]` + 加性 `th + g_inh`）与 `v14`（零常数逆米尔斯比增益 `(1 + g_inh)` + 原生 `int8_nearest`）彻底解决**；
  - ~~4. 单窗口 1-tick 封嘴锁（`answered_win == wid`）与固定字母表耦合疑虑~~：`IFT-2B / IFT-3B` 已证真 `M=8→96` 零重训单跳与多跳电流不变性；**`v15` 正在拆除 1-tick 封嘴锁以支持 `L=1..3+` 多拍序列发声**；
  - **5. 下一轮（`StreamLM v16` + `Starship IFT-4B`）强制切除的三项灰色拐杖（用户已拍板锁定）**：
    1. **切除多拍发声“逐拍喂食（`e_win / L`）”引导** $\longrightarrow$ `v16` 改为 **100% 整词终端物理结算**（中间拍零奖励，只有完整吐对全部序列才获猎物热量），并同步引入 **1–5 拍变长 + 共享前缀输入电流串**，零分词器/零词边界缓冲；
    2. **切除 `IFT-4A` 的“`2,976` 块 + `204` 丝状伪足”硬拆分常数与手工触发阈值** $\longrightarrow$ `IFT-4B` 升级为**全页同质零元自动回收动态稀疏表（`W=0 && S2=0 && S1=0` 即为空闲态，无 `204` 人为上限）**；
    3. **彻底废除 C++ 手写占空比扩脑（`Arm 4` `measure_active_column_occupancy` 仅作一次性诊断对照后删除）** $\longrightarrow$ 实飞主线直接采用**大容量成年脑直启（`N = 65k / 262k+`）**，胚胎生长仅认 `C_theta` 原生演化的 `trophic > 0.5`；
  - 6. 单向感觉感受器胚胎随机投射与听觉-发声镜像边界端口：透明保留，待多拍变长词收口后推进 `Byte-256` / `perm_all` 盲端口与确定性沙盒闭环。
