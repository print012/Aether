# 冻结版本与来源

本轮有两个有先后关系的冻结节点，不能在单次运行里切换。另保留第一轮公开 Wind 作为配对对照。任何试次使用的文件以自身的 verified.json、相应登记文件和 SHA-256 为准。

| 项目 | Gale | Harbor |
|---|---|---|
| 定位 | 本轮首发，运动主表、成长和调速实验 | 追加研究，改善首帧间距与高速方向控制 |
| 权重 | `models/Gale.npz` | `models/Harbor.npz` |
| 控制代码 | `actorGale.c` | `actorShelter.c` |
| 数组长度 | 31,037,201 | 31,150,017 |
| 指纹 | `a3d98a6e96cf850ad5debdd8532b5a038a3dcd4b97713d4189d919e1b754666c` | `ac126153870cc89b544d0a09fa66bb5f0850df774faf37ab71ab77b917a079b1` |
| 登记文件 | `release.json`、`public/frozen.json` | `harbor.json`、`stride/plan.json` |

`release.json` 中的 only release 是第一次冻结当时的描述。其指纹已进入十多个验收依赖，保持原件。后续的独立研究单列在 `harbor.json`。Wind 在本轮复核使用的权重是 `models/Wind.npz`，其内容指纹与首轮对应归档相同。历史配置中的相对路径保留原貌。

## Gale 组装

从首轮 Wind 的静站、步行与风险网络出发，逐步训练变速窗口、持续奔跑、起步和回走网络。可追溯的主线包括 Shift、River、Seal、Tide、Wide、Axis、Reserve、Arc、Balance 到 TrialLive。开发中出现失败的候选依然保留。具体开发记录、代价与过程见 `DEVELOPMENT.md`、`MILESTONES.md`、`evidence/model_work.csv`、`models` 和 `logs`。

最后组装有一个容易复现错误的细节。Gale0 在 TrialLive 的 105 号通路更新偏置并扩充 960 个末端参数。Gale1 在训练过程中取出了这 960 个落地与回走参数的选定快照。之后同一优化过程的最后输出可能与这次快照不同。正式权重保留 Gale1 中选定的尾部，恢复 TrialLive 的原偏置行，再将 `Move105/bias.npy` 应用到 `tiertune.viewbias` 返回的视图第 14 项。该视图按旧数组尾部计算偏移，落在当前布局的输入行 95，即速度反馈权重，实际修改的并非名义偏置行。正式测量沿用这一真实布局，未把名称当作实现。分别从 TrialLive 和指定快照组装后与 Gale2 逐值比较。锁定程序 `lock.py` 逐字节复制 Gale2 为 Gale。

`verify_source.py` 只读验证上述组装。其目的在于复现实际测量的控制网络，不能通过重跑所有中间训练来保证得到相同的搜索轨迹。主实现不打开 `tmp` 里的优化器状态。

## Harbor 组装

1. **起始姿态。** 从原生重置的公开生成顺序取非连接面不交叠的 96 个训练根、32 个设计验证根。第一条目标由原网络与一层仿射神经反馈相加，输入包含相对静站的各关节位置、相应肩部位置及原网络目标偏差。训练只用实际间距、滑移等物理反馈。之后完全退出这个起始响应。没有给初始关节手动摆姿势，也不以测试种子或碰撞评分选择动作。32 个开发验证根的早期前臂和大腿非负间距从 19/32 增至 32/32。正式组结果另列。
2. **上行过渡。** 以 Practice 中的实发状态为分支起点，修正第 15 个速度过渡专家。父网络已有权重中有 374 个 float32 数改变。原生动作限幅与接口常量逐值相同。
3. **高速方向。** 原有 1.822 m/s 附近的方向反馈保留。用局部动力学、双向周期拟合和闭环训练，在其余五个稳态区间各增加一个 64 × 8 × 44 的神经层。其输入为当下的滤波角速度、角速度变化、低阶交互与因果差分。用 Practice 家族训练平滑移线和较快变向，用 Design 独立选择，不读取 Stride 的任何状态。五档选择码为 `jjjcc`，记录在 `models/Scull/selection.json`。旧数据不能回填新成绩。
4. **版本封存。** 共增加 112,816 个参数，含起始层的 176 个数。所有扩展整合为同一个控制文件和单份权重，不需要同时装入原 Gale。运行 `assembleharbor.py proof` 从源部件恢复权重并逐值比较，核对控制源和 DLL。正式使用固定 `harbor.json`，禁止在试次中改选择码。

## 分层证据

按时间顺序，`public`、`study`、`tempo`、`frequency`、`replication`、`origin` 和 `stride` 分别保留登记及原始记录。足位逆模型在 `study/learners`，上层调速参数在 `frequency/parameters.npy`。它们不属于 Harbor 的测试策略。L5 的成绩只能归到经过实测的 Gale 加对应的足位逆模型。Harbor 的成绩只覆盖单独的 Stride 与另列的旧场地回归。

