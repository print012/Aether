# Aether · Night02｜连续走跑与足位学习

> **Aether 原创成果仅限非商业使用。** 详见 [Aether 非商业使用许可 1.0](../LICENSE-Aether-NC)。第三方材料各自适用原许可。

[项目首页](../README.md) · [五层架构](../ARCHITECTURE.md) · [下一阶段 lattice](../lattice/)

这一阶段，Aether 研究两个问题。虚拟人体能否在一条不中断的路线中完成走跑和掉头？冻结运动网络后，练习经验能否帮助它踩准指定位置？

在原生 MuJoCo 5 ms 闭环里，Harbor 从静站起步，走、跑、回走、转弯、两次掉头并停稳。高速档实测跑段平均 **2.029 m/s**，32 次均完成并停稳，其中 **29 次**通过从重置首帧开始的全部严格检查。

[成功录像 · Harbor 高速档](media/33_Harbor.mp4) · [失败录像 · 快速变向提前终止](media/41_Abort.mp4) · [实验报告](REPORT.md) · [控制接口](docs/CONTROL.md) · [经验实验](docs/GROWTH.md)

| Harbor 路线 | 完成并安全停稳 | 严格通过 |
|---|---:|---:|
| 主线 1.82 档 | 32/32 | 29/32 |
| 高速 2.04 档 | 32/32 | 29/32 |
| 中间平台后提速 | 32/32 | 29/32 |
| 跑中平滑移线 | 32/32 | 27/32 |
| 快速连续变向 | 24/32 | 20/32 |

**适用范围**　平地、无外力辅助。按预定顺序检查 962 个重置状态，取前 16 个初始无肢体交叠的身体，各测左右起步。32 次来自 16 个家族。两种跑中变向尚未在实测超过 2 m/s 时严格通过。不要把 Gale 的稳定站立后计分与 Harbor 的首帧计分混合。

冻结 Gale 后，L5 学习连续命中 16 个二维足位，完整关联 63/64，打乱状态关联 0/64。八批独立练习复测 236/256 对 0/256。转到跑后落脚，旧经验加一次练习 34/64，错配 30/64，成本相近的直接练习 53/64。当前证据支持精准落脚改善，未证明跨技能学习总成本下降。

## 本公开版如何复核

从本目录运行 Python 3.9+ 的标准库脚本，无需安装模型、MuJoCo 或 GPU。

~~~sh
python verify_public.py
~~~

脚本验证文件 SHA-256（文本统一 LF）、录像与模型和轨迹指纹关联，按 [Stride 逐试次评分](evidence/stride.csv) 检查分母和失败标记，复算各组通过数、速度、旧 Clear 回归与经验对照。视频如未在 GitHub 内嵌播放，请下载原文件。

## 代码与发布范围

- [actorShelter.c](actorShelter.c) 是 Harbor 控制器，[actorGale.c](actorGale.c) 是 Gale 控制器。[模型谱系](docs/LINEAGE.md) 记录二者区别。高速阶段使用 5 ms 反馈修正，运行时无 MPC、候选试算或动作回放。
- [strict.py](strict.py)、[audit_stride.py](audit_stride.py)、[independent.py](independent.py) 展示判定和独立重积分方法。[stones.py](stones.py) 与 [memoryfit.py](memoryfit.py) 展示足位经验的建模及对照。
- 这是研究源码与部分公开证据快照。权重、私有数据、完整原始状态、训练缓存、二进制和本机环境未发布。仅 verify_public.py 是本包独立验证入口，不能据此重积分或重新推理。原始报告及源码保留了工作站路径、未打包的依赖和历史入口，报告中的本机操作说明仅适用于原归档。

## 来源与许可

物理仿真使用 Google DeepMind 维护的 [MuJoCo](https://github.com/google-deepmind/mujoco)。虚拟人体模型和初始站姿由武汉光影流明科技有限公司提供，来自 [ReflexBody](https://github.com/sola1039/HAST-SEC)。Aether 负责本阶段的运动控制与实验评估。

[各部分来源与贡献说明](../NOTICE.md) · [ReflexBody 非商业许可](LICENSE-ReflexBody-NC) · [第三方声明](THIRD_PARTY_NOTICES.txt)
