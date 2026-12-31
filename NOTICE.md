# Aether 的研究来源与贡献边界

Aether 由本仓库独立维护。研究问题、控制实现、实验设计和结果发布由项目维护者负责。本仓库不代表上游项目，研究结论未获上游背书。

## Aether 的研究工作

- **运动控制**。设计分层控制接口，研究步态生成、走跑切换、转向、稳停与局部接触反馈。lattice 阶段冻结 Lattice，分别测量 L4 反射和 L5 经验的贡献。
- **经验学习**。用虚拟人体自己的行动与落点拟合控制意图，比较分项练习、联合练习、低速迁移和错配记忆。
- **实验方法**。调整场地前墙以容纳长路线，开发接触测量、独立重积分、成对验收、失分分析与公开统计核验工具。

## 物理环境与许可

实验使用 [HAST-SEC / ReflexBody](https://github.com/sola1039/HAST-SEC) 提供的物理身体、关节与执行器定义及初始站姿。环境所需的 `body_torque.xml` 和 `idle_stand.json` 未随本仓库发布。物理模型及其他上游材料的权利归各自权利人。

原项目著作权声明与使用条件见 [ReflexBody 非商业使用许可证 0.2](LICENSE-ReflexBody-NC)。相关派生材料继续遵守原非商业限制。[第三方声明](Night02/THIRD_PARTY_NOTICES.txt) 和[许可文件](Night02/licenses/)按上游原文保留，其中列出的软件、模型和数据并非全部随本仓库分发。

## 历史与公开范围

[Night02](Night02/) 从[早期研究分支](https://github.com/print012/HAST-SEC/tree/b58730a3f7006a0d799f7958e44625d3a6400268/Aether/Night02) 导入，早期 Git 历史保留在该仓库。[lattice](lattice/) 在独立仓库中继续发布。历史源码里的工程名、工作站路径和运行入口用于追踪实验环境。

公开版包括研究源码、结果表、代表性录像和核验脚本。未发布神经网络权重、私有数据、完整物理状态或工作站环境。复核范围见 [Night02](Night02/verify_public.py) 和 [lattice](lattice/verify_public.py)。
