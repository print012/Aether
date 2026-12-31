# Aether 的研究来源与贡献边界

Aether 由本仓库独立维护。研究问题、控制实现、实验设计和结果发布由项目维护者负责。本仓库不代表上游项目，研究结论未获上游背书。

## Aether 自身的使用条件

Aether 是独立的非商业研究项目。**项目原创成果仅限非商业使用**，范围包括本仓库发布的原创控制与学习代码、配置、实验数据、评估工具、文档和演示录像。使用、修改、分享以及模型训练等具体条件见 [Aether 非商业使用许可 1.0](LICENSE-Aether-NC)。

Aether 的非商业要求由项目自身提出，即使某项原创成果不涉及 ReflexBody，这项要求也适用。第三方许可独立生效。取得某一方的授权不代表取得了其他方的授权。

## Aether 的研究工作

- **运动控制**。设计分层控制接口，研究步态生成、走跑切换、转向、稳停与局部接触反馈。lattice 阶段冻结 Lattice，分别测量 L4 反射和 L5 经验的贡献。
- **经验学习**。用虚拟人体自己的行动与落点拟合控制意图，比较分项练习、联合练习、低速迁移和错配记忆。
- **实验方法**。调整场地前墙以容纳长路线，开发接触测量、独立重积分、成对验收、失分分析与公开统计核验工具。

## 物理仿真引擎 · MuJoCo

Aether 使用由 **Google DeepMind** 维护的 [MuJoCo](https://github.com/google-deepmind/mujoco) 进行多刚体动力学、碰撞和接触求解。Night02 与 lattice 的运动实验使用原生 MuJoCo 4.2.0，每个物理子步为 5 ms。MuJoCo 引擎本身按 Apache License 2.0 发布，详见 [MuJoCo 官方许可证](https://github.com/google-deepmind/mujoco/blob/main/LICENSE)。

## 虚拟人体模型 · ReflexBody

**武汉光影流明科技有限公司**通过 [HAST-SEC / ReflexBody](https://github.com/sola1039/HAST-SEC) 提供虚拟人体模型及初始站姿。实验采用其中的身体结构、关节和执行器定义。人体定义文件 `body_torque.xml` 和初始站姿文件 `idle_stand.json` 未随本仓库发布。

原项目著作权声明与使用条件见 [ReflexBody 非商业使用许可证 0.2](LICENSE-ReflexBody-NC)。相关派生材料继续遵守原非商业限制。各项上游材料的权利归各自权利人。

## 运动控制模型 · Aether

本文所说的“人体模型”指被控制的仿真身体。Gale、Harbor 和 Lattice 是 Aether 研究中的运动控制策略。局部反射模块与从自采经验拟合的落脚模型也属于 Aether 的研究工作。控制器产生关节目标，运动结果由引擎在人体模型上积分得到。

[第三方声明](Night02/THIRD_PARTY_NOTICES.txt) 和[许可文件](Night02/licenses/)按上游原文保留。其中列出的 WebAssembly 绑定版本和其他软件、模型、数据属于上游发布记录，不能用于判断本仓库实验实际使用的引擎版本。

## 历史与公开范围

[Night02](Night02/) 从[早期研究分支](https://github.com/print012/HAST-SEC/tree/b58730a3f7006a0d799f7958e44625d3a6400268/Aether/Night02) 导入，早期 Git 历史保留在该仓库。[lattice](lattice/) 在独立仓库中继续发布。历史源码里的工程名、工作站路径和运行入口用于追踪实验环境。

公开版包括研究源码、结果表、代表性录像和核验脚本。未发布神经网络权重、私有数据、完整物理状态或工作站环境。复核范围见 [Night02](Night02/verify_public.py) 和 [lattice](lattice/verify_public.py)。
