# Aether 项目来源与发布范围

Aether 独立维护五层虚拟人体控制研究。本仓库从 [Night02 公开快照](https://github.com/print012/HAST-SEC/tree/b58730a3f7006a0d799f7958e44625d3a6400268/Aether/Night02) 导入研究成果，原始 Git 历史保留在原仓库。Night02 目录内的分支、工作站路径及运行说明均指当次实验环境。

## 研究基础

本项目使用 [HAST-SEC / ReflexBody](https://github.com/sola1039/HAST-SEC) 提供的物理身体、关节与执行器定义以及初始站姿。实验依赖的 body_torque.xml 和 idle_stand.json 不在本仓库内。Aether 的研究改动涵盖分层控制、神经步态策略、经验学习、场地前墙位置、接触测量及验收工具。该研究由本仓库独立维护，未获上游背书。

原项目著作权及来源声明见 [ReflexBody 非商业使用许可证 0.2](LICENSE-ReflexBody-NC) 和[第三方声明](Night02/THIRD_PARTY_NOTICES.txt)。相关派生材料遵守原非商业限制。第三方声明按上游原文保留，所列软件、模型和数据并非全部随本快照分发。

## 可核验范围

保留 Night02 的原始公开文件清单与哈希，另附上游声明引用的三个许可文件。未随仓库发布神经网络权重、私有数据或完整物理状态。统计验证入口为 [verify_public.py](Night02/verify_public.py)。

## lattice 后续研究

[lattice](lattice/) 延续上述物理身体与非商业许可，包含冻结的 Lattice 控制路径源码、L4 局部反射、L5 经验拟合与配对验收方法。其原始实验路径是历史记录，公开版省略工作站环境、模型权重、完整身体状态及种子表。公开核验见 [lattice/verify_public.py](lattice/verify_public.py)。
