# Dynamic Hybrid Rollout

动态 Hybrid 在训练空闲时把训练 GPU 临时交给 rollout，训练样本就绪后收回 GPU。

- [configs](configs/) 保存独立的固定和动态实验配置。
- [scripts](scripts/) 包含启动和 GPU 利用率分析脚本。
- [docs](docs/dyna-hybrid.md) 记录启动方式、TP1 和 TP4 对照及空置分析。
