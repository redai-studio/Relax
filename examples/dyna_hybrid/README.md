# Dynamic Hybrid Rollout

动态 Hybrid 在训练空闲时把训练 GPU 临时交给 rollout，训练样本就绪后收回 GPU。

- [configs](configs/) 保存独立的固定和动态实验配置。
- [scripts](scripts/) 包含启动和 GPU 利用率分析脚本。
- [使用指南](docs/dyna-hybrid.md) 说明如何启动与恢复、选择配方、配置参数，以及查看借卡日志和复跑 TP4 对照。历史实验结果见 [PR 实验记录](https://github.com/redai-studio/Relax/pull/861#experiment-results)。
