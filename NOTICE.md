# 代码来源和复现边界

- 原生仿真器、模型资源和评分协议来自 [Eter0109/a3_dual_arm_sim](https://github.com/Eter0109/a3_dual_arm_sim/tree/2c36be484fe4f3eb5abc1c73c03597a887ef68fd)，按 README 单独获取。根目录的 LICENSE 保留上游 MIT 许可。
- `sensor/a3_continuability` 和 `sensor/a3_batch_skills` 包含本项目依赖的 A3 RGB-D V7 模块。来源为 A3 团队的定位器代码快照 `c430ff2867f1e2176526afab8533a40bfdb6c9f1` 下的 `examples/sensor_rgbd/bundles/v7/code` 及其 `vendor` 子目录。
- `policy/` 是饼干搬运项目经实测的图像决策与执行代码。分享版将工作目录、API 配置和运行结果输出改为可在独立仓库运行的形式。
- `examples/` 内的录像、逐动作摘要和配对结果来自项目自己的仿真实验。配对回放使用已记录的动作选择。日志摘要只保留复现需要的字段。
