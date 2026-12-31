# VIVA-QD 技术文档

本目录包含 VIVA-QD 实现的技术参考文档。

## 目录

| 文档 | 描述 |
|----------|-------------|
| [architecture.md](architecture.md) | 系统架构、数据流、组件详情 |
| [api_reference.md](api_reference.md) | 所有模块的完整 API 文档 |
| [performance_guide.md](performance_guide.md) | 优化、调优、基准测试 |

## 快速链接

### 架构

- [系统图](architecture.md#系统图)
- [Gleam 应用层](architecture.md#1-gleam-应用层)
- [Rust NIF 接口](architecture.md#31-nif-接口nativeviva_glandssrclibrs)
- [CUDA 计算层](architecture.md#4-cuda-计算层)
- [数据流](architecture.md#数据流)

### API 参考

- [viva/neural/neat](api_reference.md#vivaneuralneat) - NEAT 神经进化
- [viva/neural/holomap](api_reference.md#vivaneuralholomap) - MAP-Elites
- [viva/neural/glands](api_reference.md#vivaneuralglands) - GPU HRR 运算
- [viva/lifecycle/burn_physics](https://github.com/gabrielmaialva33/viva/blob/master/src/viva/lifecycle/burn_physics.gleam) - 旧版物理仿真辅助函数

### 性能

- [批大小优化](performance_guide.md#批大小优化)
- [并行化策略](performance_guide.md#并行化策略)
- [内存优化](performance_guide.md#内存优化)
- [常见问题](performance_guide.md#常见性能问题)

## 获取帮助

1. 查看 [API 参考](api_reference.md)中的函数签名
2. 阅读[架构](architecture.md)以理解系统
3. 参阅[性能指南](performance_guide.md)了解优化方法
4. 针对 bug 或疑问提交 GitHub issue

## 参与贡献

添加新文档时：

1. 遵循现有格式和风格
2. 在适用时包含代码示例
3. 使用新条目更新本 README
4. 确保所有链接均为相对链接且可用
