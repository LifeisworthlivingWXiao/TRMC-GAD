# 发布前验证记录

| 检查 | 结果 |
|---|---|
| 开源目录核心测试 | 54 通过，2 项需要历史 UCI 文件的测试未选中 |
| CPU 合成示例 | R1 和 e00 均完成训练、评分与指标导出 |
| MathOverflow 官方开发前缀 | 固定前缀 SHA-256、时间边界、匹配覆盖率和 Strict Dual-Novel 门槛通过 |
| MathOverflow 开发模型 | SimpleCount（CPU）和 R1（CUDA BF16）均完成 |
| 正式实验源代码与配置 | 复核发布目录中的冻结源文件指纹 |

正式评估的独立复算范围见 [Phase 4 回执](mathoverflow/independent_recomputation.json)。上述发布验证使用合成输入和允许的开发前缀。
