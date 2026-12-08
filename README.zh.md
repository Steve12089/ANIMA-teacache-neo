# anima-teacache

[English](README.md) | **中文**

为 Forge Neo（[sd-webui-forge-classic](https://github.com/Haoming02/sd-webui-forge-classic) 的 `neo` 分支）上的 **Anima** 模型提供 TeaCache。

移植自 [ComfyUI-Anima-TeaCache](https://github.com/CocyNoric/ComfyUI-Anima-TeaCache)。缓存并复用 Anima DiT 的 Block 残差，跳过部分前向计算。典型加速 **1.2x-2x**，画质损失很小。

## 功能

- 完整移植上游 runtime：同一套系数多项式、同一套判定规则
- 9 组预设，也支持完全手动调参
- **高分辨率阈值倍数**：用于中途改变 latent 分辨率的采样器（SPEED 等）。不加这个参数，分辨率提升后缓存完全无法命中
- 设置即时生效，无需重启
- 只在 Anima 模型上生效，其他架构不受影响

## 安装

1. 把本目录放进 `extensions/`
2. 重启 WebUI

## 使用

1. 打开 **设置 -> Anima**，勾选 **TeaCache: Enable**
2. 选一个 **Preset**，或选 `Custom` 后自己调三个参数
3. 低显存（如 2 GB）保持 **Cache Device** 为 `cpu`；显存充裕时 `cuda` 更快
4. 正常出图即可

## 参数

| 参数 | 范围 | 默认 | 说明 |
| --- | --- | --- | --- |
| Enable | 开关 | 关 | 总开关 |
| Preset | 10 项 | Custom | 从预设载入阈值 / 起始 / 结束 |
| Rel L1 Thresh | 0 - 3.0 | 0.20 | 距离阈值，越高越快、画质风险越大 |
| Start Percent | 0 - 1 | 0.0 | 该进度之前不做缓存判定 |
| End Percent | 0 - 1 | 1.0 | 该进度之后不做缓存判定 |
| Cache Device | cpu / cuda | cpu | 残差缓存的位置 |
| Debug Log | 开关 | 关 | 每步一行日志，并在每轮结束打印汇总 |
| Highres Mult | 1.0 - 6.0 | 1.0 | latent 分辨率变大后的阈值倍数，`1.0` 即原生行为 |

## 预设

| 采样器 | 档位 | Rel L1 | Start | End |
| --- | --- | --- | --- | --- |
| Euler a | Conservative | 1.0 | 0% | 100% |
| Euler a | Balanced | 1.5 | 0% | 100% |
| Euler a | Aggressive | 2.5 | 0% | 100% |
| ER SDE | Conservative | 0.15 | 0% | 100% |
| ER SDE | Balanced | 0.20 | 0% | 100% |
| ER SDE | Aggressive | 0.35 | 0% | 100% |
| Euler | Conservative | 0.05 | 0% | 100% |
| Euler | Balanced | 0.075 | 30% | 100% |
| Euler | Aggressive | 0.075 | 10% | 100% |

Euler a 是祖传采样器，每步都会重新注入噪声，因此阈值需要高得多。确定性采样器 0.05-0.075 即可稳定命中，追求速度请优先用 Euler 或 ER SDE。

## 渐进分辨率采样器（SPEED 等）

把 **Highres Mult** 设成大于 `1.0` 的值。实测环境为 SPEED + UniPC Adv bh2、order 2、20 步、768x1024：

| Highres Mult | 低分辨率命中 | 全分辨率命中 | 总耗时 |
| --- | --- | --- | --- |
| 1.0 | 9/13 | 1/7 | 4:30 |
| 3.0 | 9/13 | 约 2/7 | 3:00 |

相对同配置关掉 TeaCache 约 1.5 倍；相对 26 步 ER SDE 的老基线（5:00）约 1.7 倍。

开启 Debug Log，读全分辨率段的 `scaled` 值，取一个足够大的倍数，让典型单步不再单独超过阈值。

## 调试

- 勾选 **Debug Log**：每个 step 打印一行，含缓存决策、耗时，以及距离计算的全部中间量（`rel_l1`、`scaled`、累积 `dist`、生效 `thresh`）
- 每轮生成结束打印汇总：`calls / full / cached（命中率）`，以及 `step_info_missing / layout_missing / schedule_reset / signature_reset` 计数。这些是判断有没有加速、以及为什么没加速的依据
- 环境变量 `ANIMA_TEACACHE_DEBUG=1` 等效
- 汇总打印后计数器清零，每次生成只报告自己那一轮的数字

## 注意事项

- 阈值越高越快，画质风险也越大。先按采样器选预设，再逐档上调并看图
- 切换采样器、步数、批大小或图像尺寸时缓存会自动重置，不需要手动清理
- 与 SPEED 叠加时，两者收益是相加而非相乘，因为部分针对同一份冗余。调整顺序建议：先定 SPEED 的 delta，再调 TeaCache 阈值，最后调 Highres Mult
- `Highres Mult` 在原生 TeaCache 中没有对应物，只在渐进分辨率采样器下有意义

## 许可

与上游一致。若仓库内有 `LICENSE` 则以其为准，否则视为 MIT。