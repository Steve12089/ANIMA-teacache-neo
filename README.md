# anima-teacache

为 Forge Neo (sd-webui-forge-classic, neo 分支) 的 **Anima** 模型接入 [ComfyUI-Anima-TeaCache](https://github.com/CocyNoric/ComfyUI-Anima-TeaCache) 加速:缓存并复用 Anima DiT 中间层输出,在画质几乎不变的情况下跳过部分计算,采样速度约提升 1.2~2 倍

## 功能

- 完整移植 `AnimaTeaCacheRuntime`,
- 带 9 组官方推荐预设,选完即用;也可完全手动调参
- 开关即时生效(Apply 设置即可,无需重启)
- 只在 Anima 架构模型上生效,其他模型不受任何影响

## 安装

1. 将本目录放入 `extensions`
2. 重启 WebUI

## 使用

1. 打开 **设置 → Anima**,勾选 **TeaCache: Enable**
2. 选择一个 **Preset**,或选择 Custom 后手动调整三个参数
3. 低显存(如 2GB)建议 **Cache Device** 保持 `cpu`,显存充裕时可换 `cuda` 获得更高加速
4. 回到生成页正常出图即可,无需做任何其他操作

## 调试

- 勾选设置里的 **TeaCache: Debug Log**,控制台会逐 step 打印缓存决策与耗时(step、命中/全算、毫秒)
- 每轮生成结束时打印汇总行:`calls / full / cached(命中率)`,以及 `step_info_missing / layout_missing / schedule_reset / signature_reset` 计数,用于定位"没有加速"的原因
- 也可用环境变量 `ANIMA_TEACACHE_DEBUG=1` 开启,效果相同

## 预设表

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

### 实测量化(SPEED 采样器,Euler a 基底,CFG 4,25 步,512×512 起步)

- Euler a 是祖传(ancestral)采样器,**每一步都会重新注入随机噪声**,导致相邻步的相对 L1 距离高达 0.49~0.97(距离主要由噪声注入贡献,而非内容变化),经多项式折算后单步距离约 0.84~6.1,
- 因此上游给 Euler a 的 0.75/0.85 阈值在本配置下几乎必然零命中(实测 12% 命中,且都是贴线侥幸过关)
- 本插件按实测将 Euler a 三档上调为 1.0/1.5/2.5:
  - `1.0`:约 45~50% 命中(只缓存 rel≈0.5 的中后段,画质最稳)
  - `1.5`:约 55~65% 命中(缓存到 rel≈0.61)
  - `2.5`:约 65~70% 命中(缓存到 rel≈0.66,代价是更高的画质风险)
  -实际测试下来，祖先采样器在此表现都不好，即使抬高阈值让缓存命中率提升，然而对质量的损失非常大。因此我强烈建议使用相对稳定的euler,ER SDE等采样器
- 前几步(高噪声区)距离高达 2~6,任何合理阈值都不会缓存,属正常现象
- **确定性采样器(Euler / DPM 等)没有噪声注入问题**,0.05~0.075 阈值即可稳定命中,若追求加速优先建议换用 Euler 基底

## 工作原理

- 首尾步(step 0 与最后一步)始终完整计算,保证收敛正确
- 每步计算第一个 Block 的调制后输入,与缓存对比相对 L1 距离,按 Anima 特有系数(多项式)折算累积距离
- 累积距离未超过阈值时,直接复用上一步的残差,跳过全部 Block;超过阈值则完整计算并刷新缓存
- 采样器、步数、批大小、图像尺寸等任何变化都会自动重置缓存,不会串扰

## 注意事项

- 阈值越高加速越明显,但画质损失越大;请先选择与当前采样器匹配的预设,再逐档上调观察
- 切换采样器 / 修改步数后缓存会自动重置,无需手动清理
