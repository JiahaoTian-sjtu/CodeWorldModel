# Invoker-Render inference contract / 推理约定

## Default model contract / 默认模型契约

The default inference path uses the CWM causal recipe described below. Keep the recipe, checkpoint layout, conditioning assets, and runtime configuration compatible when preparing a bundle.

默认推理路径采用下表中的 CWM 因果生成契约。准备 bundle 时，需保持 recipe、checkpoint 布局、条件资产与运行配置一致。

| Contract | Value |
| --- | --- |
| Public model name | `invoker-render` |
| Frozen recipe | `configs/recipes/omni-h3-cwm.json` |
| Protocol / position policy | `cwm_causal/v1` / `cwm_frame_aligned_v1` |
| Sampler | Deterministic Euler, 4 steps, shift 12 |
| Conditioning VAE | BF16 encoder; posterior mean, no sampled noise |
| Qwen first-image presentation | Single image |
| Prompt | Frozen system prompt, `configs/system_prompt.txt` |
| Stream windows | Bootstrap 9; regular chunks 5; segment boundaries at latents 45 and 70; EOS short tail |
| History | One cache for proxy and clean video; 12 most recent latents |
| Sink | First latent's proxy and clean video (`sink_latents=1`), pinned next to the recent window |
| Long-stream positions | 47-latent reference; same-frame Proxy and target share coordinates; static prefix recomputed when the shift changes |
| Source / output | 448×256 proxy, nearest resize to 1344×768 before encoding; 1344×768 output |

The shared VAE encoding path applies to both first-image and proxy latents and uses the posterior mean. The request seed only drives the initial target, conditioning and history noise.

Proxy encoding can be selected per bundle with `--proxy-encoder tae`, which uses the TAE released with StreamRender-H3. TAE emits normalized H3 proxy latents through the same realtime stage. The static first image continues to use the full H3 encoder.

`inference/omni_h3_assets.py` holds this contract as constants. `prepare` writes it, with the paths of the three downloaded model releases, into the bundle's `native-runtime.json`; `serve`, `infer` and the browser adapter read it from there.

首图和 Proxy 共享 VAE 编码路径，均取 posterior 均值，不采样噪声。请求 seed 仅用于初始目标噪声、条件噪声与历史噪声。

## Deployment / 部署

The bundle fixes one topology: TP1/Ulysses8, E4 encoder ranks 2/3/6/7, decoder TP4 ranks 0/1/4/5, fast causal decoding with FA3 spatial attention, codec overlap, and CPU RGB delivery. First-denoise fusion and the lossless DiT norm are on. AdaLN is evaluated offline because the released Diffusers weights do not carry online tables. Decoder compile, CUDA Graph and fused post stay off.

部署拓扑固定：DiT TP1/Ulysses8，E4 编码 rank 2/3/6/7，解码 TP4 rank 0/1/4/5，fast 因果解码与 FA3 空间注意力，codec overlap 与 CPU RGB 投递。

Released HF weights are loaded directly; do not apply the training LoRA again. Checkpoint class/QKV detection, FFN conversion, and FP32 RoPE frequency reconstruction are preserved. Keep the upstream architecture names in checkpoint configuration files.

部署命令、依赖、输入格式和输出检查见[部署指南](../../../../docs/INFERENCE.md)。
