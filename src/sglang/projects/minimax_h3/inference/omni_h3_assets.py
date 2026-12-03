"""Write the native deployment bundle for the released invoker-render checkpoint.

The recipe, system prompt, canvas and topology are constants of this release;
``prepare`` only locates the three published asset trees and records their paths.
"""
import json
from pathlib import Path

MODEL_NAME = 'invoker-render'
SCHEMA = 'h3_omni_native/v2'
CONFIG = Path(__file__).resolve().parents[1] / 'configs'
RECIPE = CONFIG / 'recipes/omni-h3-cwm.json'
SYSTEM_PROMPT = CONFIG / 'system_prompt.txt'
CANVAS = dict(height=768, width=1344, proxy_height=256, proxy_width=448)
# Released weights are Diffusers shards, which require offline AdaLN.
EXECUTION = dict(num_gpus=8, tp_size=1, sp_degree=8, ulysses_degree=8, ring_degree=1,
                 encoder_parallel='auto', attention_backend='fa', minimax_h3_adaln_online=False)
# E4 encodes the next proxy on ranks 2/3/6/7 while DTP4 decodes on ranks 0/1/4/5.
CODEC_PARALLEL = dict(encoder_ranks=[2, 3, 6, 7], decoder_ranks=[0, 1, 4, 5])
CODEC = dict(decoder='causal', backend='fast', compile=False, cuda_graph=False, window=16,
             suffix_sdpa_backend='default', spatial_attention_backend='fa3',
             compact_suffix_kv=False, compile_mode='default', tp_fused_post=False)
# Paths inside the StreamRender-H3 release (huggingface.co/Efficient-Large-Model/StreamRender-H3).
DECODER_WEIGHTS = 'causal_decoder/causal_vit24_step6000.safetensors'
DECODER_CONFIG = 'configs/runtime.json'
TAE_WEIGHTS = 'tae/taeh3_official.pth'
H3_COMPONENTS = ('text_encoder', 'video_vae', 'processor')


def read_system_prompt():
    return SYSTEM_PROMPT.read_text(encoding='utf-8').strip()


def prepare_native_bundle(destination, *, weights, h3, streamrender,
                          state_reservation_bytes, proxy_encoder='h3',
                          decoder_spatial_attention='fa3'):
    if proxy_encoder not in ('h3', 'tae'):
        raise ValueError('proxy_encoder must be h3 or tae')
    if decoder_spatial_attention not in ('fa3', 'fa2'):
        raise ValueError('decoder_spatial_attention must be fa3 or fa2')
    if state_reservation_bytes <= 0:
        raise ValueError('state_reservation_bytes must be positive')
    destination = Path(destination).resolve()
    if destination.exists():
        raise FileExistsError(destination)
    index = _weights_index(weights)
    h3 = _resolve_h3_dir(h3)
    streamrender = Path(streamrender).resolve()
    codec = dict(CODEC, encoder=proxy_encoder, spatial_attention_backend=decoder_spatial_attention,
                 decoder_weights=str(streamrender / DECODER_WEIGHTS),
                 decoder_config=str(destination / 'decoder-config.json'))
    required = [
        streamrender / DECODER_WEIGHTS,
        streamrender / DECODER_CONFIG,
        h3 / 'video_vae/config.json',
        h3 / 'video_vae/source/model.safetensors',
        h3 / 'text_encoder/config.json',
        h3 / 'processor/preprocessor_config.json',
    ]
    if proxy_encoder == 'tae':
        codec['tae_weights'] = str(streamrender / TAE_WEIGHTS)
        required.append(streamrender / TAE_WEIGHTS)
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError('missing release assets (see docs/INFERENCE.md): ' + ', '.join(missing))
    _check_text_encoder_weights(h3 / 'text_encoder')
    runtime = json.loads((streamrender / DECODER_CONFIG).read_text(encoding='utf-8'))
    decoder_config = runtime['inference']['models']['video_decoder']['args']['decoder_config']
    manifest = dict(schema=SCHEMA, model_name=MODEL_NAME,
        recipe=json.loads(RECIPE.read_text(encoding='utf-8')),
        system_prompt=read_system_prompt(), canvas=dict(CANVAS),
        server_args=dict(EXECUTION, model_path=str(h3), model_variant='ref2va',
            nnodes=1, dp_size=1, enable_cfg_parallel=False, cfg_parallel_degree=1,
            kv_gather_degree=1, transformer_weights_path=str(index),
            component_paths=dict(transformer=str(destination / 'transformer'),
                **{name: str(h3 / name) for name in H3_COMPONENTS})),
        codec=codec, codec_parallel=CODEC_PARALLEL, state_reservation_bytes=state_reservation_bytes,
        dit=dict(fuse_first_denoise=True, norm_quality='lossless'),
        # The 448x256 proxy is nearest-upscaled to the output canvas before encoding.
        cwm=dict(proxy_resize='nearest', proxy_encode_width=1344, proxy_encode_height=768,
                 posterior='mean'))
    (destination / 'transformer').mkdir(parents=True)
    files = {
        'config.json': {'architectures': ['MiniMaxH3CausalDiTModel']},
        'decoder-config.json': decoder_config,
        'transformer/config.json': json.loads(index.with_name('config.json').read_text(encoding='utf-8')),
        'native-runtime.json': manifest,
    }
    for relative, value in files.items():
        (destination / relative).write_text(json.dumps(value, indent=2) + '\n', encoding='utf-8')
    return manifest


def _resolve_h3_dir(h3):
    """Accept either MiniMax-H3/Ref2VA or the parent MiniMax-H3 download directory."""
    path = Path(h3).resolve()
    ref2va = path / 'Ref2VA'
    if (not (path / 'video_vae/source/model.safetensors').is_file()
            and (ref2va / 'video_vae/source/model.safetensors').is_file()):
        return ref2va
    return path


def _check_text_encoder_weights(directory):
    index = directory / 'model.safetensors.index.json'
    if index.is_file():
        shards = set(json.loads(index.read_text(encoding='utf-8'))['weight_map'].values())
        missing = sorted(name for name in shards if not (directory / name).is_file())
        if missing:
            raise FileNotFoundError(
                f'{len(missing)} of {len(shards)} text_encoder shards are missing, first: {missing[0]}')
        return
    if not any(directory.glob('*.safetensors')):
        raise FileNotFoundError(f'missing text_encoder safetensors weights in {directory}')


def _weights_index(weights):
    """Resolve the shard index from the invoker-render download directory or the index itself."""
    path = Path(weights).resolve()
    if path.is_dir():
        path = path / 'diffusion_pytorch_model.safetensors.index.json'
    if not path.is_file() or not path.with_name('config.json').is_file():
        raise FileNotFoundError(f'{path} and its config.json are required; download the invoker-render weights')
    shards = set(json.loads(path.read_text(encoding='utf-8'))['weight_map'].values())
    missing = sorted(name for name in shards if not path.with_name(name).is_file())
    if missing:
        raise FileNotFoundError(f'{len(missing)} of {len(shards)} weight shards are missing, first: {missing[0]}')
    return path


def read_native_bundle(model_path):
    manifest = json.loads((Path(model_path) / 'native-runtime.json').read_text(encoding='utf-8'))
    if manifest.get('schema') != SCHEMA:
        raise ValueError('unsupported bundle; re-run `invoker_render.py prepare` with this release')
    return manifest
