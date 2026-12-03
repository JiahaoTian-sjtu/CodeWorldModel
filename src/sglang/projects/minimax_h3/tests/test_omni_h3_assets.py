import json
from pathlib import Path
import subprocess
import sys

import pytest

from inference.omni_h3_assets import prepare_native_bundle, read_native_bundle

ROOT = Path(__file__).resolve().parents[1]
DECODER_CONFIG = dict(embed_dim=24, pixel_norm_type='imagenet',
                      decoder_kwargs=dict(in_channels=24, out_channels=3))
HF_CONFIG = {'_class_name': 'MiniMaxH3Transformer3DModel', '_diffusers_version': '0.40.0',
             'hidden_size': 5376, 'num_refiner_layers': 2}


@pytest.fixture
def release(tmp_path):
    """Directory layouts of the three public downloads, with placeholder payloads."""
    weights, h3, streamrender = (tmp_path / name for name in ('invoker-render', 'Ref2VA', 'StreamRender-H3'))
    weights.mkdir()
    (weights / 'config.json').write_text(json.dumps(HF_CONFIG))
    shards = [f'diffusion_pytorch_model-0000{i}-of-00002.safetensors' for i in (1, 2)]
    for shard in shards:
        (weights / shard).write_bytes(b'shard')
    (weights / 'diffusion_pytorch_model.safetensors.index.json').write_text(json.dumps(
        dict(metadata={}, weight_map={'a.weight': shards[0], 'b.weight': shards[1]})))
    for name in ('text_encoder', 'video_vae/source', 'processor'):
        (h3 / name).mkdir(parents=True)
    (h3 / 'video_vae/config.json').write_text('{}')
    (h3 / 'video_vae/source/model.safetensors').write_bytes(b'vae')
    (h3 / 'text_encoder/config.json').write_text('{}')
    (h3 / 'text_encoder/model-00001-of-00001.safetensors').write_bytes(b'qwen')
    (h3 / 'text_encoder/model.safetensors.index.json').write_text(json.dumps(
        dict(metadata={}, weight_map={'q.weight': 'model-00001-of-00001.safetensors'})))
    (h3 / 'processor/preprocessor_config.json').write_text('{}')
    for relative in ('causal_decoder', 'configs', 'tae'):
        (streamrender / relative).mkdir(parents=True)
    (streamrender / 'causal_decoder/causal_vit24_step6000.safetensors').write_bytes(b'decoder')
    (streamrender / 'tae/taeh3_official.pth').write_bytes(b'tae')
    (streamrender / 'configs/runtime.json').write_text(json.dumps(dict(inference=dict(models=dict(
        video_decoder=dict(args=dict(decoder_config=DECODER_CONFIG)))))))
    return dict(weights=weights, h3=h3, streamrender=streamrender, state_reservation_bytes=1 << 30)


def test_bundle_carries_the_released_contract(tmp_path, release):
    output = tmp_path / 'bundle'
    manifest = prepare_native_bundle(output, **release)
    assert read_native_bundle(output) == manifest
    assert manifest['recipe'] == json.loads((ROOT / 'configs/recipes/omni-h3-cwm.json').read_text())
    assert manifest['system_prompt'] == (ROOT / 'configs/system_prompt.txt').read_text(encoding='utf-8').strip()
    assert manifest['system_prompt'].startswith('Generate a video from the first-frame reference image')
    assert manifest['canvas'] == dict(height=768, width=1344, proxy_height=256, proxy_width=448)
    assert manifest['cwm'] == dict(proxy_resize='nearest', proxy_encode_width=1344,
                                   proxy_encode_height=768, posterior='mean')
    assert manifest['codec_parallel'] == dict(encoder_ranks=[2, 3, 6, 7], decoder_ranks=[0, 1, 4, 5])
    assert manifest['dit'] == dict(fuse_first_denoise=True, norm_quality='lossless')
    server = manifest['server_args']
    assert (server['tp_size'], server['ulysses_degree'], server['minimax_h3_adaln_online']) == (1, 8, False)
    assert server['transformer_weights_path'] == str(
        release['weights'].resolve() / 'diffusion_pytorch_model.safetensors.index.json')
    assert server['component_paths'] == dict(transformer=str(output.resolve() / 'transformer'),
        **{name: str(release['h3'].resolve() / name) for name in ('text_encoder', 'video_vae', 'processor')})


def test_bundle_uses_released_decoder_and_transformer_configs(tmp_path, release):
    output = tmp_path / 'bundle'
    codec = prepare_native_bundle(output, **release)['codec']
    assert json.loads(Path(codec['decoder_config']).read_text()) == DECODER_CONFIG
    assert codec['decoder_weights'] == str(
        release['streamrender'].resolve() / 'causal_decoder/causal_vit24_step6000.safetensors')
    assert (codec['encoder'], codec['backend'], codec['spatial_attention_backend']) == ('h3', 'fast', 'fa3')
    assert 'tae_weights' not in codec
    # The loader selects the Diffusers weight-name mapping from the released _class_name.
    assert json.loads((output / 'transformer/config.json').read_text()) == HF_CONFIG


def test_tae_proxy_encoder_uses_the_streamrender_tae(tmp_path, release):
    codec = prepare_native_bundle(tmp_path / 'bundle', proxy_encoder='tae', **release)['codec']
    assert codec['encoder'] == 'tae'
    assert codec['tae_weights'] == str(release['streamrender'].resolve() / 'tae/taeh3_official.pth')


def test_weights_index_may_be_given_directly(tmp_path, release):
    release['weights'] = release['weights'] / 'diffusion_pytorch_model.safetensors.index.json'
    assert prepare_native_bundle(tmp_path / 'bundle', **release)['server_args'][
        'transformer_weights_path'] == str(release['weights'].resolve())


@pytest.mark.parametrize('missing', ['invoker-render/diffusion_pytorch_model-00002-of-00002.safetensors',
    'invoker-render/config.json', 'Ref2VA/video_vae/source/model.safetensors',
    'Ref2VA/text_encoder/model-00001-of-00001.safetensors', 'Ref2VA/processor/preprocessor_config.json',
    'StreamRender-H3/configs/runtime.json', 'StreamRender-H3/causal_decoder/causal_vit24_step6000.safetensors'])
def test_missing_download_fails_before_writing(tmp_path, release, missing):
    path = tmp_path / missing
    path.rmdir() if path.is_dir() else path.unlink()
    with pytest.raises(FileNotFoundError):
        prepare_native_bundle(tmp_path / 'bundle', **release)
    assert not (tmp_path / 'bundle').exists()


def test_h3_parent_directory_resolves_ref2va_subdir(tmp_path, release):
    parent = tmp_path / 'MiniMax-H3'
    parent.mkdir()
    release['h3'].rename(parent / 'Ref2VA')
    release['h3'] = parent
    manifest = prepare_native_bundle(tmp_path / 'bundle', **release)
    assert manifest['server_args']['model_path'] == str((parent / 'Ref2VA').resolve())
    assert manifest['server_args']['component_paths']['video_vae'] == str((parent / 'Ref2VA/video_vae').resolve())


def test_decoder_spatial_attention_can_select_fa2(tmp_path, release):
    codec = prepare_native_bundle(tmp_path / 'bundle', decoder_spatial_attention='fa2', **release)['codec']
    assert codec['spatial_attention_backend'] == 'fa2'


def test_tae_is_only_required_for_the_tae_encoder(tmp_path, release):
    (release['streamrender'] / 'tae/taeh3_official.pth').unlink()
    prepare_native_bundle(tmp_path / 'h3', **release)
    with pytest.raises(FileNotFoundError, match='taeh3'):
        prepare_native_bundle(tmp_path / 'tae', proxy_encoder='tae', **release)


def test_existing_output_is_never_overwritten(tmp_path, release):
    output = tmp_path / 'bundle'
    output.mkdir()
    with pytest.raises(FileExistsError):
        prepare_native_bundle(output, **release)


def test_old_bundle_schema_asks_for_prepare(tmp_path, release):
    output = tmp_path / 'bundle'
    manifest = prepare_native_bundle(output, **release)
    manifest['schema'] = 'h3_omni_native/v1'
    (output / 'native-runtime.json').write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match='prepare'):
        read_native_bundle(output)


def test_cli_writes_bundle_without_heavy_runtime_imports(tmp_path, release):
    script = """
import runpy, sys
from inference import omni_h3_assets
sys.modules['projects.minimax_h3.inference.omni_h3_assets'] = omni_h3_assets
sys.argv = sys.argv[1:]
runpy.run_path(sys.argv[0], run_name='__main__')
assert not {'torch', 'sglang', 'sglang_omni'} & sys.modules.keys()
"""
    output = tmp_path / 'bundle'
    subprocess.run([sys.executable, '-c', script, str(ROOT / 'tools/prepare_omni_h3.py'),
        '--weights', str(release['weights']), '--h3', str(release['h3']),
        '--streamrender', str(release['streamrender']), '--proxy-encoder', 'tae',
        '--output', str(output)], cwd=ROOT, capture_output=True, text=True, check=True)
    manifest = read_native_bundle(output)
    assert manifest['codec']['encoder'] == 'tae'
    assert manifest['state_reservation_bytes'] == 48 << 30


def test_launch_bootstrap_propagates_pythonpath_and_interpreter_bin():
    script = """
import os, runpy, sys
from pathlib import Path
launch = runpy.run_path('tools/launch.py')
launch['bootstrap']()
pypath = os.environ.get('PYTHONPATH', '').split(os.pathsep)
assert str(launch['SGLANG']) == pypath[0]
assert str(launch['SGLANG'] / 'python') == pypath[1]
assert str(launch['OMNI']) == pypath[2]
assert str(Path(sys.executable).parent) in os.environ.get('PATH', '').split(os.pathsep)
"""
    subprocess.run([sys.executable, '-c', script], cwd=ROOT, capture_output=True, text=True, check=True)
