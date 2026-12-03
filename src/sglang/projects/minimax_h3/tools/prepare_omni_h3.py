"""Prepare an invoker-render deployment bundle from the three downloaded model releases."""
import argparse

from projects.minimax_h3.inference.omni_h3_assets import prepare_native_bundle


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--weights', required=True,
        help='inclusionAI/invoker-render-1.0 download directory (DiT shards and config.json)')
    parser.add_argument('--h3', required=True,
        help='MiniMax-H3 Ref2VA directory with text_encoder/, video_vae/ and processor/')
    parser.add_argument('--streamrender', required=True,
        help='StreamRender-H3 directory with causal_decoder/ and configs/runtime.json (and tae/ for --proxy-encoder tae)')
    parser.add_argument('--proxy-encoder', choices=('h3', 'tae'), default='h3',
        help='Proxy encoder: the H3 Ref2VA VAE (default) or the faster TAE; the first image always uses H3')
    parser.add_argument('--decoder-spatial-attention', choices=('fa3', 'fa2'), default='fa3',
        help='Causal decoder spatial attention backend: vendored FA3 (default, SM90+) or flash-attn FA2')
    parser.add_argument('--state-reservation-gib', type=int, default=48,
        help='GPU memory reserved for one streaming session (default 48)')
    parser.add_argument('--output', required=True, help='New bundle directory')
    return parser.parse_args(argv)


def main():
    args = parse_args()
    prepare_native_bundle(args.output, weights=args.weights, h3=args.h3,
        streamrender=args.streamrender, proxy_encoder=args.proxy_encoder,
        decoder_spatial_attention=args.decoder_spatial_attention,
        state_reservation_bytes=args.state_reservation_gib << 30)
    print(args.output)


if __name__ == '__main__':
    main()
