"""Prepare the GigaAM v4 ONNX model for Voice Assist."""

import argparse
import shutil
from pathlib import Path

import numpy as np
import onnx
import sentencepiece
from safetensors import safe_open


def extract_encoder(source: Path, target: Path):
    model = onnx.load(source)
    # Both pinned exports expose this tensor before the two RNNT head projections.
    encoded = '/Cast_13_output_0'
    if not any(value.name == encoded for value in model.graph.value_info):
        model.graph.value_info.append(
            onnx.helper.make_tensor_value_info(encoded, onnx.TensorProto.FLOAT,
                                               ['batch_size', 768, 'encoded_frames'])
        )
    encoder = onnx.utils.Extractor(model).extract_model(
        ['audio_signal', 'length'], [encoded, 'encoded_len']
    )
    encoder.graph.node.append(onnx.helper.make_node('Identity', [encoded], ['encoded']))
    encoder.graph.output[0].name = 'encoded'
    onnx.checker.check_model(encoder)
    onnx.save(encoder, target)


def export_head(weights: Path, target: Path):
    with safe_open(weights, framework='np') as model:
        def read(name):
            return model.get_tensor('model.heads.e2e.' + name)

        embed = read('decoder.embed.weight')
        # PyTorch stores gates as i, f, c, o. The Voice Assist decoder uses i, o, f, c.
        gates = np.array([0, 3, 1, 2])

        def reorder(weight):
            return weight.reshape(4, -1, *weight.shape[1:])[gates].reshape(weight.shape)

        np.savez(target, embed=embed,
                 lstm_w=reorder(read('decoder.lstm.weight_ih_l0')),
                 lstm_r=reorder(read('decoder.lstm.weight_hh_l0')),
                 lstm_b=reorder(read('decoder.lstm.bias_ih_l0') + read('decoder.lstm.bias_hh_l0')),
                 enc_w=read('joint.enc.weight').T, enc_b=read('joint.enc.bias'),
                 pred_w=read('joint.pred.weight').T, pred_b=read('joint.pred.bias'),
                 out_w=read('joint.joint_net.1.weight').T, out_b=read('joint.joint_net.1.bias'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('official', type=Path, help='official RNN-T checkpoint directory')
    parser.add_argument('onnx', type=Path, help='full-context INT8 ONNX directory')
    parser.add_argument('--fp16', type=Path, help='full-context FP16 encoder file')
    parser.add_argument('--output', type=Path,
                        default=Path(__file__).resolve().parents[1] / 'models/onnx/gigaam-v4')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    extract_encoder(args.onnx / 'v4_rnnt_encoder.int8.onnx', args.output / 'encoder.int8.onnx')
    if args.fp16:
        extract_encoder(args.fp16, args.output / 'encoder.fp16.onnx')
    export_head(args.official / 'model.safetensors', args.output / 'rnnt_head.npz')
    tokenizer = sentencepiece.SentencePieceProcessor(
        model_file=str(args.official / 'e2e_tokenizer.model')
    )
    with (args.output / 'vocab.txt').open('w', encoding='utf-8', newline='\n') as file:
        for token in range(tokenizer.get_piece_size()):
            piece = '⁇' if tokenizer.is_unknown(token) else tokenizer.id_to_piece(token)
            file.write(f'{piece} {token}\n')
    shutil.copyfile(args.onnx / 'v4_rnnt_mel.npz', args.output / 'mel.npz')
    shutil.copyfile(args.official / 'LICENSE', args.output / 'LICENSE')


if __name__ == '__main__':
    main()
