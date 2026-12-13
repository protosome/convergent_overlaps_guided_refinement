#!/usr/bin/env python3
"""Check the shared checkpoint on CPU, optionally including structural predictors."""
from pathlib import Path
import argparse
import json
import os
import sys

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--predictors', action='store_true',
                        help='Also check S4PRED and ESM2; download missing ESM weights')
    args = parser.parse_args()
    sys.path.insert(0, str(ROOT / 'code/design/guided'))
    os.environ['TORCH_HOME'] = str(ROOT / 'data/predictors/torch')
    os.environ.setdefault('MPLCONFIGDIR', str(ROOT / 'results/.matplotlib'))
    import torch
    from transformer_encoder_model import load_transformer_checkpoint

    torch.set_num_threads(4)
    model = load_transformer_checkpoint(
        ROOT / 'data/checkpoints/guided/model_epoch_1.pth', map_location='cpu').eval()
    records = []
    for length in model.training_lengths:
        with torch.inference_mode():
            result = model(torch.ones((1, 315), dtype=torch.long),
                           overlap_length=length, coding_context=torch.zeros((1, 315, 22)))
        assert result.shape == (1, 315, 27), result.shape
        assert not torch.isnan(result).any()
        assert torch.isfinite(result[:, :length, model.base_token_ids]).all()
        records.append(dict(length=length, output_shape=list(result.shape), finite=True))

    if args.predictors:
        import pandas as pd
        import running_s4pred_batch_fast as predictor
        import esm

        required = [ROOT / f'data/predictors/s4pred/weights/weights_{i}.pt'
                    for i in range(1, 6)]
        missing = [str(path) for path in required if not path.is_file()]
        if missing:
            raise FileNotFoundError('Install predictor assets as described in data/predictors/README.md: '
                                    + ', '.join(missing))
        sequence = pd.read_csv(ROOT / 'examples/pairs.csv').aa_seq_1.iloc[0]
        predictions = predictor._predict_inprocess([(0, sequence)], 'cpu', 1, False)
        assert len(predictions[0]) == len(sequence)
        # fair-esm reuses cached ESM weights and downloads either file if missing.
        predictor_model, alphabet = esm.pretrained.esm2_t12_35M_UR50D()
        predictor_model.eval()
        _, _, tokens = alphabet.get_batch_converter()([('test', sequence)])
        with torch.inference_mode():
            result = predictor_model(tokens, return_contacts=True)
        assert result['contacts'].shape == (1, len(sequence), len(sequence))
        assert torch.isfinite(result['contacts']).all()
        records.append(dict(predictors='S4PRED and ESM2', sequence_length=len(sequence), finite=True))

    (ROOT / 'results').mkdir(exist_ok=True)
    (ROOT / 'results/guided_runtime_check.json').write_text(json.dumps(records, indent=2) + '\n')
    print(json.dumps(records, indent=2))


if __name__ == '__main__':
    main()
