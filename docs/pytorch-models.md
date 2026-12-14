# PyTorch models

The College's first two model types (logreg and embedbag) are plain numpy and run anywhere. Two more
use PyTorch. Install it with `pip install "aistudio[torch]"`; everything else keeps working without it.

| Model type | What it is | Good for |
|---|---|---|
| `tinyformer` | A small transformer (2 layers, 4 heads, 64 wide, about 1 million weights) trained from scratch | Text where word order changes the meaning, such as "the cat chased the dog" against "the dog chased the cat" |
| `embedhead` | A sentence embedding (the average of learned word vectors) with a small two-layer head | Fast training on a laptop; a step up from the numpy models when you have a few thousand examples |

Both are trained on your own data from scratch, so nothing is downloaded.

## Train, test and use one

```
aistudio family device                                    # which device and batch size it would use here
aistudio family train-torch runs/tf data/train.jsonl --val data/val.jsonl
aistudio family train-torch runs/eh data/train.jsonl --family embedhead --epochs 20
aistudio predict text --run runs/tf --text "where is my parcel?"
aistudio family bench data/all.jsonl --torch              # logreg, embedbag, tinyformer and embedhead on one split
```

`predict text`, `predict batch`, `predict stream` and calibration work with these runs the same way as
with the numpy ones.

Options for `train-torch`: `--epochs`, `--lr`, `--dim`, `--layers`, `--heads`, `--max-len` (tokens per text),
`--vocab` (hash buckets), `--batch auto|N`, `--device auto|cpu|cuda|mps`, `--seed`.

## Graphics cards

`--device auto` uses an NVIDIA card (CUDA) first, then an Apple-silicon GPU (MPS), then the CPU. The starting
batch size comes from the card's memory, using the same tiers as `aistudio hardware`. If the card runs out of
memory during training, the batch is halved and the epoch starts again, down to a batch of one.

## How text becomes numbers

Words and punctuation are lower-cased and hashed with BLAKE2b into `vocab` buckets; position 0 holds a start
token. There is no vocabulary file, and the rule is written into each run's `family.json`, so any other program
can repeat it exactly.

## Saving and safety

Weights are saved as an `.npz` of arrays through the same code as every other run, and are encrypted when the
workspace uses a key. They are never saved with `torch.save`, because loading a pickle file can run code.

## Export to ONNX

```
pip install "aistudio[onnx]"
aistudio family export-onnx runs/tf -o export/model.onnx
```

This writes `model.onnx` (inputs `input_ids` and `attention_mask`, both whole numbers of shape
[batch, max_len]; output `probabilities`) and `model.tokenizer.json` with the labels and the tokenizer rule, so
ONNX Runtime in another language or on a phone can give the same answers. The CI checks the exported model
against PyTorch to four decimal places.

## Not yet

- `aistudio serve` and the model registry still serve the numpy logistic-regression format only. Use
  `predict batch`, or export to ONNX, for these runs.
- `aistudio portable` (one file with nothing installed) covers the numpy models only.
- Fine-tuning a large pretrained model (DistilBERT and similar) needs those weights downloaded from a model hub,
  which this build does not do.
