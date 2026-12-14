# Picture and sound specialists

Not everything is text. These specialists sort pictures (a scratched part or a clean one, which of five
products, a full shelf or an empty one) and short sound clips (a knock, a doorbell or a dog; a machine
running normally or rattling; a spoken "yes" or "no"). They run on any computer and need no PyTorch.

## Lay out your files

One folder, with one subfolder per label. The subfolder's name is the label.

    photos/
      scratched/  001.jpg 002.jpg ...
      clean/      001.jpg 002.jpg ...

Pictures can be PNG, JPEG, BMP, GIF or WebP. Sound must be WAV (8, 16, 24 or 32-bit; mono or stereo).
Each label needs at least 4 files; 30 or more each works far better. Clips longer than 30 seconds are
cut at 30.

## Train and use

    python3 -m aistudio data classify photos --as original
    python3 -m aistudio image train --data photos --run runs/parts
    python3 -m aistudio image predict --run runs/parts new/*.jpg

    python3 -m aistudio data classify clips --as original
    python3 -m aistudio sound train --data clips --run runs/noises
    python3 -m aistudio sound predict --run runs/noises today.wav

Training holds back a fifth of each label, scores the model on it and compares that with always guessing
the commonest label. It lists which labels it mixes up. The saved model is then trained on everything.

## What it looks at

- Pictures: a small greyscale copy (shape and layout), colour counts, and which way edges run in each part
  of the picture (outlines and texture).
- Sound: how loud each band of pitch is across the clip and how much that changes, plus overall loudness
  and how hissy it is.

That is enough for clear-cut jobs. It is not enough for faces, handwriting, fine detail, or understanding
speech; Phase 3's neural models are for those.

## Privacy

Photos of people and recordings of voices are personal data. Classify the folder as `sensitive` if it
holds them, and training will refuse it unless you pass `--allow-sensitive` for that run. These
specialists sort sounds; they are not built to tell who is speaking, and should not be used to.
