# LoFTR-in-Tensorflow

### [Project Page](https://rohang9929.github.io/loftr-in-tensorflow/) | [Presentation](https://youtu.be/Gs9Jz6svLko)

LoFTR [[1]](#1) finds matching points between two photos of the same scene, even in areas with little texture. The [original](https://github.com/zju3dv/LoFTR) is written in PyTorch. This is a reimplementation in TensorFlow, with our own training code and trained weights.

![Matches between two photos of the US Capitol](docs/demo.jpg)

*Output of `python demo.py`. Each line joins the same point in both photos, coloured by confidence.*

## Quick start

The full repo is over 2 GB because it includes training data. These commands skip that and download only what the demo needs:

```bash
git clone --depth 1 --filter=blob:none --no-checkout https://github.com/RohanG9929/LoFTR-in-Tensorflow.git
cd LoFTR-in-Tensorflow
git sparse-checkout set --no-cone '/*' '!/src/training/datasets/' '!/other/weights_from_pyTorch/'
git checkout

pip install -r requirements.txt
python demo.py
```

Then try it on your own photos:

```bash
python demo.py photo1.jpg photo2.jpg --out matches.jpg
python demo.py other/in1.png other/in2.png --weights nyu
```

| Option | What it does |
|---|---|
| `--weights` | `megadepth` for outdoor photos (default), `scannet` or `nyu` for indoor |
| `--out` | Where to save the picture (default `matches.jpg`) |
| `--all` | Draw every match. By default the picture shows only matches that fit a single camera movement (RANSAC) |

Tested with Python 3.11 and TensorFlow 2.22 on an Apple silicon Mac. `running.ipynb` has the same three examples as a notebook.

## How it compares to the original

Original LoFTR (top) and this version (bottom):

<img src="https://user-images.githubusercontent.com/103215628/206869093-ceb952d8-0804-4c7c-aa0c-5992d2cf422e.png" width="500" height="200">
<img src="https://user-images.githubusercontent.com/103215628/206869097-229f213d-c249-4c79-ac99-35083e17f1d9.png" width="500" height="200">

The original is more accurate. We didn't have the time or computing power for a full training run, so expect more wrong matches here, especially indoors.

## Training

We trained on three datasets:

- MegaDepth [[2]](#2), outdoor
- ScanNet [[3]](#3), indoor
- NYU Depth V2 [[4]](#4), indoor

See [docs/Training.md](./docs/Training.md) for the steps. The training scripts were written for TensorFlow 2.10 and have not been tested on newer versions.

## Next steps

1. Use TensorFlow's dataset builder so several CPU cores can feed several GPUs
2. Get TensorFlow's multi-GPU training working well with this model

## References
<a id="1">[[1]](#1)</a> 
J. Sun, Z. Shen, Y. Wang, H. Bao, and X. Zhou (2021). 
LoFTR: Detector-free local feature matching with transformers

<a id="2">[[2]](#2)</a> 
Zhengqi Li and Noah Snavely (2018).
MegaDepth: Learning Single-View Depth Prediction from Internet Photos

<a id="3">[[3]](#3)</a> 
Dai, Angela and Chang, Angel X. and Savva, Manolis and Halber, Maciej and Funkhouser, Thomas and Nießner, Matthias (2017). 
ScanNet: Richly-annotated 3D Reconstructions of Indoor Scenes

<a id="4">[[4]](#4)</a> 
Nathan Silberman, Derek Hoiem, Pushmeet Kohli and Rob Fergus (2012). 
Indoor Segmentation and Support Inference from RGBD Images
