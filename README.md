# Edge AI Weapon Detection: YOLOv8 on NVIDIA Jetson Nano

Real-time detection of pistols and knives in camera feeds with YOLOv8, deployed on an NVIDIA Jetson Nano.

![Pistol detected by the model on a surveillance frame](docs/images/demo_pistol_detection.png)
<sub>Output of the trained model (`best27.pt`) on a surveillance-camera frame.</sub>

---

## Problem

Security systems that monitor public or sensitive spaces must spot dangerous objects such as pistols and knives quickly and reliably: a single miss can have serious consequences. Traditional image-processing and rule-based methods are less accurate and efficient than deep-learning detectors. The goal of this project is to:

- build a **real-time object detector based on YOLOv8** for pistols and knives;
- **evaluate** it on a held-out set of weapon images;
- **deploy** it on an embedded **NVIDIA Jetson Nano** for use in surveillance systems.

## Approach

```mermaid
flowchart LR
    A[Kaggle dataset<br/>Weapon Detection YOLOv8<br/>5,859 images, 6 classes] --> B[Train YOLOv8<br/>Ultralytics, Google Colab<br/>Tesla T4 GPU]
    B --> C[Trained weights<br/>.pt]
    C --> D[Evaluate on test set<br/>407 images]
    C --> E[Deploy on Jetson Nano<br/>Python 3.8 + Ultralytics]
    F[Image / video / webcam] --> E
    E --> G[Bounding boxes + labels<br/>pistol, knife, ...]
```

## Dataset

- **Source:** [Weapon Detection YOLOv8](https://www.kaggle.com/datasets/mehmetcubukcu/weapon-detection) on Kaggle (`mehmetcubukcu/weapon-detection`), YOLO-format annotations.
- **Classes (6):** `0 pistol`, `1 smartphone`, `2 knife`, `3 monedero` (wallet), `4 billete` (banknote), `5 tarjeta` (card).
  The target classes are pistol and knife; the other four are everyday objects that are easily confused with weapons.
- **Size and split:** 5,859 images: **5,002 train / 450 validation / 407 test** (about 85 % / 7.5 % / 7.5 %).

The dataset is not included in this repository; download it with the Kaggle API (see [How to run](#how-to-run)).

![Label distribution of the training set](docs/images/dataset_labels.png)
<sub>Training-set label statistics: instances per class, box shapes, box centres (x, y) and box sizes (width, height).</sub>

## Training

- **Framework:** Ultralytics YOLOv8 (PyTorch).
- **Hardware:** Google Colab, NVIDIA Tesla T4 GPU.
- **Data pipeline:** images resized to the YOLOv8 input size and normalised; augmentation (rotations/flips, zoom/crop, brightness/contrast changes, noise).
- **Optimisation:** Adam optimiser with a learning-rate scheduler.
- **Training call** used in the project (resuming from an earlier checkpoint):

```python
from ultralytics import YOLO

model = YOLO("/content/drive/MyDrive/trainedModels/train5205/weights/best.pt")
results = model.train(
    data="/content/weapon-detection/data.yaml",
    epochs=40,
    project="/content/drive/MyDrive/trainedModels",
    name="train520",
)
```

![Training batch with ground-truth boxes](docs/images/training_batch.png)
<sub>A training batch (mosaic augmentation) with ground-truth boxes; numbers are class IDs.</sub>

## Results

Performance of the model on the **test set (407 images)**:

| Class      | Images | Instances | Precision | Recall | mAP50 | mAP50-95 |
|------------|-------:|----------:|----------:|-------:|------:|---------:|
| **all**    | 407    | 407       | **0.713** | **0.799** | **0.834** | **0.675** |
| pistol     | 35     | 35        | 0.568     | 1.000  | 0.947 | 0.800    |
| smartphone | 82     | 82        | 0.891     | 0.596  | 0.837 | 0.697    |
| knife      | 211    | 211       | 0.937     | 0.920  | 0.947 | 0.660    |
| monedero   | 33     | 33        | 0.402     | 0.672  | 0.529 | 0.404    |
| billete    | 24     | 24        | 0.752     | 0.833  | 0.883 | 0.734    |
| tarjeta    | 22     | 22        | 0.732     | 0.773  | 0.863 | 0.757    |

The two weapon classes reach **mAP50 = 0.947** (pistol and knife). Pistol recall is 1.000 with lower precision (0.568): the model misses no pistols but produces some false alarms, mostly on smartphones and wallets.

<p align="center">
  <img src="docs/images/confusion_matrix.png" width="480" alt="Confusion matrix on the test set">
</p>
<sub>Confusion matrix (rows = true label, columns = predicted label). 0 pistol, 1 smartphone, 2 knife, 3 monedero, 4 billete, 5 tarjeta.</sub>

**Known limitations:** detection is harder in poor lighting and when the object is partly occluded. Possible next steps include more targeted data augmentation, hyper-parameter tuning and trying other architectures.

### Detection on video

![Frames from an annotated test video: pistol and knife detections](docs/images/demo_video_frames.png)
<sub>Frames from `vidTest.py` output on a test video: the model detects both the knife and the pistol.</sub>

## Jetson Nano deployment

![The Jetson Nano used in the project](docs/images/jetson_nano_setup.png)

**Board:** NVIDIA Jetson Nano Developer Kit: 128-core Maxwell GPU, quad-core ARM Cortex-A57 CPU, 4 GB LPDDR4, USB 3.0 and MIPI-CSI camera interfaces.

The stock Jetson image ships Python 3.6, but Ultralytics needs Python 3.8 or newer, so Python 3.8 was installed first:

```bash
ls /usr/bin/python3*                       # -> /usr/bin/python3.6

sudo add-apt-repository ppa:deadsnakes/ppa
sudo apt install python3.8
sudo update-alternatives --install /usr/bin/python3 python3 /usr/bin/python3.8 1
sudo apt-get install gcc python3.8-dev

python3.8 -m pip install psutil
python3.8 -m pip install ultralytics
```

**Alternative: ready-made SD-card image.** Instead of installing everything by hand, you can flash a pre-built Ubuntu 20.04 image for the Jetson Nano that ships Python 3.8, CUDA, cuDNN, TensorRT and OpenCV with CUDA: [JetsonNanoUb20_3b.img.xz](https://ln5.sync.com/dl/403a73c60/bqppm39m-mh4qippt-u5mhyyfi-nnma8c4t/view/default/14418794280004) (8.7 GB). Flash it on a 32 GB or larger SD card with [balenaEtcher](https://etcher.balena.io/); the default password is `jetson`.

**Further optimisation:** FP16/INT8 quantisation, pruning and TensorRT are the main ways to speed up inference on the Nano.

## How to run

### 1. Install

```bash
git clone https://github.com/kebbas-Houssam/edge-ai-weapon-detection.git
cd edge-ai-weapon-detection
python3 -m pip install -r requirements.txt
```

The repository includes two trained models in `trainedModels/`: `best27.pt` (used by the image and video scripts) and `best25.pt` (used by the webcam script).

### 2. Inference

| Script | Input | Model | Notes |
|---|---|---|---|
| `detectImage.py` | `samples/imgSrc2.jpg` | `best27.pt` | `conf=0.2`, keeps classes 0 (pistol) and 2 (knife) |
| `vidTest.py` | `samples/vidSrc6.mp4` | `best27.pt` | `conf=0.4`, keeps classes 0 (pistol) and 2 (knife) |
| `webCam.py` | webcam `0` at 640×480 | `best25.pt` | all classes; press `q` to quit |

```bash
python3 detectImage.py   # image  -> results/best27-photo/
python3 vidTest.py       # video  -> results/best27-video/
python3 webCam.py        # live webcam (USB camera on the Jetson)
```

To use your own file, edit `source=` in the script. Sample videos are not versioned, so add your own `.mp4` to `samples/`.

`det` is an experimental script for the Jetson CSI camera (`nanocamera` + YOLOv5 API). It expects a `yolov9-c.pt` model that is not included, so it is not part of the main pipeline.

### 3. Training

`sba.ipynb` is the Google Colab notebook used for training. It installs `ultralytics` and `kaggle`, downloads the dataset and trains a YOLOv8 model:

```bash
pip install ultralytics kaggle
# put your own Kaggle API token in ~/.kaggle/kaggle.json (never commit it)
kaggle datasets download -d mehmetcubukcu/weapon-detection
unzip weapon-detection.zip
```

```python
from ultralytics import YOLO

model = YOLO("yolov8n.yaml")  # build from scratch, or load a .pt checkpoint to fine-tune
model.train(data="weapon-detection/data.yaml", epochs=30, project="./", name="train")
```

## Project structure

```
├── detectImage.py        # inference on an image
├── vidTest.py            # inference on a video file
├── webCam.py             # real-time inference on a webcam
├── det                   # experimental CSI-camera script (not maintained)
├── sba.ipynb             # training notebook (Google Colab)
├── trainedModels/        # best25.pt, best27.pt
├── samples/              # sample input images
├── results/              # prediction outputs
├── docs/images/          # figures used in this README
└── requirements.txt
```

## Tech stack

Python · Ultralytics YOLOv8 · PyTorch · OpenCV · Google Colab (Tesla T4) · Kaggle API · NVIDIA Jetson Nano (CUDA)

## Authors

**Mohammed Houssameddine Kebbas**, École Supérieure en Informatique de Sidi Bel Abbès (ESI-SBA)

Carried out from March to June 2024 as an internship at the Unité de Recherche et de Développement de Sidi Bel Abbès (URD-ES) and as a multidisciplinary project at ESI-SBA (2023/2024).

**Supervisors:** M. Mohammed Elarbi Boudihir, M. Mamdouh Talbi, M. Abdelghani Si Abdelhadi.
