# RT-DETR Quantization-Aware Distillation

A PyTorch implementation of **Quantization-Aware Knowledge Distillation (QAD)** for real-time object detection, using RT-DETR as the detection architecture. A full-precision RT-DETR-R18 teacher guides an INT8-quantized RT-DETR-R18 student, recovering accuracy lost to quantization and targeting CPU-deployable inference.

A secondary experiment uses a larger RT-DETR-R50 as the teacher to investigate whether a higher-capacity cross-architecture teacher provides any additional benefit over the same-architecture teacher.

Experiment tracking is handled throughout via [Weights & Biases](https://wandb.ai).

---

## Table of Contents

- [Project Overview](#project-overview)
- [Network Architectures](#network-architectures)
  - [Teacher — RT-DETR-R18 (Full Precision)](#teacher--rt-detr-r18-full-precision)
  - [Student — RT-DETR-R18 (INT8)](#student--rt-detr-r18-int8)
  - [Secondary Teacher — RT-DETR-R50](#secondary-teacher--rt-detr-r50)
  - [Cross-Architecture Feature Alignment](#cross-architecture-feature-alignment)
- [Methods](#methods)
  - [Knowledge Distillation](#knowledge-distillation)
  - [Quantization-Aware Training (QAT)](#quantization-aware-training-qat)
  - [Quantization-Aware Distillation (QAD)](#quantization-aware-distillation-qad)
  - [Training Objective](#training-objective)
- [Experiment Design](#experiment-design)
- [Experiment Tracking with Weights & Biases](#experiment-tracking-with-weights--biases)
- [Step-by-Step Guide](#step-by-step-guide)
  - [Step 0 — Environment Setup](#step-0--environment-setup)
  - [Step 1 — Establish Baselines](#step-1--establish-baselines)
  - [Step 2 — Prepare the Student Model](#step-2--prepare-the-student-model)
  - [Step 3 — Train with QAD](#step-3--train-with-qad)
  - [Step 4 — Convert to INT8 and Re-evaluate](#step-4--convert-to-int8-and-re-evaluate)
  - [Step 5 — Export and Benchmark](#step-5--export-and-benchmark)
- [Results](#results)
- [References](#references)

---

## Project Overview

The core problem this project addresses is the accuracy degradation caused by quantizing a neural network from full floating-point precision (FP32) to 8-bit integers (INT8). Quantization is necessary to deploy models on constrained hardware — CPUs, single-board computers — at acceptable inference speeds, but naively applied it typically destroys 3–8 mAP points.

The approach has three components:

**1. A same-architecture teacher.** A full-precision RT-DETR-R18, loaded with COCO-pretrained weights, serves as the primary teacher. Because the teacher and student share the same architecture, its output distributions and intermediate feature representations are the precise targets the quantized student is trying to recover. No projection heads are required — the teacher and student are dimensionally identical at every layer.

**2. A quantized student.** The same RT-DETR-R18 architecture, initialised from the same pretrained weights, is trained with fake quantization nodes active throughout, forcing it to learn representations that are robust to the rounding errors introduced by INT8 quantization.

**3. A distillation objective.** Rather than training the student on hard ground-truth labels alone, it is also trained to reproduce the full-precision teacher's output distributions and intermediate feature representations. This provides a richer supervisory signal and demonstrably improves accuracy recovery over quantization-aware training without distillation.

A secondary experiment replaces the R18 teacher with the larger RT-DETR-R50 (53.5 mAP vs 46.5 mAP) to test whether a higher-capacity teacher provides additional benefit. This introduces a channel dimension mismatch at the backbone which requires learned projection heads, adding complexity. The primary hypothesis is that the same-architecture teacher is sufficient and the larger teacher provides marginal or no additional gain.

The choice of RT-DETR over YOLO-family models is deliberate. `torchvision` ships a clean, dependency-free PyTorch implementation with no high-level wrappers, giving direct programmatic access to every layer's activations — a hard requirement for the intermediate-state distillation used here.

---

## Network Architectures

### Teacher — RT-DETR-R18 (Full Precision)

RT-DETR (Real-Time Detection Transformer) [[1]](#references) is a transformer-based end-to-end object detector that achieves competitive accuracy with YOLO-class models while using a more principled, anchor-free formulation. Unlike earlier DETR variants, RT-DETR replaces slow iterative Hungarian matching at inference with an efficient hybrid encoder and an IoU-aware query selection mechanism.

The architecture has three stages:

**1. Backbone (ResNet-18)**
A ResNet-18 extracts multi-scale feature maps at three output strides (S3, S4, S5), producing feature maps at resolutions 80×80, 40×40, and 20×20 for a 640×640 input. Channel dimensions at these scales are 128, 256, and 512 respectively before the neck projection.

**2. Hybrid Encoder**
A two-part encoder processes the multi-scale backbone features. An intra-scale attention module (a standard transformer encoder) processes the highest-resolution features, and a cross-scale fusion module propagates information between scales using a path aggregation network. The encoder outputs three feature maps, all projected to 256 channels.

**3. Transformer Decoder**
A stack of transformer decoder layers refines a fixed set of object queries (default: 300) using cross-attention over the encoder outputs. Each query predicts a class distribution and a bounding box. There is no non-maximum suppression (NMS) at inference — a confidence threshold is applied directly to the 300 output queries.

The primary teacher is the **full-precision FP32 RT-DETR-R18**, achieving ~46.5 mAP on COCO val2017. It is loaded from `torchvision`, frozen entirely, and run in `eval()` mode throughout training.

```python
from torchvision.models.detection import rtdetr_resnet18

teacher = rtdetr_resnet18(weights="DEFAULT")
teacher.eval()
for p in teacher.parameters():
    p.requires_grad = False
```

---

### Student — RT-DETR-R18 (INT8)

The student is the same RT-DETR-R18 architecture as the teacher, initialised from the same COCO-pretrained weights, but modified for quantization-aware training by inserting fake quantization nodes throughout the network.

| Property | Teacher (FP32 R18) | Student (INT8 R18) |
|---|---|---|
| Architecture | RT-DETR-R18 | RT-DETR-R18 |
| Precision | FP32 | INT8 (via QAT) |
| Parameters | ~20M | ~20M |
| Backbone channels (S3/S4/S5) | 128 / 256 / 512 | 128 / 256 / 512 |
| Encoder/decoder channels | 256 | 256 |
| COCO mAP (before QAD) | ~46.5 | ~40–43 |

Because teacher and student are architecturally identical, **all intermediate representations are directly comparable without any projection**. The encoder outputs, decoder query embeddings, and backbone feature maps are all in the same channel spaces at every layer. This is the primary motivation for using a same-architecture teacher.

---

### Secondary Teacher — RT-DETR-R50

The secondary experiment uses RT-DETR-R50 as the teacher. This model uses a ResNet-50 backbone with significantly larger channel dimensions, giving higher accuracy (53.5 mAP) but introducing a dimensional mismatch with the R18 student at the backbone stages.

| Property | RT-DETR-R50 | RT-DETR-R18 |
|---|---|---|
| Backbone | ResNet-50 | ResNet-18 |
| Backbone channels (S3/S4/S5) | 512 / 1024 / 2048 | 128 / 256 / 512 |
| Encoder/decoder channels | 256 | 256 |
| Parameters | ~42M | ~20M |
| COCO mAP | ~53.5 | ~46.5 |

The encoder and decoder layers of R50 and R18 are dimensionally identical (both 256 channels), so feature distillation at those layers requires no projection. Only backbone-stage distillation requires projection heads.

---

### Cross-Architecture Feature Alignment

When using the R50 as the secondary teacher, backbone feature maps cannot be compared directly due to the channel mismatch. A learned linear projection head — a technique introduced in FitNets [[4]](#references) — maps the student's backbone features into the teacher's channel space before computing the distillation loss.

| Distillation target | R50 channels | R18 channels | Projection needed? |
|---|---|---|---|
| Backbone S3 | 512 | 128 | Yes — 1×1 conv, 128→512 |
| Backbone S4 | 1024 | 256 | Yes — 1×1 conv, 256→1024 |
| Backbone S5 | 2048 | 512 | Yes — 1×1 conv, 512→2048 |
| Encoder output | 256 | 256 | No |
| Decoder query embeddings | 256 | 256 | No |
| Output logits | N×(num_classes+1) | same | No |

Projection heads are trained jointly with the student and discarded at inference. They are not needed at all in the primary experiment (R18 teacher → R18 student).

```python
class ProjectionHead(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.proj = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)

    def forward(self, x):
        return self.proj(x)
```

---

## Methods

### Knowledge Distillation

Knowledge distillation [[3]](#references) is the practice of training a student model to reproduce the behaviour of a teacher model, in addition to learning from ground-truth labels. The key insight is that a teacher's output distribution over classes carries more information than a one-hot label: a prediction of 80% cat / 15% lynx / 5% other encodes relational structure about visual similarity that a hard label discards entirely.

For detection models, distillation is applied at multiple levels:

- **Output distillation** — the student's predicted class distributions are trained to match the teacher's using a KL divergence loss, with a temperature parameter T > 1 that softens both distributions to expose more of their structure.
- **Feature distillation** — intermediate feature maps from the student are trained to match those of the teacher using an MSE loss. In the primary experiment (same-architecture teacher) no projection is required. In the secondary experiment (R50 teacher) projection heads are used at backbone stages.

---

### Quantization-Aware Training (QAT)

Neural network quantization reduces the numerical precision of weights and activations from FP32 to a lower bit width (here, INT8) to reduce model size and accelerate inference on hardware with integer arithmetic units, including most modern CPUs via AVX-512 and ARM NEON.

**Post-Training Quantization (PTQ)** simply rounds the weights of a trained model after the fact. It is fast but causes significant accuracy degradation.

**Quantization-Aware Training (QAT)** [[2]](#references) addresses this by simulating quantization during training itself. *Fake quantization nodes* are inserted into the model — these round weights and activations to the target precision in the forward pass, so the model learns to be robust to quantization error during training. In the backward pass, gradients flow through the fake-quant nodes using the *straight-through estimator* (STE), which treats the rounding operation as an identity function for gradient computation [[2a]](#references).

```
Forward:  x_q = round(x / scale) * scale      ← simulates INT8 rounding
Backward: ∂L/∂x ≈ ∂L/∂x_q                    ← straight-through estimator
```

In PyTorch, QAT is supported natively via `torch.ao.quantization`:

1. **Fuse layers** — Conv → BatchNorm → ReLU sequences are fused before quantization, as this is how they execute at deployment.
2. **Insert observers** — `prepare_qat()` inserts `FakeQuantize` modules at appropriate points based on the chosen `qconfig`.
3. **Train** — the model is trained normally; fake-quant nodes participate in every forward pass.
4. **Convert** — `convert()` replaces fake-quant nodes with real quantized operations for deployment.

```python
import torch.ao.quantization as tq

student.train()
student.qconfig = tq.get_default_qat_qconfig('x86')  # targets x86 CPU INT8
student = tq.fuse_modules(student, [['backbone.layer1.0.conv1',
                                     'backbone.layer1.0.bn1',
                                     'backbone.layer1.0.relu']])  # example
student = tq.prepare_qat(student, inplace=True)
```

Note: transformer decoder attention layers are quantized for weights only; activations are kept at higher precision because attention score distributions are particularly sensitive to quantization error.

---

### Quantization-Aware Distillation (QAD)

QAD combines QAT and knowledge distillation into a single training procedure. The student trains with fake-quant nodes active (as in QAT), but its objective also includes distillation losses from a full-precision teacher. The teacher provides a richer supervisory signal that helps the quantized student recover accuracy that QAT alone cannot reach, by guiding it toward the teacher's learned representation geometry rather than just toward correct hard labels.

This is particularly valuable at INT8 precision where accumulated rounding errors are large enough to push the model away from good minima that QAT alone struggles to find.

In the primary experiment the teacher is the full-precision version of the exact same model the student is trying to become. The distillation signal is therefore maximally informative — the teacher is literally the unquantized target.

---

### Training Objective

The total loss during QAD training is:

```
L = L_task + λ₁ · L_out + λ₂ · L_feat
```

**L_task** — the standard RT-DETR detection loss on ground-truth annotations, comprising focal loss on class predictions, L1 loss on normalised bounding box coordinates, and GIoU loss on bounding boxes.

**L_out** — KL divergence between teacher and student output class distributions, computed with temperature T (typically T=4) to soften both distributions:

```
L_out = KL( softmax(z_t / T) || softmax(z_s / T) ) · T²
```

The T² factor compensates for reduced gradient magnitude from softened distributions, following Hinton et al. [[3]](#references).

**L_feat** — MSE loss between teacher and student intermediate representations at selected layers. In the primary experiment no projection is required. In the secondary (R50 teacher) experiment, backbone-stage features are projected before the MSE is computed:

```
L_feat = Σ_l MSE( proj_l(f_s^l), f_t^l.detach() )
```

The teacher's features are always detached from the computation graph — the teacher is never updated. λ₁ and λ₂ are set before training begins and held fixed.

---

## Experiment Design

Three conditions are run, each evaluated on COCO val2017 after conversion to INT8:

| Condition | Teacher | Distillation | What it measures |
|---|---|---|---|
| **A — QAT baseline** | None | None | How much accuracy QAT alone recovers from the PTQ drop |
| **B — Same-architecture QAD** | FP32 R18 | Output + features (no projection) | Primary method — same-arch teacher for quantization recovery |
| **C — Cross-architecture QAD** | FP32 R50 | Output + features (with projection) | Whether a larger, more capable teacher adds further benefit |

All three conditions start from the same pretrained R18 weights and use the same QAT configuration. The only variable is the teacher and distillation signal. Each condition is run with three random seeds; results are reported as mean ± standard deviation.

The primary expected finding is that Condition B significantly outperforms Condition A, and that Condition C provides marginal additional gain (if any) over Condition B while adding substantial complexity via projection heads.

---

## Experiment Tracking with Weights & Biases

All training runs and evaluation results are tracked using [Weights & Biases (W&B)](https://wandb.ai). W&B provides real-time training curves, system resource monitoring, and model artefact versioning.

### Setup

```bash
pip install wandb
wandb login  # enter your API key from wandb.ai/settings
```

### Initialising a Run

```python
import wandb

wandb.init(
    project="rt-detr-qad",
    name="conditionB-seed0",
    tags=["conditionB"],
    config={
        "teacher": "rtdetr_r18_fp32",
        "student": "rtdetr_r18_int8",
        "quantization": "int8",
        "lambda_out": 0.5,
        "lambda_feat": 0.3,
        "temperature": 4.0,
        "distillation_targets": ["encoder_out", "decoder_queries"],
        "projection_heads": False,
        "batch_size": 8,
        "lr": 1e-4,
        "epochs": 30,
        "seed": 0,
    }
)
```

### Logging Metrics

```python
# Inside the training loop
wandb.log({
    "epoch": epoch,
    "train/loss_total": loss.item(),
    "train/loss_task": loss_task.item(),
    "train/loss_out": loss_out.item(),
    "train/loss_feat": loss_feat.item(),
    "val/mAP_50": map_50,
    "val/mAP_50_95": map_50_95,
})

# After convert() — log the final INT8 model metrics
wandb.log({
    "quantized/mAP_50": q_map_50,
    "quantized/mAP_50_95": q_map_50_95,
    "quantized/latency_ms_cpu": latency_ms,
    "quantized/model_size_mb": model_size_mb,
})
```

---

## Step-by-Step Guide

### Step 0 — Environment Setup

**Requirements:** [Miniforge3](https://github.com/conda-forge/miniforge), Python 3.11, CUDA 11.8+ (for GPU training).

**Clone the repo:**

```bash
git clone https://github.com/your-username/rt-detr-qad
cd rt-detr-qad
```

**Create and activate the conda environment:**

```bash
conda env create -f environment.yml
conda activate rtdetr-qad
```

This installs PyTorch with CUDA 11.8 support, torchvision, Weights & Biases, and pycocotools in a single step.

**Verify your GPU is visible:**

```bash
python -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0))"
```

Expected output:
```
True
NVIDIA GeForce GTX 1080
```

**Download COCO 2017:**

```bash
python scripts/download_coco.py --output-dir data/coco
```

This downloads the train2017 and val2017 image sets (~19GB) and their annotations and verifies checksums after download.

---

### Step 1 — Establish Baselines

Before any training, establish all reference accuracy numbers. These are the fixed points every subsequent result is measured against.

**1a. Verify the FP32 R18 teacher (and primary accuracy target):**

```bash
python evaluate.py \
    --model rtdetr_r18 \
    --weights DEFAULT \
    --dataset coco \
    --data-dir data/coco \
    --split val2017 \
    --wandb-run-name teacher-r18-baseline
```

Expected: ~46.5 mAP. This is both the primary teacher and the accuracy target — the QAD-trained INT8 student is trying to match this number.

**1b. Verify the FP32 R50 (secondary teacher, for Condition C only):**

```bash
python evaluate.py \
    --model rtdetr_r50 \
    --weights DEFAULT \
    --dataset coco \
    --data-dir data/coco \
    --split val2017 \
    --wandb-run-name teacher-r50-baseline
```

Expected: ~53.5 mAP.

---

### Step 2 — Prepare the Student Model

**2a. Insert fake quantization nodes:**

```bash
python scripts/prepare_qat_model.py \
    --model rtdetr_r18 \
    --qconfig x86 \
    --output checkpoints/rtdetr_r18_qat_ready.pth
```

This script loads RT-DETR-R18 from torchvision, fuses Conv → BatchNorm → ReLU sequences in the ResNet-18 backbone, applies the `x86` QAT configuration targeting INT8 on CPU, inserts `FakeQuantize` modules via `prepare_qat()`, and saves the prepared model.

**2b. Record the pre-training accuracy drop:**

```bash
python evaluate.py \
    --model checkpoints/rtdetr_r18_qat_ready.pth \
    --dataset coco \
    --data-dir data/coco \
    --split val2017 \
    --wandb-run-name student-pre-training-baseline
```

With fake-quant nodes active but no QAD training, the model will show a significant accuracy drop from 46.5 mAP — typically 3–8 points. This is the **PTQ simulation baseline**: it quantifies exactly how much damage quantization causes before recovery training begins, and is the number that motivates the entire project.

---

### Step 3 — Train with QAD

**Condition A — QAT baseline (no distillation):**

```bash
python train_qad.py \
    --teacher none \
    --student checkpoints/rtdetr_r18_qat_ready.pth \
    --dataset coco \
    --data-dir data/coco \
    --epochs 30 \
    --batch-size 8 \
    --lr 1e-4 \
    --lambda-out 0 \
    --lambda-feat 0 \
    --wandb-project rt-detr-qad \
    --wandb-tags conditionA \
    --output checkpoints/rtdetr_r18_condA.pth
```

**Condition B — Primary QAD (FP32 R18 teacher, no projection heads):**

```bash
python train_qad.py \
    --teacher rtdetr_r18 \
    --student checkpoints/rtdetr_r18_qat_ready.pth \
    --dataset coco \
    --data-dir data/coco \
    --epochs 30 \
    --batch-size 8 \
    --lr 1e-4 \
    --lambda-out 0.5 \
    --lambda-feat 0.3 \
    --temperature 4.0 \
    --distill-targets encoder_out decoder_queries backbone_s4 \
    --wandb-project rt-detr-qad \
    --wandb-tags conditionB \
    --output checkpoints/rtdetr_r18_condB.pth
```

**Condition C — Cross-architecture QAD (FP32 R50 teacher, with projection heads):**

```bash
python train_qad.py \
    --teacher rtdetr_r50 \
    --student checkpoints/rtdetr_r18_qat_ready.pth \
    --dataset coco \
    --data-dir data/coco \
    --epochs 30 \
    --batch-size 8 \
    --lr 1e-4 \
    --lambda-out 0.5 \
    --lambda-feat 0.3 \
    --temperature 4.0 \
    --distill-targets encoder_out decoder_queries backbone_s4 \
    --projection-heads backbone_s4 \
    --wandb-project rt-detr-qad \
    --wandb-tags conditionC \
    --output checkpoints/rtdetr_r18_condC.pth
```

Repeat each condition with `--seed 1` and `--seed 2` to obtain three runs per condition. Training on a GTX 1080 (8GB) at batch size 8 takes approximately 18–24 hours per run for 30 epochs on COCO.

---

### Step 4 — Convert to INT8 and Re-evaluate

For each trained checkpoint, convert from fake-quantized FP32 to genuine INT8:

```bash
python scripts/convert_to_int8.py \
    --model checkpoints/rtdetr_r18_condB.pth \
    --output checkpoints/rtdetr_r18_condB_int8.pth
```

Then re-evaluate on COCO val2017:

```bash
python evaluate.py \
    --model checkpoints/rtdetr_r18_condB_int8.pth \
    --dataset coco \
    --data-dir data/coco \
    --split val2017 \
    --wandb-run-name conditionB-int8-eval
```

Expected results across all conditions:

| Model | Precision | mAP@0.5:0.95 |
|---|---|---|
| RT-DETR-R50 (secondary teacher) | FP32 | ~53.5 |
| RT-DETR-R18 (primary teacher / target) | FP32 | ~46.5 ← **target to recover** |
| RT-DETR-R18 PTQ (no training) | INT8 | ~40–43 |
| Condition A — QAT only | INT8 | ~44–45 |
| Condition B — QAD, R18 teacher (primary) | INT8 | ~45–46 |
| Condition C — QAD, R50 teacher | INT8 | ~45–46 (hypothesis: negligible gain over B) |

---

### Step 5 — Export and Benchmark

**Export to ONNX:**

```bash
python scripts/export_onnx.py \
    --model checkpoints/rtdetr_r18_condB_int8.pth \
    --output exports/rtdetr_r18_int8.onnx \
    --input-size 640 640
```

**Benchmark CPU latency:**

```bash
python scripts/benchmark.py \
    --model exports/rtdetr_r18_int8.onnx \
    --backend onnxruntime \
    --device cpu \
    --input-size 640 640 \
    --n-runs 1000
```

Reports mean and standard deviation of per-frame latency in milliseconds over 1000 runs.

**Optional — Raspberry Pi deployment:**

```bash
# On the Pi
pip install onnxruntime
python scripts/benchmark.py \
    --model rtdetr_r18_int8.onnx \
    --backend onnxruntime \
    --device cpu
```

Expected throughput: ~2–5 fps on a Raspberry Pi 5, ~0.5–2 fps on a Pi 4.

---

## Results

*To be populated after training runs are complete. W&B project link will be added here.*

| Experiment | mAP@0.5 | mAP@0.5:0.95 | Latency (CPU, ms) | Model size (MB) |
|---|---|---|---|---|
| RT-DETR-R18 FP32 (teacher / target) | — | — | — | — |
| RT-DETR-R50 FP32 (secondary teacher) | — | — | — | — |
| PTQ baseline (no training) | — | — | — | — |
| Condition A — QAT only | — | — | — | — |
| Condition B — QAD, R18 teacher | — | — | — | — |
| Condition C — QAD, R50 teacher | — | — | — | — |

---

## References

[1] **RT-DETR: DETRs Beat YOLOs on Real-time Object Detection**
Zhao, Y., Lv, W., Xu, S., Wei, J., Wang, G., Dang, Q., Liu, Y., & Chen, J. (2024).
*CVPR 2024.* https://arxiv.org/abs/2304.08069

[2a] **Estimating or Propagating Gradients Through Stochastic Neurons for Conditional Computation**
Bengio, Y., Léonard, N., & Courville, A. (2013). *(Introduced the straight-through estimator, foundational to QAT.)*
https://arxiv.org/abs/1308.3432

[2b] **Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference**
Jacob, B., Kligys, S., Chen, B., Zhu, M., Tang, M., Howard, A., Adam, H., & Kalenichenko, D. (2018).
*CVPR 2018.* https://arxiv.org/abs/1712.05877

[2c] **Learned Step Size Quantization**
Esser, S. K., McKinstry, J. L., Bablani, D., Appuswamy, R., & Modha, D. S. (2020).
*ICLR 2020.* https://arxiv.org/abs/1902.08153

[3] **Distilling the Knowledge in a Neural Network**
Hinton, G., Vinyals, O., & Dean, J. (2015). *(Foundational knowledge distillation paper; introduces temperature softening and the KL divergence objective.)*
https://arxiv.org/abs/1503.02531

[4] **FitNets: Hints for Thin Deep Nets**
Romero, A., Ballas, N., Kahou, S. E., Chassang, A., Gatta, C., & Bengio, Y. (2015). *(Introduced intermediate feature distillation and the projection head for cross-architecture alignment. Used here for Condition C only.)*
https://arxiv.org/abs/1412.6550

[5] **PKD: General Distillation Framework for Object Detectors via Pearson Kernel**
Cao, C., Bao, D., Zhu, Y., Liao, T., & Chen, L. (2022).
*NeurIPS 2022.* https://arxiv.org/abs/2207.02039

[6] **PyTorch Quantization Documentation**
https://pytorch.org/docs/stable/quantization.html

[7] **torchvision RT-DETR Implementation**
https://github.com/pytorch/vision/tree/main/torchvision/models/detection
