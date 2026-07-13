<h1 align="center">SCOSS: SCOre-Stratified Selection</h1>

Repository for the Scientific Initiation project on **SCOSS** methods for image classification. The project investigates coreset selection strategies to reduce the number of training samples while preserving classification performance using Graph Convolutional Networks (GCNs) and Support Vector Machines (SVMs).

## 📝 Project Overview

This project evaluates different coreset selection methods for image classification on feature representations extracted from convolutional neural networks.

To investigate data-efficient image classification, we developed **SCOSS (SCOre-Stratified Selection)**, an interval-stratified coreset selection method, along with its variants SCOSS-B (class-balanced) and SCOSS-CC (graph-based). The framework combines coreset selection with ensemble aggregation across multiple runs. The selected samples are used to train Simplified Graph Convolution (SGC) and Support Vector Machines (SVMs).

## 🔍 Features

- **Feature Extraction**: ResNet-152 pretrained on ImageNet (2048-dim vectors)
- **Selection Methods**: SCOSS, SCOSS-B (class-balanced), SCOSS-CC (graph-based)
- **Classifiers**: SGC and SVM
- **Ensemble Aggregation**: Multiple runs with probability averaging

## 📊 Datasets

Currently supported:
- **CUB-200-2011**: 200 bird species, fine-grained classification
- **CIFAR-10**: 10 object classes, standard benchmark

## 📥 Data

The datasets and precomputed feature files are available on Google Drive.

**Google Drive:** https://drive.google.com/drive/folders/1Ns7xcTLczKISvfSBnI0gs_xXI5ptqXCc?usp=sharing

### Download Instructions

1. Open the Google Drive link.
2. Download the `data` folder.
3. Place the downloaded `data` folder in the root directory of this repository.

The project structure should look like:

```text
SCOSS/
├── data/
│   ├── CIFAR10/
│   │   ├── cifar10_classes.txt
│   │   ├── cifar10_resnet152.npy
│   │   └── cifar10_rks_k5.txt
│   └── CUB200/
│       ├── cub200_classes.txt
│       ├── cub200_resnet152.npy
│       └── cub200_rks_k5.txt
├── scripts/
├── src/
├── requirements.txt
└── README.md
```

## 📂 Project Structure

```
.
├── data/                      # Datasets and precomputed features
├── scripts/                   # Experiment scripts
│   ├── GCN.py                 # GCN experiments
│   ├── GCN_Ensemble.py        # Ensemble GCN experiments
│   ├── SVM.py                 # SVM experiments
│   └── SVM_Ensemble.py        # Ensemble SVM experiments
├── src/
│   ├── models/                # GCN model implementation
│   ├── utils/                 # Utility functions
│   ├── config.py              # Dataset and experiment configuration
│   ├── coreset.py             # SCOSS and coreset selection methods
│   └── dataloader.py          # Dataset loading functions
├── requirements.txt           # Project dependencies
└── README.md                  # This file
```

## ⚙️ Installation

Clone the repository:

```bash
git clone https://github.com/PedroRochaDantas/SCOSS
cd SCOSS
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate the environment.

**Windows**

```bash
.\.venv\Scripts\activate
```

**Linux/macOS**

```bash
source .venv/bin/activate
```

Install the required packages:

```bash
pip install -r requirements.txt
```

## 🚀 Running Experiments

The experiment settings are defined at the beginning of each script inside the `scripts/` directory.

Example:

```python
DATASET = "cub200"
CORESET_SELECTION_METHOD = "SCOSS"
RATIO = 0.1
```

To execute a script, run it from the project root directory:

```bash
python -m scripts.gcn
```

or

```bash
python -m scripts.svm
```

Additional scripts are available for ensemble experiments.

## 👥 Authors

- **Pedro Rocha Dantas**
- **Advisor:** L. P. Valem

## 🙏 Acknowledgments

Pedro Rocha Dantas is supported by a fellowship from the University of São Paulo (USP), under PRPI Ordinance No. 1032 ("Apoio aos Novos Docentes").

This work was also financially supported by the São Paulo Research Foundation (FAPESP, Grant No. 2025/10602-5) and the Institute of Mathematics and Computer Science (ICMC-USP).

## 📚 Citation

If you use this repository or the SCOSS framework in your research, please cite the following paper:

**Text:**

P. R. Dantas and L. P. Valem, "A Coreset Selection Framework with Ensemble Aggregation for Image Classification," *Anais Estendidos do XLI Simpósio Brasileiro de Banco de Dados (SBBD) -- VII Workshop de Trabalhos de Alunos de Graduação (WTAG)*, São Carlos, SP, Brazil, SBC, 2026.

**BibTeX:**

```bibtex
@inproceedings{Dantas2026SCOSS,
  author    = {Pedro Rocha Dantas and Lucas Pascotti Valem},
  title     = {A Coreset Selection Framework with Ensemble Aggregation for Image Classification},
  booktitle = {Anais Estendidos do XLI Simpósio Brasileiro de Banco de Dados (SBBD) -- VII Workshop de Trabalhos de Alunos de Graduação (WTAG)},
  year      = {2026},
  address   = {São Carlos, SP, Brazil},
  publisher = {SBC},
}
```