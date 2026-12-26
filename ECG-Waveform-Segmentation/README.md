# ECG Waveform Segmentation

Research code accompanying the conference paper:

**Lightweight ECG waveform segmentation via attention-enhanced temporal modeling**  
Yuxin Xia, Jiasheng Xu, Zengzhi Guo. *Proceedings of SPIE*, 2026.  
DOI: [10.1117/12.3112076](https://doi.org/10.1117/12.3112076) · EI Compendex record.

## Important implementation note

This repository is a cleaned and partially repaired version of an older research-code archive. The currently retained `utils/model.py` implements a **1-D U-Net baseline**. The original paper description also mentions SE channel attention, BiLSTM temporal modeling, and a QRS-specific branch; those components are **not verified as implemented in this source snapshot**. Do not interpret this repository as a verified reproduction of every component or result in the paper.

The notebooks in `notebooks/` are preserved as historical research materials. They were written for a Google Colab/Google Drive environment and have not been fully validated end-to-end. The preprocessing pipeline may require additional fixes and the original LUDB/QTDB data files are not included.

## Repository layout

```text
├── notebooks/       # Original preprocessing and experiment notebooks
├── utils/           # Configuration, data utilities, U-Net baseline, postprocessing
├── train.py         # Portable training entry point for prepared NPZ arrays
├── requirements.txt
└── README.md
```

## Environment

Python 3.10 is recommended. Install dependencies in a virtual environment:

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

## Train the available U-Net baseline

Prepare an NPZ file containing four arrays: `x_train`, `y_train`, `x_val`, and `y_val`. Signals must have shape `(N, 280)` or `(N, 280, 1)`. Labels must have shape `(N, 280)` with class IDs 0–3, or one-hot shape `(N, 280, 4)`. Class IDs are: 0 background, 1 P wave, 2 T wave, 3 QRS complex.

```bash
python train.py --data path/to/prepared_dataset.npz --epochs 30 --batch-size 32
```

The script saves the best validation-loss checkpoint under `resources/ecg_unet.keras`. This entry point trains the **available U-Net baseline only**; it does not establish that the full paper architecture has been reproduced.

## Datasets

The original notebooks refer to LUDB and QTDB. Obtain these datasets from their official PhysioNet pages and follow their data-use terms. No ECG recordings are included in this repository.

## Reported results

The associated paper's EI database record reports F1-scores of 95.8% (P waves), 96.3% (QRS complexes), and 94.7% (T waves), and an approximately 28% inference-time reduction relative to standard U-Net. These are **paper-reported results**, not results independently reproduced by this cleaned repository.

## Limitations

- The legacy preprocessing notebooks are not yet verified end-to-end.
- Full SE/BiLSTM/QRS-branch implementation is not confirmed in this archive.
- No pretrained weights or datasets are distributed.
- This code is for academic research and is not intended for clinical diagnosis.
