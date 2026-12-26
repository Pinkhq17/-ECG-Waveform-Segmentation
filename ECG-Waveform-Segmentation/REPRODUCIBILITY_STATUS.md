# Reproducibility status

## Completed in this cleanup
- Removed Python bytecode caches from the distributable source.
- Fixed the `Config.refresh()` reference to the instance dataset.
- Fixed the U-Net model constructor import and input-channel configuration.
- Updated the Adam optimizer argument to `learning_rate`.
- Added missing SciPy signal imports and safer normalization in `data_util.py`.
- Added a standalone training entry point for already-prepared NPZ arrays.

## Not yet verified
- End-to-end LUDB/QTDB download and preprocessing.
- Reproduction of the paper's complete architecture (SE attention, BiLSTM, QRS-specific branch).
- Numerical reproduction of the metrics reported in the paper.
- Training on the original dataset splits.

Do not claim these unverified items as completed.
