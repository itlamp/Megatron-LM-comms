# Chameleon MODEL

## Table of contents
- [1. Setup](#1-setup)
- [2. Data Preprocessing](#2-data-preprocessing)

## 1. Setup
<a id="markdown-setup" name="setup"></a>

For training Chameleon model, run the following:
```
pip install -r examples/chameleon/requirements.txt
```

## 2. Data Preprocessing
<a id="markdown-data-preprocessing" name="data-preprocessing"></a>

For preprocessing Chameleon dataset, run the following:
```
apt-get install zstd parallel
pip install -r examples/chameleon/requirements_preprocess.txt
```

Chameleon uses 3 dataset types for pretraining: text-only, text-image pairs and text-image interleaved.<br>
Following are preprocessing scripts for example datasets:
- [RP text-only](examples/chameleon/preprocess/preprocess_rp.sh)
- [Laion text-image pairs](examples/chameleon/preprocess/preprocess_laion.sh)
- [Obelics text-image interleaved](examples/chameleon/preprocess/preprocess_obelics.sh)
