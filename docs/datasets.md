# Dataset policy

The repository does not redistribute image data. The source slugs and roles are recorded in `src/fabric_common/config.py` and the preparation protocol in `configs/class_map_v1.yaml`.

Before release, fill in the verified license and citation for every attached source whose configuration currently says `license: check`. Do not copy source images or labels into Git. Publish only the dataset preparation code, class map, split policy and the resulting SHA-256 manifest.

The prepared dataset should contain `images/`, `labels/`, `train.txt`, `val.txt`, `test.txt`, `data.yaml`, `manifest.csv` and `dataset_hash.txt`. The hash is part of the run identity and must be recorded with every checkpoint.
