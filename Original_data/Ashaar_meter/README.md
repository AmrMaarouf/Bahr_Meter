---
dataset_info:
  features:
  - name: text
    dtype: string
  - name: label
    dtype: string
  splits:
  - name: train
    num_bytes: 177562794
    num_examples: 1449171
  - name: test
    num_bytes: 44469327
    num_examples: 362798
  download_size: 126476116
  dataset_size: 222032121
configs:
- config_name: default
  data_files:
  - split: train
    path: data/train-*
  - split: test
    path: data/test-*
---
