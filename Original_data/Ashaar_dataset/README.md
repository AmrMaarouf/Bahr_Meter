---
dataset_info:
  features:
  - name: poem_title
    dtype: string
  - name: poem_meter
    dtype:
      class_label:
        names:
          '0': البسيط
          '1': الخفيف
          '2': الرجز
          '3': الرمل
          '4': السريع
          '5': الطويل
          '6': الكامل
          '7': المتدارك
          '8': المتقارب
          '9': المجتث
          '10': المديد
          '11': المضارع
          '12': المقتضب
          '13': المنسرح
          '14': النثر
          '15': الهزج
          '16': الوافر
  - name: poem_verses
    sequence: string
  - name: poem_theme
    dtype: string
  - name: poem_url
    dtype: string
  - name: poet_name
    dtype: string
  - name: poet_description
    dtype: string
  - name: poet_url
    dtype: string
  - name: poet_era
    dtype: string
  - name: poet_location
    dtype: string
  - name: poem_description
    list:
    - name: attributes
      struct:
      - name: class
        dtype: string
      - name: color
        dtype: string
      - name: dir
        dtype: string
      - name: face
        dtype: string
      - name: id
        dtype: string
      - name: lang
        dtype: string
      - name: style
        dtype: string
    - name: children
      list:
      - name: attributes
        struct:
        - name: color
          dtype: string
        - name: dir
          dtype: string
        - name: face
          dtype: string
        - name: href
          dtype: string
        - name: id
          dtype: string
        - name: lang
          dtype: string
        - name: style
          dtype: string
        - name: title
          dtype: string
        - name: value
          dtype: string
      - name: children
        list:
        - name: attributes
          struct:
          - name: class
            dtype: string
          - name: color
            dtype: string
          - name: dir
            dtype: string
          - name: face
            dtype: string
          - name: lang
            dtype: string
          - name: style
            dtype: string
        - name: children
          list:
          - name: attributes
            struct:
            - name: align
              dtype: string
            - name: face
              dtype: string
            - name: nowrap
              dtype: string
          - name: name
            dtype: string
          - name: parentAttributes
            struct:
            - name: lang
              dtype: string
            - name: style
              dtype: string
          - name: size
            dtype: int64
          - name: text
            dtype: string
          - name: truncated
            dtype: bool
          - name: type
            dtype: string
        - name: name
          dtype: string
        - name: parentAttributes
          struct:
          - name: dir
            dtype: string
          - name: face
            dtype: string
          - name: id
            dtype: string
          - name: lang
            dtype: string
          - name: style
            dtype: string
        - name: partA
          dtype: string
        - name: size
          dtype: int64
        - name: text
          dtype: string
        - name: truncated
          dtype: bool
        - name: type
          dtype: string
      - name: name
        dtype: string
      - name: parentAttributes
        struct:
        - name: class
          dtype: string
        - name: color
          dtype: string
        - name: dir
          dtype: string
        - name: id
          dtype: string
        - name: lang
          dtype: string
        - name: style
          dtype: string
      - name: partA
        dtype: string
      - name: partB
        dtype: string
      - name: size
        dtype: int64
      - name: text
        dtype: string
      - name: truncated
        dtype: bool
      - name: type
        dtype: string
    - name: name
      dtype: string
    - name: parentAttributes
      struct:
      - name: dir
        dtype: string
      - name: style
        dtype: string
    - name: partA
      dtype: string
    - name: partB
      dtype: string
    - name: size
      dtype: int64
    - name: text
      dtype: string
    - name: truncated
      dtype: bool
    - name: type
      dtype: string
  - name: poem_language_type
    dtype: string
  - name: text
    dtype: string
  splits:
  - name: train
    num_bytes: 835848038
    num_examples: 212499
  download_size: 371859480
  dataset_size: 835848038
configs:
- config_name: default
  data_files:
  - split: train
    path: data/train-*
---
# Dataset Card for "ashaar_dataset"

```
@article{alyafeai2023ashaar,
  title={Ashaar: Automatic Analysis and Generation of Arabic Poetry Using Deep Learning Approaches},
  author={Alyafeai, Zaid and Al-Shaibani, Maged S and Ahmed, Moataz},
  journal={arXiv preprint arXiv:2307.06218},
  year={2023}
}
```
