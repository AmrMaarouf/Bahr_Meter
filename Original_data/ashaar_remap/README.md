---
dataset_info:
  features:
  - name: poem title
    dtype: string
  - name: poem meter
    dtype: string
  - name: poem verses
    sequence: string
  - name: poem theme
    dtype: string
  - name: poem url
    dtype: string
  - name: poet name
    dtype: string
  - name: poet description
    dtype: string
  - name: poet url
    dtype: string
  - name: poet era
    dtype:
      class_label:
        names:
          '0': العصر العثماني
          '1': العصر الجاهلي
          '2': العصر العباسي
          '4': العصر الحديث
          '5': العصر الأندلسي
          '6': العصر المملوكي
          '7': قبل الإسلام
          '8': العصر الأموي
          '9': العصر الفاطمي
          '10': العصر الإسلامي
          '11': العصر الأيوبي
          '12': المغرب والأندلس
          '13': المخضرمين
          '14': عصر بين الدولتين
  - name: poet location
    dtype: string
  - name: poem description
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
  - name: poem language type
    dtype: string
  splits:
  - name: train
    num_bytes: 630865576
    num_examples: 254630
  download_size: 277342514
  dataset_size: 630865576
configs:
- config_name: default
  data_files:
  - split: train
    path: data/train-*
---
