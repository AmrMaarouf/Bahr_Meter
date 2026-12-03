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
    dtype: string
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
    num_bytes: 633499128
    num_examples: 254630
  download_size: 277368475
  dataset_size: 633499128
configs:
- config_name: default
  data_files:
  - split: train
    path: data/train-*
---
# ashaar

introducing ashaar, the largest dataset for arabic poetry

# general statistics

| metric          | value     |
|-----------------|-----------|
| number of poems | 254,630    |
| number of baits | 3,857,429 |
| number of poets | 7,167      |


# License

This dataset is released under fair use for research development only. Poets have the sole right to take down any access to their work. The authors of the websites, also, have the right to take down any material that does not conform with that. This work should not be used for any commercial purposes.

