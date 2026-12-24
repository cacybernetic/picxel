# Sources

This page lists every outside source that the project uses. Each source must
have a permissive licence that allows commercial use.

## Libraries

The licences below were read in the installed packages on 24 December 2026.

| Source | Where it is used | Licence |
|---|---|---|
| [PyTorch 2.14.0](https://github.com/pytorch/pytorch) | It runs the operations of `src/picxel/model.py`. | Apache-2.0, BSD-2-Clause, BSD-3-Clause, BSL-1.0 and MIT |
| [NumPy 2.2.6](https://github.com/numpy/numpy) | It holds the pixels in `src/picxel/preprocess.py`. | BSD |
| [Pillow 12.3.0](https://github.com/python-pillow/Pillow) | It reads the image files in `src/picxel/preprocess.py`. | MIT-CMU |
| [Matplotlib 3.10.9](https://github.com/matplotlib/matplotlib) | It draws the results in `src/picxel/preprocess.py`. | Python Software Foundation licence |

## Methods

The preprocessor uses well-known methods: the Sobel filter, bilinear resizing,
opponent colours and the distance to the mean colour. The code was written for
this project, and no article or outside code was copied.
