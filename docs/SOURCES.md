# Sources

This page lists every outside source that the project uses. Each source must
have a permissive licence that allows commercial use.

## Libraries

The licences below were read in the installed packages on 24 December 2026.

| Source | Where it is used | Licence |
|---|---|---|
| [PyTorch 2.14.0](https://github.com/pytorch/pytorch) | It runs and trains the detector. | Apache-2.0, BSD-2-Clause, BSD-3-Clause, BSL-1.0 and MIT |
| [torchvision 0.29.0](https://github.com/pytorch/vision) | The tests compare our non-maximal suppression with its own. | BSD-3-Clause |
| [torchinfo 1.8.0](https://github.com/TylerYep/torchinfo) | It prints the architecture before the training. | MIT |
| [NumPy 2.2.6](https://github.com/numpy/numpy) | It holds the pixels and the boxes, and it computes the mAP. | BSD |
| [Pillow 12.3.0](https://github.com/python-pillow/Pillow) | It reads, changes and draws the images. | MIT-CMU |
| [Matplotlib 3.10.9](https://github.com/matplotlib/matplotlib) | It draws the curves and the preprocessing results. | Python Software Foundation licence |
| [Loguru 0.7.3](https://github.com/Delgan/loguru) | It writes the messages in the terminal and in the files. | MIT |
| [tqdm 4.70.1](https://github.com/tqdm/tqdm) | It draws the progress bars. | MPL-2.0 and MIT |
| [PyYAML 6.0.3](https://github.com/yaml/pyyaml) | It reads the settings. | MIT |
| [pytest 9.1.1](https://github.com/pytest-dev/pytest) | It runs the tests. | MIT |
| [ONNX 1.23.2](https://github.com/onnx/onnx) | It stores the exported detector. | Apache-2.0 |
| [ONNX Runtime 1.23.2](https://github.com/microsoft/onnxruntime) | The tests run the exported detector with it. | MIT |

The MPL-2.0 licence of tqdm allows commercial use. It only asks us to publish
the changes that we would make to the files of tqdm itself, and we make none.

## Methods

The code was written for this project, and no outside code was copied. The ideas
below are known from these projects, whose licences were read on 24 December
2026.

| Idea | Where it is used | Known from | Licence |
|---|---|---|---|
| Split the channels, improve one half, then mix the two halves. | `MixUnit` in `src/picxel/model.py` | ShuffleNet V2 in [torchvision](https://github.com/pytorch/vision) | BSD-3-Clause |
| Merge deep and fine maps in a feature pyramid (FPN). | `Network` in `src/picxel/model.py` | The FPN of [torchvision](https://github.com/pytorch/vision) | BSD-3-Clause |
| Find an object by the warm point at its centre. | `Postprocessor` and `src/picxel/loss.py` | [CenterNet](https://github.com/xingyizhou/CenterNet) | MIT |
| Let several cells around the centre learn the box. | `grid_targets` in `src/picxel/loss.py` | [TTFNet](https://github.com/ZJULearning/ttfnet) | Apache-2.0 |
| Merge each normalisation into its convolution before the detection. | `merge_layers` in `src/picxel/model.py` | The function `fuse_conv_bn_eval` of [PyTorch](https://github.com/pytorch/pytorch) | BSD-3-Clause |
| Compare all the pairs of boxes at once in the suppression. | `non_maximal_suppression` in `src/picxel/model.py` | The Fast NMS of [YOLACT](https://github.com/dbolya/yolact) | MIT |

The preprocessor, in `src/picxel/prepare.py` and `src/picxel/strips.py`, uses
classic methods: the Sobel filter, bilinear resizing, opponent colours and the
distance to the mean colour. The cutting of the image in strips was written for
this project.
