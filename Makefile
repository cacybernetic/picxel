# Short commands for the Mantis project. Run "make <target>".

install:
	uv venv --python 3.10 .venv && \
	uv pip install --python .venv/bin/python torch==2.14.0 torchvision==0.29.0 --index-url "https://download.pytorch.org/whl/cpu" && \
	uv pip install --python .venv/bin/python -r requirements.txt

cuda_install:
	uv venv --python 3.10 .venv && \
	uv pip install --python .venv/bin/python torch==2.14.0 torchvision==0.29.0 && \
	uv pip install --python .venv/bin/python -r requirements.txt

rocm_install:
	uv venv --python 3.10 .venv && \
	uv pip install --python .venv/bin/python torch==2.14.0 torchvision==0.29.0 --index-url "https://download.pytorch.org/whl/rocm7.2" && \
	uv pip install --python .venv/bin/python -r requirements.txt

toy_data:
	.venv/bin/python tools/make_toy_dataset.py --out data/toy

# ImageNet weights of MobileNetV4-Conv-S (timm, 15 MB). The configs read them with model.backbone_weights.
backbone_weights:
	mkdir -p weights && curl -L --fail -o weights/mobilenetv4_conv_small.e2400_r224_in1k.safetensors \
		"https://huggingface.co/timm/mobilenetv4_conv_small.e2400_r224_in1k/resolve/main/model.safetensors"

train_toy:
	.venv/bin/python train_mantis.py -c configs/toy.yaml

eval_toy:
	.venv/bin/python test_mantis.py -c configs/toy.yaml

train:
	.venv/bin/python train_mantis.py -c configs/cocov2.yaml

eval:
	.venv/bin/python test_mantis.py -c configs/cocov2.yaml

unit_tests:
	.venv/bin/python -m pytest -q tests

.PHONY: install cuda_install rocm_install toy_data backbone_weights train_toy eval_toy train eval unit_tests
