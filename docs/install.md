# Installation

[![PyPI package](https://badge.fury.io/py/tensorwaves.svg)](https://pypi.org/project/tensorwaves)
[![Conda package](https://anaconda.org/conda-forge/tensorwaves/badges/version.svg)](https://anaconda.org/conda-forge/tensorwaves)
[![Supported Python versions](https://img.shields.io/pypi/pyversions/tensorwaves)](https://pypi.org/project/tensorwaves)

## Quick installation

The fastest way of installing this package is through PyPI or Conda:

:::{margin}

TensorWaves can work with different computational backends. They are provided through {ref}`optional dependencies <compwa:develop:Optional dependencies>`. [JAX](https://docs.jax.dev) is usually the fastest backend, so it's recommended to install that as in the install examples here.

:::

::::{tab-set}
:::{tab-item} PyPI

```shell
python3 -m pip install tensorwaves[jax]
```

To install the package with support for {doc}`amplitude analysis </amplitude-analysis>` run:

```shell
python3 -m pip install tensorwaves[jax,pwa]
```

:::
:::{tab-item} Conda

```shell
conda install -c conda-forge tensorwaves jax jaxlib
```

To install the package with support for {doc}`amplitude analysis </amplitude-analysis>` run:

```shell
conda install -c conda-forge ampform phasespace
```

:::
::::

This installs the [latest release](https://github.com/ComPWA/tensorwaves/releases) that you can find on the [`stable`](https://github.com/ComPWA/tensorwaves/tree/stable) branch.

Optional dependencies can be installed as follows:

```shell
pip install tensorwaves[pwa]  # installs tensorwaves with ampform
pip install tensorwaves[jax,scipy,tf]
pip install tensorwaves[scipy,torch]
pip install tensorwaves[all]  # all runtime dependencies
```

The `phsp` and `pwa` extras generate phase space samples with NumPy and do not install TensorFlow. To generate them with TensorFlow or JAX, install the `tf` or `jax` extra as well and select it with the `backend` argument of {class}`.PhaseSpaceGenerator` or {class}`.WeightedPhaseSpaceGenerator`.

TensorFlow does not support Python 3.15 and higher yet, so on those versions the `tf` extra installs nothing and the TensorFlow backend is unavailable. Use NumPy, JAX, Numba, or PyTorch instead.

The `torch` extra installs [PyTorch](https://pytorch.org). On Linux, `pip` selects a version with CUDA libraries that take up several GB. If you do not need these, first install [a CPU-only version](https://pytorch.org/get-started/locally).

<!-- cspell:ignore workqueue -->

## Threading with Numba

Numba functions evaluate events in parallel. If you call them from several Python threads at the same time, make sure that Numba uses a [thread-safe threading layer](https://numba.readthedocs.io/en/stable/user/threading-layer.html), such as `omp` or `tbb`. Numba falls back to `workqueue` if neither is available, and concurrent calls then terminate the Python process.

## Backend precision

TensorWaves uses 64-bit precision for JAX, TensorFlow, and PyTorch by default. Configure 32-bit precision before creating backend arrays or TensorWaves functions with:

```python
import tensorwaves

tensorwaves.configure(
    jax_precision="float32",
    tensorflow_precision="float32",
    torch_precision="float32",
)
```

The options are independent and can be specified separately.

Precision is a property of the backend, not of TensorWaves, so it applies from the moment it is set: arrays that were created earlier keep the dtype they were created with. A backend that has already been imported is reconfigured immediately, and one that has not is configured when TensorWaves first uses it. Calling {func}`tensorwaves.configure` right after your imports therefore covers both cases.

TensorWaves also respects JAX's `JAX_ENABLE_X64` environment variable. An explicit call to {func}`tensorwaves.configure` takes precedence over it. Note that JAX itself only reads that variable when it is imported, whereas TensorWaves reads it when it first uses JAX. TensorFlow and PyTorch have no equivalent environment variable, so `tensorflow_precision` and `torch_precision` are the only way to select their precision. For PyTorch, the precision is the default data type of the whole Python process (see {func}`torch.set_default_dtype`), so it also applies to neural networks that you create after TensorWaves has initialized PyTorch.

Importing a backend does not apply this precision by itself. If you use a backend directly before TensorWaves does, call {func}`tensorwaves.initialize` first. Otherwise, JAX for instance creates 32-bit arrays by default:

```python
import jax.numpy as jnp
import tensorwaves

tensorwaves.initialize("jax")
jnp.array([1.0]).dtype  # float64
```

The first initialization, whether explicit or automatic, overrides a precision set through the backend itself, such as with `jax.config.update("jax_enable_x64", False)`. Use {func}`tensorwaves.configure` instead.

:::::{container} full-width

::::{dropdown} **GPU support**

<!-- cspell:ignore cudnn dpkg jaxlib nvcc -->

Computations are fastest on a [GPU](https://en.wikipedia.org/wiki/Graphics_processing_unit). To get JAX and TensorFlow to work with your graphics card, you need to install at least [CUDA Toolkit **11.2**](https://developer.nvidia.com/cuda-downloads) and [cuDNN **8.1**](https://developer.nvidia.com/cudnn).

PyTorch wheels for Linux already contain the CUDA libraries, so they only require an NVIDIA driver. Unlike JAX and TensorFlow, PyTorch does not use the GPU by default. Select it before creating estimators with:

```python
import torch

torch.set_default_device("cuda")
```

This applies to the whole Python process. Functions with `backend="torch"` then return tensors on the GPU, which have to be moved to the CPU with [`Tensor.cpu()`](https://docs.pytorch.org/docs/stable/generated/torch.Tensor.cpu.html) before they can be used with NumPy or Matplotlib.

Below is an installation guide for installing TF and JAX with GPU support. These instructions may become outdated, so refer to [this TF page](https://www.tensorflow.org/install/gpu) and [these JAX instructions](https://docs.jax.dev/en/latest/installation.html#supported-platforms) if you run into trouble.

1. Download and install CUDA Toolkit **11.x** by following [these platform-dependent instructions](https://developer.nvidia.com/cuda-downloads). There may be dependency conflicts with existing NVIDIA packages. In that case, have a look [here](https://forums.developer.nvidia.com/t/cuda-install-unmet-dependencies-cuda-depends-cuda-10-0-10-0-130-but-it-is-not-going-to-be-installed/66488/6?u=user85126).
2. Tell the system where to find CUDA. In Ubuntu (or WSL-Ubuntu), this can be done by adding the following line to your [`.bashrc`](https://unix.stackexchange.com/a/129144) file:

   ```shell
   export PATH="$PATH:/usr/local/cuda/bin"
   ```

   But first, check if `/usr/local/cuda/bin` indeed exists!

3. Restart your machine. Then, launch a terminal to [check whether CUDA is installed](https://stackoverflow.com/a/9730706):

   ```shell
   nvcc --version
   ```

4. Download and install cuDNN following [these instructions](https://docs.nvidia.com/deeplearning/cudnn/installation/latest/index.html). Make sure that you download cuDNN **for CUDA 11.x**!

   In Ubuntu (Debian), there are two convenient options: (1) [installing through `apt`](https://docs.nvidia.com/deeplearning/cudnn/installation/latest/linux.html#package-manager-local-installation) or (2) [using a local installer](https://docs.nvidia.com/deeplearning/cudnn/installation/latest/linux.html#package-manager-local-installation).

5. **[Recommended]** Install JAX with GPU binaries in your {ref}`virtual environment <compwa:develop:Virtual environment>` following [these instructions](https://docs.jax.dev/en/latest/installation.html#supported-platforms).

   ```shell
   pip install --upgrade jax[cuda] jaxlib -f https://storage.googleapis.com/jax-releases/jax_releases.html
   ```

   It doesn't matter whether you do this before or after installing TensorWaves.

6. If TensorFlow can correctly find your GPU, the following should return a non-empty list:

   ```shell
   python3 -c 'import tensorflow as tf; print(tf.config.list_physical_devices("GPU"))'

   ```

   If JAX can correctly find your GPU, the following should return `gpu`:

   ```shell
   python3 -c 'from jax.lib import xla_bridge; print(xla_bridge.get_backend().platform)'
   ```

::::

:::::

The latest version on the [`main`](https://github.com/ComPWA/tensorwaves/tree/main) branch (or any other branch, tag, or commit) can be installed as follows:

```shell
python3 -m pip install git+https://github.com/ComPWA/tensorwaves@main
```

Or, with optional dependencies:

```{code-block} shell
:class: full-width
python3 -m pip install "tensorwaves[jax,pwa] @ git+https://github.com/ComPWA/tensorwaves@main"
```

## Developer installation

:::{include} ../CONTRIBUTING.md
:start-after: **[compwa.github.io/develop](https://compwa.github.io/develop)**!
:::

That's all! Have a look at {doc}`/usage` to try out the package. You can also have a look at {doc}`compwa:develop` for tips on how to work with this 'editable' developer setup!
