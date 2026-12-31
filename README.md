# CUDA C++ Examples

This is the code from my [CUDA C++ video series](https://www.youtube.com/playlist?list=PLAQDc6sQjoQk) on YouTube.


## Examples

| Code | What it does | Video |
|---|---|---|
| [02-rgb-to-gray](02-rgb-to-gray) | Convert a color image to grayscale | [Watch #2](https://youtu.be/9Rs1LEmTMeQ) |
| [03-image-blur](03-image-blur) | Blur an image | [Watch #3](https://youtu.be/OsbYGXOTZzk) |
| [04-mat-mul](04-mat-mul) | Multiply two matrices | [Watch #4](https://youtu.be/7eKF3B3_slQ) |

New to CUDA? Watch [#1: Introduction to GPU Programming](https://youtu.be/uQlMFSpkhao) first.

## What you need

- An NVIDIA GPU
- [CUDA Toolkit](https://developer.nvidia.com/cuda-downloads)
- OpenCV, only for the two image examples

On Ubuntu, you can install OpenCV like this:

```bash
sudo apt install libopencv-dev pkg-config
```

## How to run

Go into the folder first, because the program looks for the image there.

**RGB to gray**

```bash
cd 02-rgb-to-gray
nvcc rgb_to_gray.cu -o rgb_to_gray $(pkg-config --cflags --libs opencv4)
./rgb_to_gray
```

The result is saved in `output_gray.png`.

**Image blur**

```bash
cd 03-image-blur
nvcc blur.cu -o blur $(pkg-config --cflags --libs opencv4)
./blur
```

The result is saved in `output_blurred.png`. For more blur, make `BLUR_SIZE` bigger in `blur.cu`.

**Matrix multiplication**

```bash
cd 04-mat-mul
nvcc mat_mul.cu -o mat_mul
./mat_mul
```

The result is printed in the terminal.

