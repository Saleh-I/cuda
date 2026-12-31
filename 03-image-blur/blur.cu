#include <stdio.h>
#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>


using namespace cv;
#define BLUR_SIZE 10



__global__
void blur_kernel(unsigned char *input_image, unsigned char *output_image, int width, int height){

    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;

    if (col < width && row < height){

        int row_start = max(0, row - BLUR_SIZE);
        int col_start = max(0, col - BLUR_SIZE);
        int row_end = min(height - 1, row + BLUR_SIZE);
        int col_end = min(width - 1, col + BLUR_SIZE);

        int sum = 0;
        for(int y = row_start; y <= row_end; y++){
            for (int x = col_start; x <= col_end; x++)
            {
                sum += input_image[y * width + x];
            }
            
        }
        int num_pixels = (row_end - row_start + 1) * (col_end - col_start + 1);
        output_image[row * width + col] = (unsigned char)(sum / num_pixels);
    }
}



int main(){

    // Read the image.
    Mat image = imread("image.png", IMREAD_GRAYSCALE);


    // Get the image dimensions.
    int width = image.cols;
    int height = image.rows;

    // Create a grayscale image with the same dimensions.
    Mat blurred(height, width, CV_8UC1);

    // Allocate GPU memory for the input and output images.
    unsigned char *input_image_d, *output_image_d;
    cudaMalloc(&input_image_d, width * height);
    cudaMalloc(&output_image_d, width * height);

    // Copy input image to GPU memory.
    cudaMemcpy(input_image_d, image.data, width * height, cudaMemcpyHostToDevice);

    // Launch the kernel
    dim3 dimGrid(ceil(width/16.0), ceil(height/16.0), 1);
    dim3 dimBlock(16, 16, 1);
    blur_kernel<<<dimGrid, dimBlock>>>(input_image_d, output_image_d, width, height);

    // Copy result back to CPU
    cudaMemcpy(blurred.data, output_image_d, width * height, cudaMemcpyDeviceToHost);

    // Save the blurred image.
    imwrite("output_blurred.png", blurred);

    cudaFree(input_image_d);
    cudaFree(output_image_d);




    return 0;
}