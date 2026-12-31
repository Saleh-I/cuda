#include <stdio.h>
#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

using namespace cv;



__global__
void rgb_to_gray_kernel(unsigned char * output_image, unsigned char * input_image, int width, int height){

    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;

    if (col < width && row < height){
        int gray_index = row * width + col;
        int rgb_index = gray_index * 3;

        unsigned char r = input_image[rgb_index];
        unsigned char g = input_image[rgb_index + 1];
        unsigned char b = input_image[rgb_index + 2];

        output_image[gray_index] = (unsigned char) (0.21f*r + 0.71f*g + 0.07f*b);
        
    }
}





int main(){

    // Read the input image.
    Mat image = imread("lena.jpg");

    // Convert the image from BGR to RGB
    cvtColor(image, image, COLOR_BGR2RGB);

    // Get the image dimensions.
    int width = image.cols;
    int height = image.rows;

    // Create a graysacle image with the same dimensions.
    Mat gray(height, width, CV_8UC1);

    // Allocate GPU memory for the input and output images.
    unsigned char *input_image_d, *output_image_d;
    cudaMalloc(&input_image_d, width * height * 3);
    cudaMalloc(&output_image_d, width * height);

    // Copy the input image to GPU memory.
    cudaMemcpy(input_image_d, image.data, width * height * 3, cudaMemcpyHostToDevice);

    // Launch the kernel.
    dim3 dimGrid(ceil(width/16.0), ceil(height/16.0), 1);
    dim3 dimBlock(16, 16, 1);
    rgb_to_gray_kernel<<<dimGrid, dimBlock>>>(output_image_d, input_image_d, width, height);

    // Copy result back to CPU.
    cudaMemcpy(gray.data, output_image_d, width * height, cudaMemcpyDeviceToHost);

    // Save the gray image.
    imwrite("output_gray.png", gray);

    cudaFree(input_image_d);
    cudaFree(output_image_d);



    return 0;
}