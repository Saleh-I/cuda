#include <stdio.h>
#include <stdlib.h>

#define WIDTH 4


__global__
void mat_mul_kernel(float *M, float *N, float *P, int width){

    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < width && col < width){
        float p_value = 0;
        for (int k = 0; k < width; k++)
        {
            p_value += M[row * width + k] * N[k * width + col];
        }
        P[row * width + col] = p_value;
        
    }
}


int main(){

    int width = WIDTH;
    int size = width * width * sizeof(float);


    // Create the matrices on the CPU
    float *M_h = (float*)malloc(size);
    float *N_h = (float*)malloc(size);
    float *P_h = (float*)malloc(size);

    // Fill M and N with simple values.
    for (int i = 0; i < width * width; i++)
    {
        M_h[i] = i;
        N_h[i] = 1;
    }

    // Allocate GPU memory for the matrices.
    float *M_d, *N_d, *P_d;
    cudaMalloc(&M_d, size);
    cudaMalloc(&N_d, size);
    cudaMalloc(&P_d, size);

    // Copy input matrices to GPU memory.
    cudaMemcpy(M_d, M_h, size, cudaMemcpyHostToDevice);
    cudaMemcpy(N_d, N_h, size, cudaMemcpyHostToDevice);
    

    // Lanuch the kernel.
    dim3 dimGrid(ceil(width/4.0), ceil(width/4.0), 1);
    dim3 dimBlock(4, 4, 1);
    mat_mul_kernel<<<dimGrid, dimBlock>>>(M_d, N_d, P_d, width);

    // Copy result back to CPU.
    cudaMemcpy(P_h, P_d, size, cudaMemcpyDeviceToHost);

    // Print the result.
    for(int row = 0; row < width; row++){
        for(int col = 0; col < width; col++){
            printf("%6.1f ", P_h[row * width + col]);
        }
        printf("\n");
    }

    cudaFree(M_d);
    cudaFree(N_d);
    cudaFree(P_d);
    free(M_h);
    free(N_h);
    free(P_h);


    return 0;
}