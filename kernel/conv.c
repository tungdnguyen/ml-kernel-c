#include "conv.h"

// Basic convolution operation
float ***convolution(float ***image, int numChannels, float ****kernel, float *biasData, int numFilters, int inputSize, int kernelSize)
{
    // FINISHED: Implement the convolution operation
    if (inputSize < kernelSize) {
        return NULL;
    }
    
    int outputSize = inputSize - kernelSize + 1;
    
    // Create output array on the heap
    float ***output = (float ***)malloc(numFilters * sizeof(float **));
    for (int f = 0; f < numFilters; f++) {
        output[f] = (float **)malloc(outputSize * sizeof(float *));
        for (int r = 0; r < outputSize; r++) {
            output[f][r] = (float *)malloc(outputSize * sizeof(float));
        }
    }

    // initialize output to the base bias value
    for (int filter = 0; filter < numFilters; filter++) {
        for (int row = 0; row < outputSize; row++) {
            for (int col = 0; col < outputSize; col++) {
                output[filter][row][col] = biasData[filter];
            }
        }
    }

    // For each filter, perform the convolution
    for (int filter = 0; filter < numFilters; filter++) {
        // For each channel, perform the convolution for that filter.
        float ***kernelFilter = kernel[filter];
        for (int channel = 0; channel < numChannels; channel++) {
            for (int row = 0; row + kernelSize <= inputSize; row++) {
                for (int col = 0; col + kernelSize <= inputSize; col++) {
                    for (int kernelRow = 0; kernelRow < kernelSize; kernelRow++) {
                        for (int kernelCol = 0; kernelCol < kernelSize; kernelCol++) {
                            output[filter][row][col] += image[channel][row + kernelRow][col + kernelCol] * kernelFilter[channel][kernelRow][kernelCol];
                        }
                    }
                }
            }
        }
    }

    return output;
}

// Im2col algorithm
float **im2col(float ***image, int numChannels, int imageSize, int kernelSize, int stride, int *outputSize)
{
    // TODO: Implement the im2col algorithm
}

// Im2col algorithm's inverse
float ***col2im(float **result, int num_kernels, int conv_rows, int conv_cols)
{
    // TODO: Implement the col2im algorithm
}

float **kernel_flatten(float ****kernel, int num_kernels, int kernel_size)
{
    float **flattened_kernels = (float **)malloc(num_kernels * sizeof(float *));
    for (int i = 0; i < num_kernels; i++)
    {
        flattened_kernels[i] = (float *)malloc(kernel_size * kernel_size * sizeof(float));
    }

    for (int k = 0; k < num_kernels; k++)
    {
        for (int i = 0; i < kernel_size; i++)
        {
            for (int j = 0; j < kernel_size; j++)
            {
                flattened_kernels[k][i * kernel_size + j] = kernel[k][0][i][j];
            }
        }
    }

    return flattened_kernels;
}

// Convolution with im2col algorithm
float ***convolution_im2col(float ***image, int numChannels, float ****kernel, float *biasData, int numFilters, int inputSize, int kernelSize, MatmulType matmul_type)
{
    // TODO: Implement the convolution operation with im2col algorithm
    // Flatten kernel

    // Apply im2col

    // Apply matmul

    // Apply col2im

    // Add bias and apply ReLU

    // Cleanup
}
