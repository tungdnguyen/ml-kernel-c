#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include "kernel/conv.h"

float ***generate_random_image(int numChannels, int size) {
    float ***image = (float ***)malloc(numChannels * sizeof(float **));
    for (int c = 0; c < numChannels; c++) {
        image[c] = (float **)malloc(size * sizeof(float *));
        for (int i = 0; i < size; i++) {
            image[c][i] = (float *)malloc(size * sizeof(float));
            for (int j = 0; j < size; j++) {
                image[c][i][j] = (float)rand() / RAND_MAX;
            }
        }
    }
    return image;
}

float ****generate_random_kernels(int numFilters, int numChannels, int kernelSize) {
    float ****kernels = (float ****)malloc(numFilters * sizeof(float ***));
    for (int f = 0; f < numFilters; f++) {
        kernels[f] = (float ***)malloc(numChannels * sizeof(float **));
        for (int c = 0; c < numChannels; c++) {
            kernels[f][c] = (float **)malloc(kernelSize * sizeof(float *));
            for (int i = 0; i < kernelSize; i++) {
                kernels[f][c][i] = (float *)malloc(kernelSize * sizeof(float));
                for (int j = 0; j < kernelSize; j++) {
                    kernels[f][c][i][j] = (float)rand() / RAND_MAX;
                }
            }
        }
    }
    return kernels;
}

float *generate_random_biases(int numFilters) {
    float *biases = (float *)malloc(numFilters * sizeof(float));
    for (int i = 0; i < numFilters; i++) {
        biases[i] = (float)rand() / RAND_MAX;
    }
    return biases;
}

void free_image(float ***image, int numChannels, int size) {
    for (int c = 0; c < numChannels; c++) {
        for (int i = 0; i < size; i++) {
            free(image[c][i]);
        }
        free(image[c]);
    }
    free(image);
}

void free_kernels(float ****kernels, int numFilters, int numChannels, int kernelSize) {
    for (int f = 0; f < numFilters; f++) {
        for (int c = 0; c < numChannels; c++) {
            for (int i = 0; i < kernelSize; i++) {
                free(kernels[f][c][i]);
            }
            free(kernels[f][c]);
        }
        free(kernels[f]);
    }
    free(kernels);
}

void free_conv_output(float ***output, int numFilters, int outputSize) {
    for (int f = 0; f < numFilters; f++) {
        for (int i = 0; i < outputSize; i++) {
            free(output[f][i]);
        }
        free(output[f]);
    }
    free(output);
}

int main(int argc, char *argv[]) {
    srand(time(NULL));
    
    int inputSize = (argc >= 2) ? atoi(argv[1]) : 64;
    int numChannels = (argc >= 3) ? atoi(argv[2]) : 3;
    int numFilters = (argc >= 4) ? atoi(argv[3]) : 32;
    int kernelSize = (argc >= 5) ? atoi(argv[4]) : 3;

    float ***image = generate_random_image(numChannels, inputSize);
    float ****kernels = generate_random_kernels(numFilters, numChannels, kernelSize);
    float *biases = generate_random_biases(numFilters);

    float ***output = convolution(image, numChannels, kernels, biases, numFilters, inputSize, kernelSize);

    // Cleanup
    free_image(image, numChannels, inputSize);
    free_kernels(kernels, numFilters, numChannels, kernelSize);
    free(biases);
    free_conv_output(output, numFilters, inputSize - kernelSize + 1);

    return 0;
}
