#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include "kernel/linear.h"

float *generate_random_vector(int size) {
    float *vector = (float *)malloc(size * sizeof(float));
    for (int i = 0; i < size; i++) {
        vector[i] = (float)rand() / RAND_MAX;
    }
    return vector;
}

float **generate_random_matrix(int rows, int cols) {
    float **matrix = (float **)malloc(rows * sizeof(float *));
    for (int i = 0; i < rows; i++) {
        matrix[i] = (float *)malloc(cols * sizeof(float));
        for (int j = 0; j < cols; j++) {
            matrix[i][j] = (float)rand() / RAND_MAX;
        }
    }
    return matrix;
}

void free_matrix(float **matrix, int rows) {
    for (int i = 0; i < rows; i++) {
        free(matrix[i]);
    }
    free(matrix);
}

int main(int argc, char *argv[]) {
    srand(time(NULL));
    
    int inputSize = (argc >= 2) ? atoi(argv[1]) : 1024;
    int outputSize = (argc >= 3) ? atoi(argv[2]) : inputSize;

    float *input = generate_random_vector(inputSize);
    float **weights = generate_random_matrix(outputSize, inputSize);
    float *biases = generate_random_vector(outputSize);

    printf("Performing naive linear...\n");
    float *output = linear(input, weights, biases, inputSize, outputSize);

    // Cleanup
    free(input);
    free_matrix(weights, outputSize);
    free(biases);
    free(output);

    printf("Naive Linear completed.\n");

    return 0;
}
