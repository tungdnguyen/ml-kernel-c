#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include "kernel/functional.h"

float *generate_random_list(int rows) {
    float *list = (float *)malloc(rows * sizeof(float));
    for (int i = 0; i < rows; i++) {
        list[i] = (float)rand() / RAND_MAX;
    }
    return list;
}

int main() {
    srand(time(NULL));
    int A_rows = 1300;

    float *A = generate_random_list(A_rows);

    printf("Performing naive relu...\n");
    applyRelu(A, A_rows);

    // Cleanup
    free(A);

    printf("Naive Relu completed.\n");

    return 0;
}