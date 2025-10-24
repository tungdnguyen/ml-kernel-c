#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include "kernel/functional.h"

float *generate_random_list(int rows) {
    float *list = (float *)malloc(rows * sizeof(float));
    for (int i = 0; i < rows; i++) {
        list[i] = (float)rand() / RAND_MAX * 4.0f - 2.0f; // Range: -2 to 2
    }
    return list;
}

int main() {
    srand(time(NULL));
    int A_rows = 100;

    float *A = generate_random_list(A_rows);

    printf("Performing naive softmax...\n");
    float *result = softmax(A, A_rows);

    // Cleanup
    free(A);
    free(result);

    printf("Naive softmax completed.\n");

    return 0;
}
