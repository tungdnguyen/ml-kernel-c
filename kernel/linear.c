#include "linear.h"

float *linear(float *input, float **weights, float *biases, int inputSize, int outputSize)
{
    //FINISHED: Implement the linear operation
    float *output = (float *)malloc(outputSize * sizeof(float));
    for (int i = 0; i < outputSize; i++)
    {
        output[i] = 0;
        for (int j = 0; j < inputSize; j++)
        {
            output[i] += weights[i][j] * input[j];
        }
    }
    for (int i = 0; i < outputSize; i++)
    {
        output[i] += biases[i];
    }
    return output;
}
