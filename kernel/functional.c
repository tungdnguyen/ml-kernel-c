#include "functional.h"

float relu(float x)
{
    // FINISHED: Implement relu
    if (x > 0) {
        return x;
    } else {
        return 0;
    }
}

void applyRelu(float *input, int inputSize)
{
    for (int i = 0; i < inputSize; i++)
    {
        input[i] = relu(input[i]);
    }
}

float *softmax(float *input, int inputSize)
{
    // FINISHED: Implement softmax
    // Find maximum of input vector
    float maxValue = input[0];
    for (int i = 1; i < inputSize; i++)
    {
        if (input[i] > maxValue)
        {
            maxValue = input[i];
        }
    }

    // Compute exp of input - maxInput to avoid underflow
    float expNumerator[inputSize];
    for (int i = 0; i < inputSize; i++)
    {
        expNumerator[i] = expf(input[i] - maxValue);
    }

    // Normalise and apply log
    float expSum = 0;
    for (int i = 0; i < inputSize; i++)
    {
        expSum += expNumerator[i];
    }

    float expSumLog = logf(expSum);

    float *output = (float *)malloc(inputSize * sizeof(float));
    for (int i = 0; i < inputSize; i++)
    {
        output[i] = input[i] - maxValue - expSumLog;
    }

    return output;
}