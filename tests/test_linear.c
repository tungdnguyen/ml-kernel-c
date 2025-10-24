#include "unity/unity.h"
#include "../kernel/kernel.h"
#include "test_linear.h"


void test_linear_basic(void)
{
    float input[] = {1.0, 2.0, 3.0};
    float *weights[] = {(float[]){1.0, 2.0, 3.0}, (float[]){4.0, 5.0, 6.0}};
    float biases[] = {0.1, 0.2};
    float *output = linear(input, weights, biases, 3, 2);
    TEST_ASSERT_EQUAL_FLOAT(14.1, output[0]);
    TEST_ASSERT_EQUAL_FLOAT(32.2, output[1]);

    // Cleanup
    free(output);
}

void test_linear_basic2(void)
{
    float input[] = {1.0, 2.0, 3.0};
    float *weights[] = {(float[]){1.0, 2.0, 3.0}, (float[]){4.0, 5.0, 6.0}};
    float biases[] = {0.1, 0.2};
    float *output = linear(input, weights, biases, 3, 2);
    TEST_ASSERT_EQUAL_FLOAT(14.1, output[0]);
    TEST_ASSERT_EQUAL_FLOAT(32.2, output[1]);

    // Cleanup
    free(output);
}

// Add more test cases as needed

void test_linear_zero(void)
{
    // Test with zero values
    float input_zero[] = {0.0, 0.0, 0.0};
    float *weights_zero[] = {(float[]){1.0, 2.0, 3.0}, (float[]){4.0, 5.0, 6.0}};
    float biases_zero[] = {0.1, 0.2};
    float *output_zero = linear(input_zero, weights_zero, biases_zero, 3, 2);
    TEST_ASSERT_EQUAL_FLOAT(0.1, output_zero[0]);
    TEST_ASSERT_EQUAL_FLOAT(0.2, output_zero[1]);
    free(output_zero);
}

void test_linear_negative(void)
{
    // Test with negative values
    float input_neg[] = {-1.0, -2.0, 3.0};
    float *weights_neg[] = {(float[]){1.0, 2.0, -1.0}, (float[]){-1.0, 1.0, 2.0}};
    float biases_neg[] = {-0.5, 0.5};
    float *output_neg = linear(input_neg, weights_neg, biases_neg, 3, 2);
    TEST_ASSERT_EQUAL_FLOAT(-1.0*1.0 + (-2.0)*2.0 + 3.0*(-1.0) + (-0.5), output_neg[0]);
    TEST_ASSERT_EQUAL_FLOAT(-1.0*(-1.0) + (-2.0)*1.0 + 3.0*2.0 + 0.5, output_neg[1]);
    free(output_neg);
}

void test_linear_boundary_conditions(void)
{
    // Test with very small values
    float input_small[] = {0.001, 0.002};
    float *weights_small[] = {(float[]){1000.0, 500.0}};
    float biases_small[] = {0.0001};
    float *output_small = linear(input_small, weights_small, biases_small, 2, 1);
    TEST_ASSERT_EQUAL_FLOAT(2.0001, output_small[0]);
    free(output_small);
}