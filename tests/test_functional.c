#include "unity/unity.h"
#include "../kernel/kernel.h"
#include "test_functional.h"
#include <float.h>


void test_softmax_basic(void) {
    float input[] = {1.0, 2.0, 3.0};
    float *output = softmax(input, 3);
    float sum = 0.0;

    // Check that the sum of the output is 0 (because the output is log softmax)
    for (int i = 0; i < 3; i++) {
        sum += expf(output[i]);
    }

    TEST_ASSERT_FLOAT_WITHIN(1e-6, 1.0, sum);

    // Check that the maximum input corresponds to the maximum output
    int maxInputIndex = 0;
    int maxOutputIndex = 0;

    for (int i = 1; i < 3; i++) {
        if (input[i] > input[maxInputIndex]) {
            maxInputIndex = i;
        }
        if (output[i] > output[maxOutputIndex]) {
            maxOutputIndex = i;
        }
    }

    TEST_ASSERT_EQUAL_INT(maxInputIndex, maxOutputIndex);

    // Cleanup
    free(output);
}


void test_relu(void) {
    float inputs[] = {3.0f, 0.0f, -3.0f};
    float expected_outputs[] = {3.0f, 0.0f, 0.0f};
    int test_cases = sizeof(inputs)/sizeof(inputs[0]);

    for(int i = 0; i < test_cases; i++) {
        float output = relu(inputs[i]);
        TEST_ASSERT_FLOAT_WITHIN(1e-6, expected_outputs[i], output);
    }
}

void test_relu_very_small_numbers(void) {
    // Test with very small positive number
    TEST_ASSERT_FLOAT_WITHIN(1e-6, 0.0001f, relu(0.0001f));
    
    // Test with very small negative number
    TEST_ASSERT_FLOAT_WITHIN(1e-6, 0.0f, relu(-0.0001f));
}

void test_softmax_single_element(void) {
    float input[] = {5.0f};
    float *output = softmax(input, 1);
    
    // For single element, log-softmax should be 0 (log(1) = 0)
    TEST_ASSERT_FLOAT_WITHIN(1e-6, 0.0f, output[0]);
    
    free(output);
}

void test_softmax_negative_values(void) {
    float input[] = {-2.0f, -1.0f, -3.0f};
    float *output = softmax(input, 3);
    
    // Check that sum of exponentials equals 1
    float sum = 0.0;
    for (int i = 0; i < 3; i++) {
        sum += expf(output[i]);
    }
    TEST_ASSERT_FLOAT_WITHIN(1e-6, 1.0f, sum);
    
    // Check that the maximum input (-1.0) corresponds to maximum output
    // In log-softmax, the maximum input should have the highest (least negative) output
    int maxIndex = 1; // -1.0 is at index 1
    for (int i = 0; i < 3; i++) {
        if (i != maxIndex) {
            // output[maxIndex] should be greater than output[i]
            TEST_ASSERT_TRUE(output[maxIndex] > output[i]);
        }
    }
    
    free(output);
}

void test_softmax_equal_values(void) {
    float input[] = {2.0f, 2.0f, 2.0f};
    float *output = softmax(input, 3);
    
    // All outputs should be equal (log(1/3))
    float expected = logf(1.0f/3.0f);
    for (int i = 0; i < 3; i++) {
        TEST_ASSERT_FLOAT_WITHIN(1e-6, expected, output[i]);
    }
    
    // Check that sum of exponentials equals 1
    float sum = 0.0;
    for (int i = 0; i < 3; i++) {
        sum += expf(output[i]);
    }
    TEST_ASSERT_FLOAT_WITHIN(1e-6, 1.0f, sum);
    
    free(output);
}

void test_softmax_zeros(void) {
    float input[] = {0.0f, 0.0f, 0.0f};
    float *output = softmax(input, 3);
    
    // All outputs should be equal (log(1/3))
    float expected = logf(1.0f/3.0f);
    for (int i = 0; i < 3; i++) {
        TEST_ASSERT_FLOAT_WITHIN(1e-6, expected, output[i]);
    }
    
    // Check that sum of exponentials equals 1
    float sum = 0.0;
    for (int i = 0; i < 3; i++) {
        sum += expf(output[i]);
    }
    TEST_ASSERT_FLOAT_WITHIN(1e-6, 1.0f, sum);
    
    free(output);
}