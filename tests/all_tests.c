#include "unity/unity.h"
#include "test_conv.h"
// #include "test_nn.h"
#include "test_functional.h"
#include "test_linear.h"
#include "test_matrix_ops.h"

void setUp(void) {
    /* Code here will run before each test */
}

void tearDown(void) {
    /* Code here will run after each test */
}

int main(void) {
    UNITY_BEGIN();

    // Test conv
    RUN_TEST(test_conv);
    RUN_TEST(test_conv_multiple_filters);
    RUN_TEST(test_conv_all_zeros);
    RUN_TEST(test_conv_negative_values);
    RUN_TEST(test_conv_single_pixel);
    RUN_TEST(test_conv_kernel_larger_than_input);
    RUN_TEST(test_conv_multiple_channels);

    // Test nn
    // RUN_TEST(test_flatten_basic);
    // RUN_TEST(test_predict_simple_array);
    // RUN_TEST(test_predict_all_same_values);
    // RUN_TEST(test_predict_mix_of_negatives_and_positives);

    // Test functional
    RUN_TEST(test_softmax_basic);
    RUN_TEST(test_relu);
    RUN_TEST(test_relu_very_small_numbers);
    RUN_TEST(test_softmax_single_element);
    RUN_TEST(test_softmax_negative_values);
    RUN_TEST(test_softmax_equal_values);
    RUN_TEST(test_softmax_zeros);

    // Test linear
    RUN_TEST(test_linear_basic);
    RUN_TEST(test_linear_basic2);
    RUN_TEST(test_linear_zero);
    RUN_TEST(test_linear_negative);
    RUN_TEST(test_linear_boundary_conditions);

    // Test matrix_ops
    RUN_TEST(test_matmul_square_matrices);
    RUN_TEST(test_matmul_incompatible_dimensions);
    RUN_TEST(test_matmul_zero);
    RUN_TEST(test_matmul_non_square_matrices);
    RUN_TEST(test_matmul_identity_matrices);

    return UNITY_END();
}
