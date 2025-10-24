#include "unity/unity.h"
#include "../kernel/kernel.h"
#include "../utils/data_utils.h"
#include "test_conv.h"


#define EPSILON 0.000001f

void free_image(float*** image, int numChannels, int inputSize) {
    for (int c = 0; c < numChannels; c++) {
        for (int i = 0; i < inputSize; i++) {
            free(image[c][i]);
        }
        free(image[c]);
    }
    free(image);
}

void free_kernel(float**** kernel, int numFilters, int kernelSize) {
    for (int i = 0; i < numFilters; i++) {
        for (int j = 0; j < 1; j++) {
            for (int k = 0; k < kernelSize; k++) {
                free(kernel[i][j][k]);
            }
            free(kernel[i][j]);
        }
        free(kernel[i]);
    }
    free(kernel);
}

void free_convOutput(float*** convOutput, int numFilters, int outputSize) {
    for (int i = 0; i < numFilters; i++) {
        for (int j = 0; j < outputSize; j++) {
            free(convOutput[i][j]);
        }
        free(convOutput[i]);
    }
    free(convOutput);
}


void assert_float_array_equal_conv(float ***expected, float ***actual, int depth, int rows, int cols)
{
    for (int i = 0; i < depth; i++)
    {
        for (int j = 0; j < rows; j++)
        {
            for (int k = 0; k < cols; k++)
            {
                UNITY_TEST_ASSERT_FLOAT_WITHIN(EPSILON, expected[i][j][k], actual[i][j][k], __LINE__, "Arrays Not Equal!");
            }
        }
    }
}

void test_conv(void)
{
    // Setup
    float image_data[1][5][5] = {
        {
            {0, 0, 0, 0, 0},
            {0, 1, 1, 1, 0},
            {0, 1, 0, 1, 0},
            {0, 1, 1, 1, 0},
            {0, 0, 0, 0, 0}
        }
    };
    int numChannels = 1;
    float ***image = init_image(image_data, 5, numChannels);


    float kernel_data[1][1][3][3] = {
        {
            {
                {1, 0, 1},
                {2, 0, 2},
                {1, 0, 1}
            }
        }
    };
    int numFilters = 1;
    int kernelSize = 3;
    float ****kernel = init_kernel(kernel_data, numFilters, kernelSize);

    // Initialize the bias
    float *biasData = (float *)malloc(1 * sizeof(float));
    biasData[0] = 0;

    float ***expected = (float ***)malloc(1 * sizeof(float **));
    for(int i = 0; i < 1; i++) {
        expected[i] = (float **)malloc(3 * sizeof(float *));
        for(int j = 0; j < 3; j++) {
            expected[i][j] = (float *)malloc(3 * sizeof(float));
        }
    }
    
    // Initialize the expected result
    float expected_values[1][3][3] = {
        {
            {2, 6, 2},
            {2, 8, 2},
            {2, 6, 2}
        }
    };
    for (int i = 0; i < 1; i++) {
        for (int j = 0; j < 3; j++) {
            for (int k = 0; k < 3; k++) {
                expected[i][j][k] = expected_values[i][j][k];
            }
        }
    }

    // Run function under test
    float ***convOutput = convolution(image, numChannels, kernel, biasData, 1, 5, 3);

    // Check expectations
    assert_float_array_equal_conv(expected, convOutput, 1, 3, 3);

    // Cleanup
    free_image(image, numChannels, 5);
    free_kernel(kernel, 1, 3);
    free(biasData);
    for(int i = 0; i < 1; i++) {
        for(int j = 0; j < 3; j++) {
            free(expected[i][j]);
        }
        free(expected[i]);
    }
    free(expected);
    free_convOutput(convOutput, numFilters, kernelSize);
}

void test_conv_multiple_filters(void)
{
    // Test convolution with multiple filters
    float image_data[1][3][3] = {
        {
            {1, 2, 3},
            {4, 5, 6},
            {7, 8, 9}
        }
    };
    int numChannels = 1;
    
    float ***image = (float ***)malloc(numChannels * sizeof(float **));
    for (int c = 0; c < numChannels; c++) {
        image[c] = (float **)malloc(3 * sizeof(float *));
        for (int i = 0; i < 3; i++) {
            image[c][i] = (float *)malloc(3 * sizeof(float));
            for (int j = 0; j < 3; j++) {
                image[c][i][j] = image_data[c][i][j];
            }
        }
    }

    float kernel_data[2][1][2][2] = {
        {
            {
                {1, 0},
                {0, 1}
            }
        },
        {
            {
                {0, 1},
                {1, 0}
            }
        }
    };
    int numFilters = 2;
    int kernelSize = 2;
    
    float ****kernel = (float ****)malloc(numFilters * sizeof(float ***));
    for (int i = 0; i < numFilters; i++) {
        kernel[i] = (float ***)malloc(1 * sizeof(float **));
        for (int j = 0; j < 1; j++) {
            kernel[i][j] = (float **)malloc(kernelSize * sizeof(float *));
            for (int k = 0; k < kernelSize; k++) {
                kernel[i][j][k] = (float *)malloc(kernelSize * sizeof(float));
                for (int m = 0; m < kernelSize; m++) {
                    kernel[i][j][k][m] = kernel_data[i][j][k][m];
                }
            }
        }
    }

    float *biasData = (float *)malloc(2 * sizeof(float));
    biasData[0] = 0.0f;
    biasData[1] = 1.0f;

    float ***expected = (float ***)malloc(2 * sizeof(float **));
    for(int i = 0; i < 2; i++) {
        expected[i] = (float **)malloc(2 * sizeof(float *));
        for(int j = 0; j < 2; j++) {
            expected[i][j] = (float *)malloc(2 * sizeof(float));
        }
    }
    
    expected[0][0][0] = 6.0f; 
    expected[0][0][1] = 8.0f;  
    expected[0][1][0] = 12.0f;
    expected[0][1][1] = 14.0f;
    
    expected[1][0][0] = 7.0f;  
    expected[1][0][1] = 9.0f; 
    expected[1][1][0] = 13.0f; 
    expected[1][1][1] = 15.0f; 

    float ***convOutput = convolution(image, numChannels, kernel, biasData, numFilters, 3, kernelSize);

    assert_float_array_equal_conv(expected, convOutput, numFilters, 2, 2);

    // Cleanup
    free_image(image, numChannels, 3);
    free_kernel(kernel, numFilters, kernelSize);
    free(biasData);
    for(int i = 0; i < 2; i++) {
        for(int j = 0; j < 2; j++) {
            free(expected[i][j]);
        }
        free(expected[i]);
    }
    free(expected);
    free_convOutput(convOutput, numFilters, 2);
}

void test_conv_all_zeros(void)
{
    // Test with all-zero image
    float image_data[1][3][3] = {
        {
            {0, 0, 0},
            {0, 0, 0},
            {0, 0, 0}
        }
    };
    int numChannels = 1;
    
    // Create image manually
    float ***image = (float ***)malloc(numChannels * sizeof(float **));
    for (int c = 0; c < numChannels; c++) {
        image[c] = (float **)malloc(3 * sizeof(float *));
        for (int i = 0; i < 3; i++) {
            image[c][i] = (float *)malloc(3 * sizeof(float));
            for (int j = 0; j < 3; j++) {
                image[c][i][j] = image_data[c][i][j];
            }
        }
    }

    float kernel_data[1][1][2][2] = {
        {
            {
                {1, 2},
                {3, 4}
            }
        }
    };
    int numFilters = 1;
    int kernelSize = 2;
    
    // Create kernel manually
    float ****kernel = (float ****)malloc(numFilters * sizeof(float ***));
    for (int i = 0; i < numFilters; i++) {
        kernel[i] = (float ***)malloc(1 * sizeof(float **));
        for (int j = 0; j < 1; j++) {
            kernel[i][j] = (float **)malloc(kernelSize * sizeof(float *));
            for (int k = 0; k < kernelSize; k++) {
                kernel[i][j][k] = (float *)malloc(kernelSize * sizeof(float));
                for (int m = 0; m < kernelSize; m++) {
                    kernel[i][j][k][m] = kernel_data[i][j][k][m];
                }
            }
        }
    }

    float *biasData = (float *)malloc(1 * sizeof(float));
    biasData[0] = 5.0f; // Only bias should remain

    float ***expected = (float ***)malloc(1 * sizeof(float **));
    expected[0] = (float **)malloc(2 * sizeof(float *));
    for(int j = 0; j < 2; j++) {
        expected[0][j] = (float *)malloc(2 * sizeof(float));
    }
    
    // Expected values should all be just the bias
    expected[0][0][0] = 5.0f;
    expected[0][0][1] = 5.0f;
    expected[0][1][0] = 5.0f;
    expected[0][1][1] = 5.0f;

    float ***convOutput = convolution(image, numChannels, kernel, biasData, numFilters, 3, kernelSize);

    assert_float_array_equal_conv(expected, convOutput, numFilters, 2, 2);

    // Cleanup
    free_image(image, numChannels, 3);
    free_kernel(kernel, numFilters, kernelSize);
    free(biasData);
    for(int j = 0; j < 2; j++) {
        free(expected[0][j]);
    }
    free(expected[0]);
    free(expected);
    free_convOutput(convOutput, numFilters, 2);
}

void test_conv_negative_values(void)
{
    // Test with negative values
    float image_data[1][3][3] = {
        {
            {-1, -2, -3},
            {-4, -5, -6},
            {-7, -8, -9}
        }
    };
    int numChannels = 1;
    
    // Create image manually
    float ***image = (float ***)malloc(numChannels * sizeof(float **));
    for (int c = 0; c < numChannels; c++) {
        image[c] = (float **)malloc(3 * sizeof(float *));
        for (int i = 0; i < 3; i++) {
            image[c][i] = (float *)malloc(3 * sizeof(float));
            for (int j = 0; j < 3; j++) {
                image[c][i][j] = image_data[c][i][j];
            }
        }
    }

    float kernel_data[1][1][2][2] = {
        {
            {
                {1, -1},
                {-1, 1}
            }
        }
    };
    int numFilters = 1;
    int kernelSize = 2;
    
    // Create kernel manually
    float ****kernel = (float ****)malloc(numFilters * sizeof(float ***));
    for (int i = 0; i < numFilters; i++) {
        kernel[i] = (float ***)malloc(1 * sizeof(float **));
        for (int j = 0; j < 1; j++) {
            kernel[i][j] = (float **)malloc(kernelSize * sizeof(float *));
            for (int k = 0; k < kernelSize; k++) {
                kernel[i][j][k] = (float *)malloc(kernelSize * sizeof(float));
                for (int m = 0; m < kernelSize; m++) {
                    kernel[i][j][k][m] = kernel_data[i][j][k][m];
                }
            }
        }
    }

    float *biasData = (float *)malloc(1 * sizeof(float));
    biasData[0] = 0.0f;

    float ***expected = (float ***)malloc(1 * sizeof(float **));
    expected[0] = (float **)malloc(2 * sizeof(float *));
    for(int j = 0; j < 2; j++) {
        expected[0][j] = (float *)malloc(2 * sizeof(float));
    }
    
    // Expected values for negative convolution
    expected[0][0][0] = 0.0f;
    expected[0][0][1] = 0.0f; 
    expected[0][1][0] = 0.0f;
    expected[0][1][1] = 0.0f; 

    float ***convOutput = convolution(image, numChannels, kernel, biasData, numFilters, 3, kernelSize);

    assert_float_array_equal_conv(expected, convOutput, numFilters, 2, 2);

    // Cleanup
    free_image(image, numChannels, 3);
    free_kernel(kernel, numFilters, kernelSize);
    free(biasData);
    for(int j = 0; j < 2; j++) {
        free(expected[0][j]);
    }
    free(expected[0]);
    free(expected);
    free_convOutput(convOutput, numFilters, 2);
}

void test_conv_single_pixel(void)
{
    // Test with 1x1 image and 1x1 kernel
    float image_data[1][1][1] = {
        {
            {5.0f}
        }
    };
    int numChannels = 1;
    
    float ***image = (float ***)malloc(numChannels * sizeof(float **));
    for (int c = 0; c < numChannels; c++) {
        image[c] = (float **)malloc(1 * sizeof(float *));
        for (int i = 0; i < 1; i++) {
            image[c][i] = (float *)malloc(1 * sizeof(float));
            for (int j = 0; j < 1; j++) {
                image[c][i][j] = image_data[c][i][j];
            }
        }
    }

    float kernel_data[1][1][1][1] = {
        {
            {
                {2.0f}
            }
        }
    };
    int numFilters = 1;
    int kernelSize = 1;
    
    // Create kernel manually
    float ****kernel = (float ****)malloc(numFilters * sizeof(float ***));
    for (int i = 0; i < numFilters; i++) {
        kernel[i] = (float ***)malloc(1 * sizeof(float **));
        for (int j = 0; j < 1; j++) {
            kernel[i][j] = (float **)malloc(kernelSize * sizeof(float *));
            for (int k = 0; k < kernelSize; k++) {
                kernel[i][j][k] = (float *)malloc(kernelSize * sizeof(float));
                for (int m = 0; m < kernelSize; m++) {
                    kernel[i][j][k][m] = kernel_data[i][j][k][m];
                }
            }
        }
    }

    float *biasData = (float *)malloc(1 * sizeof(float));
    biasData[0] = 3.0f;

    float ***expected = (float ***)malloc(1 * sizeof(float **));
    expected[0] = (float **)malloc(1 * sizeof(float *));
    expected[0][0] = (float *)malloc(1 * sizeof(float));
    
    // Expected value: 5*2 + 3 = 13
    expected[0][0][0] = 13.0f;

    float ***convOutput = convolution(image, numChannels, kernel, biasData, numFilters, 1, kernelSize);

    assert_float_array_equal_conv(expected, convOutput, numFilters, 1, 1);

    // Cleanup
    free_image(image, numChannels, 1);
    free_kernel(kernel, numFilters, kernelSize);
    free(biasData);
    free(expected[0][0]);
    free(expected[0]);
    free(expected);
    free_convOutput(convOutput, numFilters, 1);
}

void test_conv_kernel_larger_than_input(void)
{
    // Test edge case where kernel size is larger than input size
    // This should result in no valid convolution positions
    float image_data[1][2][2] = {
        {
            {1, 2},
            {3, 4}
        }
    };
    int numChannels = 1;
    
    // Create image manually
    float ***image = (float ***)malloc(numChannels * sizeof(float **));
    for (int c = 0; c < numChannels; c++) {
        image[c] = (float **)malloc(2 * sizeof(float *));
        for (int i = 0; i < 2; i++) {
            image[c][i] = (float *)malloc(2 * sizeof(float));
            for (int j = 0; j < 2; j++) {
                image[c][i][j] = image_data[c][i][j];
            }
        }
    }

    float kernel_data[1][1][3][3] = {
        {
            {
                {1, 1, 1},
                {1, 1, 1},
                {1, 1, 1}
            }
        }
    };
    int numFilters = 1;
    int kernelSize = 3; // Kernel is 3x3, input is 2x2
    
    // Create kernel manually
    float ****kernel = (float ****)malloc(numFilters * sizeof(float ***));
    for (int i = 0; i < numFilters; i++) {
        kernel[i] = (float ***)malloc(1 * sizeof(float **));
        for (int j = 0; j < 1; j++) {
            kernel[i][j] = (float **)malloc(kernelSize * sizeof(float *));
            for (int k = 0; k < kernelSize; k++) {
                kernel[i][j][k] = (float *)malloc(kernelSize * sizeof(float));
                for (int m = 0; m < kernelSize; m++) {
                    kernel[i][j][k][m] = kernel_data[i][j][k][m];
                }
            }
        }
    }

    float *biasData = (float *)malloc(1 * sizeof(float));
    biasData[0] = 10.0f;

    float ***convOutput = convolution(image, numChannels, kernel, biasData, numFilters, 2, kernelSize);


    TEST_ASSERT_NULL(convOutput);

    // Cleanup
    free_image(image, numChannels, 2);
    free_kernel(kernel, numFilters, kernelSize);
    free(biasData);
}

void test_conv_multiple_channels(void)
{
    // Test convolution with 3 input channels
    float image_data[3][3][3] = {
        {
            {1, 2, 3},
            {4, 5, 6},
            {7, 8, 9}
        },
        {
            {10, 11, 12},
            {13, 14, 15},
            {16, 17, 18}
        },
        {
            {19, 20, 21},
            {22, 23, 24},
            {25, 26, 27}
        }
    };
    int numChannels = 3;
    
    // Create 3-channel image manually
    float ***image = (float ***)malloc(numChannels * sizeof(float **));
    for (int c = 0; c < numChannels; c++) {
        image[c] = (float **)malloc(3 * sizeof(float *));
        for (int i = 0; i < 3; i++) {
            image[c][i] = (float *)malloc(3 * sizeof(float));
            for (int j = 0; j < 3; j++) {
                image[c][i][j] = image_data[c][i][j];
            }
        }
    }

    // Create 3-channel kernel (1 filter with 3 channels)
    float kernel_data[1][3][2][2] = {
        {
            {
                {1, 0},
                {0, 1}
            },
            {
                {0, 1},
                {1, 0}
            },
            {
                {1, 1},
                {1, 1}
            }
        }
    };
    int numFilters = 1;
    int kernelSize = 2;
    
    // Create kernel manually for 3 channels
    float ****kernel = (float ****)malloc(numFilters * sizeof(float ***));
    for (int i = 0; i < numFilters; i++) {
        kernel[i] = (float ***)malloc(3 * sizeof(float **)); // 3 channels
        for (int j = 0; j < 3; j++) {
            kernel[i][j] = (float **)malloc(kernelSize * sizeof(float *));
            for (int k = 0; k < kernelSize; k++) {
                kernel[i][j][k] = (float *)malloc(kernelSize * sizeof(float));
                for (int m = 0; m < kernelSize; m++) {
                    kernel[i][j][k][m] = kernel_data[i][j][k][m];
                }
            }
        }
    }

    float *biasData = (float *)malloc(1 * sizeof(float));
    biasData[0] = 2.0f;

    // Calculate expected result manually:
    // For position (0,0): 
    // Channel 0: (1*1 + 2*0 + 4*0 + 5*1) = 1 + 5 = 6
    // Channel 1: (10*0 + 11*1 + 13*1 + 14*0) = 11 + 13 = 24  
    // Channel 2: (19*1 + 20*1 + 22*1 + 23*1) = 19 + 20 + 22 + 23 = 84
    // Total: 6 + 24 + 84 + 2(bias) = 116
    
    // For position (0,1):
    // Channel 0: (2*1 + 3*0 + 5*0 + 6*1) = 2 + 6 = 8
    // Channel 1: (11*0 + 12*1 + 14*1 + 15*0) = 12 + 14 = 26
    // Channel 2: (20*1 + 21*1 + 23*1 + 24*1) = 20 + 21 + 23 + 24 = 88
    // Total: 8 + 26 + 88 + 2(bias) = 124
    
    // For position (1,0):
    // Channel 0: (4*1 + 5*0 + 7*0 + 8*1) = 4 + 8 = 12
    // Channel 1: (13*0 + 14*1 + 16*1 + 17*0) = 14 + 16 = 30
    // Channel 2: (22*1 + 23*1 + 25*1 + 26*1) = 22 + 23 + 25 + 26 = 96
    // Total: 12 + 30 + 96 + 2(bias) = 140
    
    // For position (1,1):
    // Channel 0: (5*1 + 6*0 + 8*0 + 9*1) = 5 + 9 = 14
    // Channel 1: (14*0 + 15*1 + 17*1 + 18*0) = 15 + 17 = 32
    // Channel 2: (23*1 + 24*1 + 26*1 + 27*1) = 23 + 24 + 26 + 27 = 100
    // Total: 14 + 32 + 100 + 2(bias) = 148

    float ***expected = (float ***)malloc(1 * sizeof(float **));
    expected[0] = (float **)malloc(2 * sizeof(float *));
    for(int j = 0; j < 2; j++) {
        expected[0][j] = (float *)malloc(2 * sizeof(float));
    }
    
    expected[0][0][0] = 116.0f; // 6 + 24 + 84 + 2
    expected[0][0][1] = 124.0f; // 8 + 26 + 88 + 2
    expected[0][1][0] = 140.0f; // 12 + 30 + 96 + 2
    expected[0][1][1] = 148.0f; // 14 + 32 + 100 + 2

    float ***convOutput = convolution(image, numChannels, kernel, biasData, numFilters, 3, kernelSize);

    assert_float_array_equal_conv(expected, convOutput, numFilters, 2, 2);

    // Cleanup
    free_image(image, numChannels, 3);
    
    // Cleanup kernel with 3 channels
    for (int i = 0; i < numFilters; i++) {
        for (int j = 0; j < 3; j++) {
            for (int k = 0; k < kernelSize; k++) {
                free(kernel[i][j][k]);
            }
            free(kernel[i][j]);
        }
        free(kernel[i]);
    }
    free(kernel);
    
    free(biasData);
    for(int j = 0; j < 2; j++) {
        free(expected[0][j]);
    }
    free(expected[0]);
    free(expected);
    free_convOutput(convOutput, numFilters, 2);
}



