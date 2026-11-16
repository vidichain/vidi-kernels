extern "C" __global__ void k(double* o){ o[threadIdx.x] = rint(1.5) + (double)(1.0f/3.0f); }
