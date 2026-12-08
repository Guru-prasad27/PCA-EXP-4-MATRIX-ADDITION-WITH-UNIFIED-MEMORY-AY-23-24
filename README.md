# PCA-EXP-4-MATRIX-ADDITION-WITH-UNIFIED-MEMORY AY 23-24
<h3>AIM:</h3>
<h3>ENTER YOUR NAME: Guru Prasad D.R.</h3>
<h3>ENTER YOUR REGISTER NO: 212225040104</h3>
<h3>EX. NO: 4</h3>
<h3>DATE: 30/11/2026 </h3>
<h1> <align=center> MATRIX ADDITION WITH UNIFIED MEMORY </h3>
  Refer to the program sumMatrixGPUManaged.cu. Would removing the memsets below affect performance? If you can, check performance with nvprof or nvvp.</h3>

## AIM:
To perform Matrix addition with unified memory and check its performance with nvprof.
## EQUIPMENTS REQUIRED:
Hardware – PCs with NVIDIA GPU & CUDA NVCC
Google Colab with NVCC Compiler
## PROCEDURE:
1.	Setup Device and Properties
Initialize the CUDA device and get device properties.
2.	Set Matrix Size: Define the size of the matrix based on the command-line argument or default value.
Allocate Host Memory
3.	Allocate memory on the host for matrices A, B, hostRef, and gpuRef using cudaMallocManaged.
4.	Initialize Data on Host
5.	Generate random floating-point data for matrices A and B using the initialData function.
6.	Measure the time taken for initialization.
7.	Compute Matrix Sum on Host: Compute the matrix sum on the host using sumMatrixOnHost.
8.	Measure the time taken for matrix addition on the host.
9.	Invoke Kernel
10.	Define grid and block dimensions for the CUDA kernel launch.
11.	Warm-up the kernel with a dummy launch for unified memory page migration.
12.	Measure GPU Execution Time
13.	Launch the CUDA kernel to compute the matrix sum on the GPU.
14.	Measure the execution time on the GPU using cudaDeviceSynchronize and timing functions.
15.	Check for Kernel Errors
16.	Check for any errors that occurred during the kernel launch.
17.	Verify Results
18.	Compare the results obtained from the GPU computation with the results from the host to ensure correctness.
19.	Free Allocated Memory
20.	Free memory allocated on the device using cudaFree.
21.	Reset Device and Exit
22.	Reset the device using cudaDeviceReset and return from the main function.

## PROGRAM:

# With memset()
```
%%writefile unifmem1.cu
#include <stdio.h>
#include <cuda_runtime.h>
#include <cuda.h>
#include <sys/time.h>

#ifndef _COMMON_H
#define _COMMON_H

#define CHECK(call)                                                            \
{                                                                              \
    const cudaError_t error = call;                                            \
    if (error != cudaSuccess)                                                  \
    {                                                                          \
        fprintf(stderr, "Error: %s:%d, ", __FILE__, __LINE__);                 \
        fprintf(stderr, "code: %d, reason: %s\n", error,                       \
                cudaGetErrorString(error));                                    \
        exit(1);                                                               \
    }                                                                          \
}

#define CHECK_CUBLAS(call)                                                     \
{                                                                              \
    cublasStatus_t err;                                                        \
    if ((err = (call)) != CUBLAS_STATUS_SUCCESS)                               \
    {                                                                          \
        fprintf(stderr, "Got CUBLAS error %d at %s:%d\n", err, __FILE__,       \
                __LINE__);                                                     \
        exit(1);                                                               \
    }                                                                          \
}

#define CHECK_CURAND(call)                                                     \
{                                                                              \
    curandStatus_t err;                                                        \
    if ((err = (call)) != CURAND_STATUS_SUCCESS)                               \
    {                                                                          \
        fprintf(stderr, "Got CURAND error %d at %s:%d\n", err, __FILE__,       \
                __LINE__);                                                     \
        exit(1);                                                               \
    }                                                                          \
}

#define CHECK_CUFFT(call)                                                      \
{                                                                              \
    cufftResult err;                                                           \
    if ( (err = (call)) != CUFFT_SUCCESS)                                      \
    {                                                                          \
        fprintf(stderr, "Got CUFFT error %d at %s:%d\n", err, __FILE__,        \
                __LINE__);                                                     \
        exit(1);                                                               \
    }                                                                          \
}

#define CHECK_CUSPARSE(call)                                                   \
{                                                                              \
    cusparseStatus_t err;                                                      \
    if ((err = (call)) != CUSPARSE_STATUS_SUCCESS)                             \
    {                                                                          \
        fprintf(stderr, "Got error %d at %s:%d\n", err, __FILE__, __LINE__);   \
        cudaError_t cuda_err = cudaGetLastError();                             \
        if (cuda_err != cudaSuccess)                                           \
        {                                                                      \
            fprintf(stderr, "  CUDA error \"%s\" also detected\n",             \
                    cudaGetErrorString(cuda_err));                             \
        }                                                                      \
        exit(1);                                                               \
    }                                                                          \
}

inline double seconds()
{
    struct timeval tp;
    struct timezone tzp;
    int i = gettimeofday(&tp, &tzp);
    return ((double)tp.tv_sec + (double)tp.tv_usec * 1.e-6);
}

#endif // _COMMON_H

#include <cuda_runtime.h>
#include <stdio.h>
#include <cuda_runtime.h>
#include <stdio.h>

void initialData(float *ip, const int size)
{
    int i;
    for (i = 0; i < size; i++)
    {
        ip[i] = (float)( rand() & 0xFF ) / 10.0f;
    }
    return;
}

void sumMatrixOnHost(float *A, float *B, float *C, const int nx, const int ny)
{
    float *ia = A;
    float *ib = B;
    float *ic = C;

    for (int iy = 0; iy < ny; iy++)
    {
        for (int ix = 0; ix < nx; ix++)
        {
            ic[ix] = ia[ix] + ib[ix];
        }

        ia += nx;
        ib += nx;
        ic += nx;
    }

    return;
}

void checkResult(float *hostRef, float *gpuRef, const int N)
{
    double epsilon = 1.0E-8;
    bool match = 1;

    for (int i = 0; i < N; i++)
    {
        if (abs(hostRef[i] - gpuRef[i]) > epsilon)
        {
            match = 0;
            printf("host %f gpu %f\n", hostRef[i], gpuRef[i]);
            break;
        }
    }

    if (!match)
    {
        printf("Arrays do not match.\n\n");
    }
}

// grid 2D block 2D
__global__ void sumMatrixGPU(float *MatA, float *MatB, float *MatC, int nx,
                             int ny)
{
  unsigned int ix = threadIdx.x+blockIdx.x*blockDim.x;
  unsigned int iy = threadIdx.y+blockIdx.y*blockDim.y;
  unsigned int idx = iy*nx+ix;

  if(ix<nx&&iy<ny)
  {
    MatC[idx]=MatA[idx]+MatB[idx];
  }

// Write Your Matrix Addition Code here
}

int main(int argc, char **argv)
{
    printf("%s Starting ", argv[0]);

    // set up device
    int dev = 0;
    cudaDeviceProp deviceProp;
    CHECK(cudaGetDeviceProperties(&deviceProp, dev));
    printf("using Device %d: %s\n", dev, deviceProp.name);
    CHECK(cudaSetDevice(dev));

    // set up data size of matrix
    int nx, ny;
    int ishift = 12;

    if  (argc > 1) ishift = atoi(argv[1]);

    nx = ny = 1 << ishift;

    int nxy = nx * ny;
    int nBytes = nxy * sizeof(float);
    printf("Matrix size: nx %d ny %d\n", nx, ny);

    // malloc host memory
    float *A, *B, *hostRef, *gpuRef;
    CHECK(cudaMallocManaged((void **)&A, nBytes));
    CHECK(cudaMallocManaged((void **)&B, nBytes));
    CHECK(cudaMallocManaged((void **)&gpuRef,  nBytes);  );
    CHECK(cudaMallocManaged((void **)&hostRef, nBytes););


    // initialize data at host side
    double iStart = seconds();
    initialData(A, nxy);
    initialData(B, nxy);
    double iElaps = seconds() - iStart;
    printf("initialization: \t %f sec\n", iElaps);

    memset(hostRef, 0, nBytes);
    memset(gpuRef, 0, nBytes);

    // add matrix at host side for result checks
    iStart = seconds();
    sumMatrixOnHost(A, B, hostRef, nx, ny);
    iElaps = seconds() - iStart;
    printf("sumMatrix on host:\t %f sec\n", iElaps);

    // invoke kernel at host side
    int dimx = 32;
    int dimy = 32;
    dim3 block(dimx, dimy);
    dim3 grid((nx + block.x - 1) / block.x, (ny + block.y - 1) / block.y);

    // warm-up kernel, with unified memory all pages will migrate from host to
    // device
    sumMatrixGPU<<<grid, block>>>(A, B, gpuRef, 1, 1);

    // after warm-up, time with unified memory
    iStart = seconds();




//   Type your code here to launch your kernel

    sumMatrixGPU<<<grid, block>>>(A, B, gpuRef, nx, ny);



    CHECK(cudaDeviceSynchronize());
    iElaps = seconds() - iStart;
    printf("sumMatrix on gpu :\t %f sec <<<(%d,%d), (%d,%d)>>> \n", iElaps,
            grid.x, grid.y, block.x, block.y);

    // check kernel error
    CHECK(cudaGetLastError());

    // check device results
    checkResult(hostRef, gpuRef, nxy);

    // free device global memory
    CHECK(cudaFree(A));
    CHECK(cudaFree(B));
    CHECK(cudaFree(hostRef));
    CHECK(cudaFree(gpuRef));

    // reset device
    CHECK(cudaDeviceReset());

    return (0);
}
```
# without memset()
```
%%writefile unifmem2.cu
#include <stdio.h>
#include <cuda_runtime.h>
#include <cuda.h>
#include <sys/time.h>

#ifndef _COMMON_H
#define _COMMON_H

#define CHECK(call)                                                            \
{                                                                              \
    const cudaError_t error = call;                                            \
    if (error != cudaSuccess)                                                  \
    {                                                                          \
        fprintf(stderr, "Error: %s:%d, ", __FILE__, __LINE__);                 \
        fprintf(stderr, "code: %d, reason: %s\n", error,                       \
                cudaGetErrorString(error));                                    \
        exit(1);                                                               \
    }                                                                          \
}

#define CHECK_CUBLAS(call)                                                     \
{                                                                              \
    cublasStatus_t err;                                                        \
    if ((err = (call)) != CUBLAS_STATUS_SUCCESS)                               \
    {                                                                          \
        fprintf(stderr, "Got CUBLAS error %d at %s:%d\n", err, __FILE__,       \
                __LINE__);                                                     \
        exit(1);                                                               \
    }                                                                          \
}

#define CHECK_CURAND(call)                                                     \
{                                                                              \
    curandStatus_t err;                                                        \
    if ((err = (call)) != CURAND_STATUS_SUCCESS)                               \
    {                                                                          \
        fprintf(stderr, "Got CURAND error %d at %s:%d\n", err, __FILE__,       \
                __LINE__);                                                     \
        exit(1);                                                               \
    }                                                                          \
}

#define CHECK_CUFFT(call)                                                      \
{                                                                              \
    cufftResult err;                                                           \
    if ( (err = (call)) != CUFFT_SUCCESS)                                      \
    {                                                                          \
        fprintf(stderr, "Got CUFFT error %d at %s:%d\n", err, __FILE__,        \
                __LINE__);                                                     \
        exit(1);                                                               \
    }                                                                          \
}

#define CHECK_CUSPARSE(call)                                                   \
{                                                                              \
    cusparseStatus_t err;                                                      \
    if ((err = (call)) != CUSPARSE_STATUS_SUCCESS)                             \
    {                                                                          \
        fprintf(stderr, "Got error %d at %s:%d\n", err, __FILE__, __LINE__);   \
        cudaError_t cuda_err = cudaGetLastError();                             \
        if (cuda_err != cudaSuccess)                                           \
        {                                                                      \
            fprintf(stderr, "  CUDA error \"%s\" also detected\n",             \
                    cudaGetErrorString(cuda_err));                             \
        }                                                                      \
        exit(1);                                                               \
    }                                                                          \
}

inline double seconds()
{
    struct timeval tp;
    struct timezone tzp;
    int i = gettimeofday(&tp, &tzp);
    return ((double)tp.tv_sec + (double)tp.tv_usec * 1.e-6);
}

#endif // _COMMON_H

#include <cuda_runtime.h>
#include <stdio.h>
#include <cuda_runtime.h>
#include <stdio.h>

void initialData(float *ip, const int size)
{
    int i;
    for (i = 0; i < size; i++)
    {
        ip[i] = (float)( rand() & 0xFF ) / 10.0f;
    }
    return;
}

void sumMatrixOnHost(float *A, float *B, float *C, const int nx, const int ny)
{
    float *ia = A;
    float *ib = B;
    float *ic = C;

    for (int iy = 0; iy < ny; iy++)
    {
        for (int ix = 0; ix < nx; ix++)
        {
            ic[ix] = ia[ix] + ib[ix];
        }

        ia += nx;
        ib += nx;
        ic += nx;
    }

    return;
}

void checkResult(float *hostRef, float *gpuRef, const int N)
{
    double epsilon = 1.0E-8;
    bool match = 1;

    for (int i = 0; i < N; i++)
    {
        if (abs(hostRef[i] - gpuRef[i]) > epsilon)
        {
            match = 0;
            printf("host %f gpu %f\n", hostRef[i], gpuRef[i]);
            break;
        }
    }

    if (!match)
    {
        printf("Arrays do not match.\n\n");
    }
}

// grid 2D block 2D
__global__ void sumMatrixGPU(float *MatA, float *MatB, float *MatC, int nx,
                             int ny)
{
  unsigned int ix = threadIdx.x+blockIdx.x*blockDim.x;
  unsigned int iy = threadIdx.y+blockIdx.y*blockDim.y;
  unsigned int idx = iy*nx+ix;

  if(ix<nx&&iy<ny)
  {
    MatC[idx]=MatA[idx]+MatB[idx];
  }

// Write Your Matrix Addition Code here
}

int main(int argc, char **argv)
{
    printf("%s Starting ", argv[0]);

    // set up device
    int dev = 0;
    cudaDeviceProp deviceProp;
    CHECK(cudaGetDeviceProperties(&deviceProp, dev));
    printf("using Device %d: %s\n", dev, deviceProp.name);
    CHECK(cudaSetDevice(dev));

    // set up data size of matrix
    int nx, ny;
    int ishift = 12;

    if  (argc > 1) ishift = atoi(argv[1]);

    nx = ny = 1 << ishift;

    int nxy = nx * ny;
    int nBytes = nxy * sizeof(float);
    printf("Matrix size: nx %d ny %d\n", nx, ny);

    // malloc host memory
    float *A, *B, *hostRef, *gpuRef;
    CHECK(cudaMallocManaged((void **)&A, nBytes));
    CHECK(cudaMallocManaged((void **)&B, nBytes));
    CHECK(cudaMallocManaged((void **)&gpuRef,  nBytes);  );
    CHECK(cudaMallocManaged((void **)&hostRef, nBytes););


    // initialize data at host side
    double iStart = seconds();
    initialData(A, nxy);
    initialData(B, nxy);
    double iElaps = seconds() - iStart;
    printf("initialization: \t %f sec\n", iElaps);


    // add matrix at host side for result checks
    iStart = seconds();
    sumMatrixOnHost(A, B, hostRef, nx, ny);
    iElaps = seconds() - iStart;
    printf("sumMatrix on host:\t %f sec\n", iElaps);

    // invoke kernel at host side
    int dimx = 32;
    int dimy = 32;
    dim3 block(dimx, dimy);
    dim3 grid((nx + block.x - 1) / block.x, (ny + block.y - 1) / block.y);

    // warm-up kernel, with unified memory all pages will migrate from host to
    // device
    sumMatrixGPU<<<grid, block>>>(A, B, gpuRef, 1, 1);

    // after warm-up, time with unified memory
    iStart = seconds();




//   Type your code here to launch your kernel

    sumMatrixGPU<<<grid, block>>>(A, B, gpuRef, nx, ny);



    CHECK(cudaDeviceSynchronize());
    iElaps = seconds() - iStart;
    printf("sumMatrix on gpu :\t %f sec <<<(%d,%d), (%d,%d)>>> \n", iElaps,
            grid.x, grid.y, block.x, block.y);

    // check kernel error
    CHECK(cudaGetLastError());

    // check device results
    checkResult(hostRef, gpuRef, nxy);

    // free device global memory
    CHECK(cudaFree(A));
    CHECK(cudaFree(B));
    CHECK(cudaFree(hostRef));
    CHECK(cudaFree(gpuRef));

    // reset device
    CHECK(cudaDeviceReset());

    return (0);
}
```
## OUTPUT:

# With memset():

```
Collecting data...
/content/./unifmem1 Starting using Device 0: Tesla T4
Matrix size: nx 4096 ny 4096
initialization: 	 0.794897 sec
sumMatrix on host:	 0.101461 sec
sumMatrix on gpu :	 0.110858 sec <<<(128,128), (32,32)>>> 
Generating '/tmp/nsys-report-660d.qdstrm'
[1/8] [========================100%] report1.nsys-rep
[2/8] [========================100%] report1.sqlite
[3/8] Executing 'nvtx_sum' stats report
SKIPPED: /content/report1.sqlite does not contain NV Tools Extension (NVTX) data.
[4/8] Executing 'osrt_sum' stats report

 Time (%)  Total Time (ns)  Num Calls    Avg (ns)      Med (ns)    Min (ns)   Max (ns)    StdDev (ns)        Name     
 --------  ---------------  ---------  ------------  ------------  --------  -----------  ------------  --------------
     90.9    3,182,015,692        156  20,397,536.5  10,070,071.0    21,861  388,084,373  39,264,670.9  poll          
      8.3      290,664,306        728     399,264.2      25,457.0     1,006   21,115,027   1,175,485.3  ioctl         
      0.5       17,607,670         31     567,989.4      11,109.0     2,467    5,594,420   1,409,317.4  mmap          
      0.1        4,206,806         56      75,121.5      16,113.5     8,336    1,418,200     255,996.8  mmap64        
      0.1        3,094,157          6     515,692.8     429,039.0    15,936    1,152,260     544,458.4  sem_timedwait 
      0.0        1,520,902         23      66,126.2      24,680.0     2,831      763,497     158,296.9  write         
      0.0          470,203         47      10,004.3       9,279.0     3,305       24,196       3,987.2  open64        
      0.0          420,906         17      24,759.2       5,368.0     2,489      333,286      79,534.4  munmap        
      0.0          257,235         36       7,145.4       4,238.5     1,696       24,694       5,941.0  fopen         
      0.0          122,343          2      61,171.5      61,171.5    61,151       61,192          29.0  pthread_create
      0.0           78,242         22       3,556.5       3,306.0     1,008        8,314       1,853.8  close         
      0.0           72,153         27       2,672.3       1,713.0     1,046       14,256       2,559.1  fclose        
      0.0           64,861          1      64,861.0      64,861.0    64,861       64,861           0.0  fgets         
      0.0           39,365          6       6,560.8       6,219.0     2,456       12,182       3,431.5  open          
      0.0           31,319         15       2,087.9       1,423.0     1,066        8,229       1,873.2  read          
      0.0           19,677          3       6,559.0       6,419.0     5,890        7,368         748.9  pipe2         
      0.0           19,489          2       9,744.5       9,744.5     7,263       12,226       3,509.4  socket        
      0.0           12,045          1      12,045.0      12,045.0    12,045       12,045           0.0  connect       
      0.0            6,349          2       3,174.5       3,174.5     3,171        3,178           4.9  fwrite        
      0.0            3,020          1       3,020.0       3,020.0     3,020        3,020           0.0  listen        
      0.0            1,996          1       1,996.0       1,996.0     1,996        1,996           0.0  bind          

[5/8] Executing 'cuda_api_sum' stats report

 Time (%)  Total Time (ns)  Num Calls    Avg (ns)       Med (ns)      Min (ns)     Max (ns)    StdDev (ns)                Name             
 --------  ---------------  ---------  -------------  -------------  -----------  -----------  ------------  ------------------------------
     45.1      123,053,416          1  123,053,416.0  123,053,416.0  123,053,416  123,053,416           0.0  cudaDeviceReset               
     40.6      110,840,240          1  110,840,240.0  110,840,240.0  110,840,240  110,840,240           0.0  cudaDeviceSynchronize         
      8.0       21,825,547          4    5,456,386.8       41,385.5       22,315   21,720,461  10,842,725.6  cudaMallocManaged             
      6.0       16,310,607          4    4,077,651.8    4,059,910.0    2,527,922    5,662,865   1,431,858.8  cudaFree                      
      0.4        1,017,055          2      508,527.5      508,527.5       11,222    1,005,833     703,296.2  cudaLaunchKernel              
      0.0           78,118          1       78,118.0       78,118.0       78,118       78,118           0.0  cuLibraryLoadData             
      0.0            8,847          1        8,847.0        8,847.0        8,847        8,847           0.0  cuCtxSynchronize              
      0.0            1,114          1        1,114.0        1,114.0        1,114        1,114           0.0  cuModuleGetLoadingMode        
      0.0            1,080          2          540.0          540.0          539          541           1.4  cuKernelGetName               
      0.0              903          1          903.0          903.0          903          903           0.0  cudaGetDeviceProperties_v12000
      0.0              830          1          830.0          830.0          830          830           0.0  cuLibraryGetKernel            

[6/8] Executing 'cuda_gpu_kern_sum' stats report

 Time (%)  Total Time (ns)  Instances    Avg (ns)      Med (ns)    Min (ns)    Max (ns)    StdDev (ns)                         Name                       
 --------  ---------------  ---------  ------------  ------------  ---------  -----------  ------------  -------------------------------------------------
    100.0      110,844,625          2  55,422,312.5  55,422,312.5  1,464,476  109,380,149  76,307,904.2  sumMatrixGPU(float *, float *, float *, int, int)

[7/8] Executing 'cuda_gpu_mem_time_sum' stats report

 Time (%)  Total Time (ns)  Count  Avg (ns)  Med (ns)  Min (ns)  Max (ns)  StdDev (ns)               Operation              
 --------  ---------------  -----  --------  --------  --------  --------  -----------  ------------------------------------
     83.3       28,839,925  5,107   5,647.1   3,135.0     2,462    99,070     10,791.8  [CUDA memcpy Unified Host-to-Device]
     16.7        5,792,988    384  15,085.9   4,319.0     1,919    84,766     22,866.0  [CUDA memcpy Unified Device-to-Host]

[8/8] Executing 'cuda_gpu_mem_size_sum' stats report

 Total (MB)  Count  Avg (MB)  Med (MB)  Min (MB)  Max (MB)  StdDev (MB)               Operation              
 ----------  -----  --------  --------  --------  --------  -----------  ------------------------------------
    201.327  5,107     0.039     0.008     0.004     1.028        0.132  [CUDA memcpy Unified Host-to-Device]
     67.109    384     0.175     0.033     0.004     1.044        0.301  [CUDA memcpy Unified Device-to-Host]

Generated:
	/content/report1.nsys-rep
	/content/report1.sqlite
```
# Without memset():
```
Collecting data...
/content/./unifmem2 Starting using Device 0: Tesla T4
Matrix size: nx 4096 ny 4096
initialization: 	 0.713608 sec
sumMatrix on host:	 0.089174 sec
sumMatrix on gpu :	 0.045135 sec <<<(128,128), (32,32)>>> 
Generating '/tmp/nsys-report-6b73.qdstrm'
[1/8] [========================100%] report2.nsys-rep
[2/8] [========================100%] report2.sqlite
[3/8] Executing 'nvtx_sum' stats report
SKIPPED: /content/report2.sqlite does not contain NV Tools Extension (NVTX) data.
[4/8] Executing 'osrt_sum' stats report

 Time (%)  Total Time (ns)  Num Calls    Avg (ns)      Med (ns)    Min (ns)   Max (ns)    StdDev (ns)            Name         
 --------  ---------------  ---------  ------------  ------------  --------  -----------  ------------  ----------------------
     89.6    2,548,733,145        132  19,308,584.4  10,083,698.5     1,023  303,375,874  34,986,124.5  poll                  
      9.7      275,097,855        715     384,752.2      19,103.0     1,022   18,190,466   1,061,292.0  ioctl                 
      0.5       14,138,834         31     456,091.4      10,968.0     2,392    4,696,859   1,150,178.2  mmap                  
      0.1        3,488,949         56      62,302.7      13,988.5     8,035    1,253,977     213,139.1  mmap64                
      0.1        2,254,990         20     112,749.5      40,779.5     9,867      557,528     155,657.3  sem_timedwait         
      0.0          389,834         47       8,294.3       8,237.0     1,982       16,154       2,829.8  open64                
      0.0          379,056         17      22,297.4       5,840.0     3,262      213,177      51,166.9  munmap                
      0.0          364,816         23      15,861.6      17,685.0     1,085       30,987      10,443.0  write                 
      0.0          189,207         36       5,255.8       2,934.5     1,086       22,757       4,810.7  fopen                 
      0.0          165,463          1     165,463.0     165,463.0   165,463      165,463           0.0  pthread_join          
      0.0          158,750          2      79,375.0      79,375.0    55,407      103,343      33,895.9  pthread_create        
      0.0           89,639         21       4,268.5       3,493.0     1,091       11,926       3,038.7  close                 
      0.0           81,382          1      81,382.0      81,382.0    81,382       81,382           0.0  pthread_cond_wait     
      0.0           59,724         22       2,714.7       1,496.5     1,116       23,450       4,670.1  read                  
      0.0           50,416         16       3,151.0       1,844.5     1,022       20,489       4,693.0  fclose                
      0.0           35,861          1      35,861.0      35,861.0    35,861       35,861           0.0  fgets                 
      0.0           27,525          6       4,587.5       4,532.0     1,568        7,995       2,349.5  open                  
      0.0           21,176          3       7,058.7       6,919.0     5,526        8,731       1,607.1  pipe2                 
      0.0           20,843          1      20,843.0      20,843.0    20,843       20,843           0.0  pthread_cond_broadcast
      0.0           17,399          2       8,699.5       8,699.5     6,498       10,901       3,113.4  socket                
      0.0            9,435          1       9,435.0       9,435.0     9,435        9,435           0.0  connect               
      0.0            4,615          2       2,307.5       2,307.5     2,225        2,390         116.7  fwrite                
      0.0            1,355          1       1,355.0       1,355.0     1,355        1,355           0.0  bind                  
      0.0            1,041          1       1,041.0       1,041.0     1,041        1,041           0.0  listen                
      0.0            1,013          1       1,013.0       1,013.0     1,013        1,013           0.0  fcntl                 

[5/8] Executing 'cuda_api_sum' stats report

 Time (%)  Total Time (ns)  Num Calls    Avg (ns)       Med (ns)      Min (ns)     Max (ns)    StdDev (ns)                Name             
 --------  ---------------  ---------  -------------  -------------  -----------  -----------  ------------  ------------------------------
     57.9      109,318,731          1  109,318,731.0  109,318,731.0  109,318,731  109,318,731           0.0  cudaDeviceReset               
     23.9       45,120,403          1   45,120,403.0   45,120,403.0   45,120,403   45,120,403           0.0  cudaDeviceSynchronize         
     11.1       20,954,707          4    5,238,676.8       48,532.0       30,822   20,826,821  10,392,104.9  cudaMallocManaged             
      7.0       13,198,670          4    3,299,667.5    3,326,593.0    1,784,112    4,761,372   1,216,818.2  cudaFree                      
      0.1          135,698          2       67,849.0       67,849.0        6,503      129,195      86,756.3  cudaLaunchKernel              
      0.0           83,007          1       83,007.0       83,007.0       83,007       83,007           0.0  cuLibraryLoadData             
      0.0            9,741          1        9,741.0        9,741.0        9,741        9,741           0.0  cuCtxSynchronize              
      0.0            1,397          1        1,397.0        1,397.0        1,397        1,397           0.0  cuModuleGetLoadingMode        
      0.0            1,046          1        1,046.0        1,046.0        1,046        1,046           0.0  cudaGetDeviceProperties_v12000
      0.0              941          2          470.5          470.5          188          753         399.5  cuKernelGetName               
      0.0              569          1          569.0          569.0          569          569           0.0  cuLibraryGetKernel            

[6/8] Executing 'cuda_gpu_kern_sum' stats report

 Time (%)  Total Time (ns)  Instances    Avg (ns)      Med (ns)    Min (ns)   Max (ns)   StdDev (ns)                         Name                       
 --------  ---------------  ---------  ------------  ------------  --------  ----------  ------------  -------------------------------------------------
    100.0       45,105,009          2  22,552,504.5  22,552,504.5   414,326  44,690,683  31,308,112.3  sumMatrixGPU(float *, float *, float *, int, int)

[7/8] Executing 'cuda_gpu_mem_time_sum' stats report

 Time (%)  Total Time (ns)  Count  Avg (ns)  Med (ns)  Min (ns)  Max (ns)  StdDev (ns)               Operation              
 --------  ---------------  -----  --------  --------  --------  --------  -----------  ------------------------------------
     76.7       19,045,151  3,344   5,695.3   3,231.0     2,462    75,806     10,595.5  [CUDA memcpy Unified Host-to-Device]
     23.3        5,799,140    384  15,101.9   4,287.0     1,950    81,310     22,811.4  [CUDA memcpy Unified Device-to-Host]

[8/8] Executing 'cuda_gpu_mem_size_sum' stats report

 Total (MB)  Count  Avg (MB)  Med (MB)  Min (MB)  Max (MB)  StdDev (MB)               Operation              
 ----------  -----  --------  --------  --------  --------  -----------  ------------------------------------
    134.218  3,344     0.040     0.008     0.004     0.897        0.130  [CUDA memcpy Unified Host-to-Device]
     67.109    384     0.175     0.033     0.004     1.044        0.301  [CUDA memcpy Unified Device-to-Host]

Generated:
	/content/report2.nsys-rep
	/content/report2.sqlite
```

## RESULT:
Thus, the program has been executed using Unified Memory. It is observed that removing the memset() function has given less execution time, improving GPU performance.
- With memset(): GPU execution time = 0.110858 seconds.
- Without memset(): GPU execution time = 0.045135 seconds.
