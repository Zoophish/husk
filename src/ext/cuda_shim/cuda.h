/* What the OptiX host headers take from the CUDA toolkit's cuda.h, so
   the extension builds without the toolkit like the backend does. */
#pragma once

typedef struct CUctx_st* CUcontext;
typedef struct CUstream_st* CUstream;
typedef unsigned long long CUdeviceptr;
