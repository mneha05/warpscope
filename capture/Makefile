# Build the Warpscope NVBit tool.
#   make NVBIT_PATH=/path/to/nvbit_release/core
#
# Build *your* application with -lineinfo so the source view can map SASS
# back to CUDA lines:   nvcc -lineinfo -O3 my_app.cu -o my_app

NVBIT_PATH ?= ../third_party/nvbit_release/core
CUDA_HOME ?= /usr/local/cuda
NVCC := $(CUDA_HOME)/bin/nvcc
ARCH ?= all

INCLUDES := -I$(NVBIT_PATH) -I$(CUDA_HOME)/include
LIBS := -L$(NVBIT_PATH) -lnvbit -L$(CUDA_HOME)/lib64 -lcuda -lcudart_static -lpthread -ldl

NVCC_HOST := -std=c++17 -Xcompiler -Wall -Xcompiler -fPIC -arch=$(ARCH) -O3
# Injected functions must not be inlined or optimized across calls (see NVBit docs).
NVCC_INJECT := -std=c++17 -Xcompiler -fPIC -arch=$(ARCH) -maxrregcount=24 -Xptxas -astoolspatch --keep-device-functions

TOOL := warpscope_nvbit.so

all: $(TOOL)

tool.o: tool.cu common.h
	$(NVCC) $(NVCC_HOST) $(INCLUDES) -dc -c $< -o $@

inject.o: inject.cu common.h
	$(NVCC) $(NVCC_INJECT) $(INCLUDES) -dc -c $< -o $@

$(TOOL): tool.o inject.o
	$(NVCC) -arch=$(ARCH) -O3 $^ $(LIBS) -shared -o $@

clean:
	rm -f *.o $(TOOL)

.PHONY: all clean
