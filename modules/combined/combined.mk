# Opt in only for the Mariner CUDA build. Ordinary MOOSE CPU builds need no CUDA toolchain.
ifeq ($(MARINER_CUDA),1)
mariner_cuda_dir := $(APPLICATION_DIR)/contrib/mariner_cuda
mariner_cuda_so := $(mariner_cuda_dir)/libmarinerfe-$(METHOD).so
mariner_cuda_header := $(APPLICATION_DIR)/include/utils/MarinerFE.h
MARINER_NVCC ?= nvcc
MARINER_CUDA_ARCH ?= 120
ADDITIONAL_CPPFLAGS += -DMOOSE_MARINER_CUDA
ADDITIONAL_DEPEND_LIBS += $(mariner_cuda_so)
ADDITIONAL_LIBS += -L$(mariner_cuda_dir) -lmarinerfe-$(METHOD) -Wl,-rpath,$(mariner_cuda_dir)

$(mariner_cuda_so): $(mariner_cuda_dir)/MarinerFE.cu $(mariner_cuda_header) $(APPLICATION_DIR)/combined.mk
	$(MARINER_NVCC) -std=c++17 -O3 --fmad=false -arch=sm_$(MARINER_CUDA_ARCH) --shared -Xcompiler=-fPIC \
	  -Xlinker=--soname=$(notdir $@) \
	  -I$(dir $(mariner_cuda_header)) -o $@ $<
endif
