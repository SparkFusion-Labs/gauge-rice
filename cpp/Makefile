# Portable Makefile for Gauge-RICE C++/CUDA library & QUDA-integrated drivers.
# Override via environment variables:
#   QUDA_SRC_DIR   (default: ../third_party/quda)
#   QUDA_BUILD_DIR (default: $(QUDA_SRC_DIR)/build)
#   CUDA_HOME      (default: /usr/local/cuda)
#   CUDA_ARCH      (default: sm_121)

CUDA_HOME      ?= /usr/local/cuda
NVCC           ?= $(CUDA_HOME)/bin/nvcc
CXX            ?= c++
CUDA_ARCH      ?= sm_121
CUDA_ARCH_NUM  := $(patsubst sm_%,%,$(CUDA_ARCH))
CUDA_CODE_ARCH ?= $(CUDA_ARCH_NUM)a

UNAME_M := $(shell uname -m)
ifeq ($(UNAME_M),aarch64)
  CUDA_TARGET_DIR ?= $(CUDA_HOME)/targets/sbsa-linux
else
  CUDA_TARGET_DIR ?= $(CUDA_HOME)/targets/x86_64-linux
endif

CUDA_LIB ?= $(CUDA_TARGET_DIR)/lib
CUDA_INC ?= $(CUDA_TARGET_DIR)/include

QUDA_SRC_DIR   ?= ../third_party/quda
QUDA_BUILD_DIR ?= $(QUDA_SRC_DIR)/build
QUDA_LIB_DIR   ?= $(QUDA_BUILD_DIR)/lib
QUDA_RPATH     := $$ORIGIN/../../third_party/quda/build/lib:$(abspath $(QUDA_LIB_DIR))
EIGEN_INC      ?= $(QUDA_BUILD_DIR)/_deps/eigen-src

QUDA_INC := \
	-I$(QUDA_BUILD_DIR)/include \
	-I$(QUDA_BUILD_DIR)/include/targets/cuda \
	-I$(QUDA_SRC_DIR)/include \
	-isystem $(QUDA_SRC_DIR)/include/externals \
	-isystem $(EIGEN_INC) \
	-isystem $(CUDA_INC)

QUDA_HMC_INC := \
	-I$(QUDA_BUILD_DIR)/tests \
	-I$(QUDA_SRC_DIR)/tests \
	-I$(QUDA_SRC_DIR)/tests/utils \
	-I$(QUDA_SRC_DIR)/tests/host_reference \
	$(QUDA_INC)

BUILD_DIR := build
LIB_OUT   := $(BUILD_DIR)/libgauge_rice.so
CLI_OUT   := $(BUILD_DIR)/gauge_rice_cli
HMC_OUT   := $(BUILD_DIR)/quda_hmc_gauge_rice
B4W_OUT   := $(BUILD_DIR)/bench_4way_quda_mg
E13_OUT   := $(BUILD_DIR)/exp13_hybrid_gr_qudamg
E15_OUT   := $(BUILD_DIR)/exp15_large_lattice_bench
E17_OUT   := $(BUILD_DIR)/exp17_profile_vcycle
E19_OUT   := $(BUILD_DIR)/exp19_eval_32x4
E23_OUT   := $(BUILD_DIR)/exp23_profile_tensor_cores
BPQ_OUT   := $(BUILD_DIR)/bench_pinned_quda_suite

NVCC_FLAGS := -O3 -std=c++17 -gencode arch=compute_$(CUDA_CODE_ARCH),code=sm_$(CUDA_CODE_ARCH) --use_fast_math -Iinclude -Xcompiler -fPIC
CXX_FLAGS  := -O3 -std=c++20 -Iinclude -I$(CUDA_INC)

OBJS := \
	$(BUILD_DIR)/mg_zerosync_v2_sm121.o \
	$(BUILD_DIR)/mg_v3_quda_opt_sm121.o \
	$(BUILD_DIR)/uformer_fast_cuda.o \
	$(BUILD_DIR)/uformer_cublas.o \
	$(BUILD_DIR)/preconditioner.o

all: $(LIB_OUT) $(CLI_OUT) $(E17_OUT) $(E19_OUT) $(E23_OUT)

quda-apps: $(BPQ_OUT) $(B4W_OUT) $(E13_OUT) $(E15_OUT)
# Note: $(HMC_OUT) links QUDA's host_reference/test helpers (-lquda_test) and requires
# building pinned QUDA with -DQUDA_BUILD_ALL_TESTS=ON.

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/%.o: src/%.cu | $(BUILD_DIR)
	$(NVCC) $(NVCC_FLAGS) -c $< -o $@

$(LIB_OUT): $(OBJS)
	$(NVCC) -shared -arch=$(CUDA_ARCH) -o $@ $(OBJS) -L$(CUDA_LIB) -lcublas -lcudart -Xlinker -rpath,$(CUDA_LIB)

$(CLI_OUT): apps/gauge_rice_cli.cpp $(LIB_OUT)
	$(CXX) $(CXX_FLAGS) $< -o $@ -L$(BUILD_DIR) -L$(CUDA_LIB) -lgauge_rice -lcudart -lcublas \
		-Wl,-rpath,'$$ORIGIN':$(CUDA_LIB)

$(E17_OUT): apps/exp17_profile_vcycle.cpp $(LIB_OUT)
	$(CXX) $(CXX_FLAGS) $< -o $@ -L$(BUILD_DIR) -L$(CUDA_LIB) -lgauge_rice -lcudart -lcublas \
		-Wl,-rpath,'$$ORIGIN':$(CUDA_LIB)

$(E19_OUT): apps/exp19_eval_32x4.cpp $(LIB_OUT)
	$(CXX) $(CXX_FLAGS) $< -o $@ -L$(BUILD_DIR) -L$(CUDA_LIB) -lgauge_rice -lcudart -lcublas \
		-Wl,-rpath,'$$ORIGIN':$(CUDA_LIB)

$(E23_OUT): apps/exp23_profile_tensor_cores.cpp $(LIB_OUT)
	$(CXX) $(CXX_FLAGS) $< -o $@ -L$(BUILD_DIR) -L$(CUDA_LIB) -lgauge_rice -lcudart -lcublas \
		-Wl,-rpath,'$$ORIGIN':$(CUDA_LIB)

$(BPQ_OUT): apps/bench_pinned_quda_suite.cpp $(LIB_OUT)
	$(CXX) -O3 -std=c++20 -DQUDA_PRECISION=14 -DQUDA_RECONSTRUCT=7 -Iinclude $(QUDA_INC) $< -o $@ \
		-L$(BUILD_DIR) -L$(QUDA_LIB_DIR) -L$(CUDA_LIB) \
		-lgauge_rice -lquda -lcudart -lcublas \
		-Wl,-rpath,'$$ORIGIN':$(QUDA_RPATH):$(CUDA_LIB)

$(B4W_OUT): apps/bench_4way_quda_mg.cpp $(LIB_OUT)
	$(CXX) -O3 -std=c++20 -Iinclude $(QUDA_INC) $< -o $@ \
		-L$(BUILD_DIR) -L$(QUDA_LIB_DIR) -L$(CUDA_LIB) \
		-lgauge_rice -lquda -lcudart -lcublas \
		-Wl,-rpath,'$$ORIGIN':$(QUDA_RPATH):$(CUDA_LIB)

$(E13_OUT): apps/exp13_hybrid_gr_qudamg.cpp $(LIB_OUT)
	$(CXX) -O3 -std=c++20 -DQUDA_PRECISION=14 -DQUDA_RECONSTRUCT=7 -Iinclude $(QUDA_INC) $< -o $@ \
		-L$(BUILD_DIR) -L$(QUDA_LIB_DIR) -L$(CUDA_LIB) \
		-lgauge_rice -lquda -lcudart -lcublas \
		-Wl,-rpath,'$$ORIGIN':$(QUDA_RPATH):$(CUDA_LIB)

$(E15_OUT): apps/exp15_large_lattice_bench.cpp $(LIB_OUT)
	$(CXX) -O3 -std=c++20 -DQUDA_PRECISION=14 -DQUDA_RECONSTRUCT=7 -Iinclude $(QUDA_INC) $< -o $@ \
		-L$(BUILD_DIR) -L$(QUDA_LIB_DIR) -L$(CUDA_LIB) \
		-lgauge_rice -lquda -lcudart -lcublas \
		-Wl,-rpath,'$$ORIGIN':$(QUDA_RPATH):$(CUDA_LIB)

$(HMC_OUT): apps/quda_hmc_gauge_rice.cpp $(LIB_OUT)
	$(CXX) -O3 -std=c++20 -fopenmp \
		-DBUILD_MILC_INTERFACE -DBUILD_QDP_INTERFACE -DQUDA_PRECISION=14 -DQUDA_RECONSTRUCT=7 \
		-Iinclude $(QUDA_HMC_INC) $< -o $@ \
		-L$(BUILD_DIR) -L$(QUDA_LIB_DIR) -L$(QUDA_BUILD_DIR)/tests -L$(CUDA_LIB) \
		-lgauge_rice -lquda_test -lquda -lcrypto -lcudart -lcublas -lcufft -ldl \
		-Wl,-rpath,'$$ORIGIN':$(QUDA_LIB_DIR):$(QUDA_BUILD_DIR)/tests:$(CUDA_LIB)

clean:
	rm -rf $(BUILD_DIR)

.PHONY: all quda-apps clean
