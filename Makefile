# Makefile for using onnxruntime with CPU and GPU

# Compiler
CXX = g++

# Paths
CPU_INCLUDE_PATH = /usr/local/onnxruntime/include
GPU_INCLUDE_PATH = /usr/local/onnxruntime-gpu/include
CPU_LIB_PATH = /usr/local/onnxruntime/lib
GPU_LIB_PATH = /usr/local/onnxruntime-gpu/lib

# Compiler flags
# -MMD -MP: 依存関係ファイル (.d) を生成して、ヘッダーの変更時に再コンパイルさせる
CXXFLAGS = -O3 -Wall -std=c++17 -MMD -MP

# Source files
SRCS = main.cpp reconstruction.cpp deepXTBVD.cpp interp.cpp utils.cpp

# Object files (placed in ./obj/)
OBJS = $(patsubst %.cpp, obj/%.o, $(SRCS))

# Executable names
EXEC = main.out
DEBUG_EXEC = dbg.out

# Default target
all: cpu

# CPU target
cpu: CXXFLAGS += -I$(CPU_INCLUDE_PATH) -DCPU_ONLY
cpu: LDFLAGS = -L$(CPU_LIB_PATH) -lonnxruntime
cpu: $(EXEC)

# GPU target
gpu: CXXFLAGS += -I$(GPU_INCLUDE_PATH)
gpu: LDFLAGS = -L$(GPU_LIB_PATH) -lonnxruntime -lonnxruntime_providers_cuda
#  -lcudart -lcublas -lcuda -lcublasLt
gpu: $(EXEC)

# Debug target
debug: CXXFLAGS += -I$(CPU_INCLUDE_PATH) -DCPU_ONLY -g -O0
debug: LDFLAGS = -L$(CPU_LIB_PATH) -lonnxruntime
debug: $(DEBUG_EXEC)

# Build the executable
$(EXEC): $(OBJS)
	$(CXX) $(OBJS) -o $(EXEC) $(LDFLAGS)

# Build the debug executable
$(DEBUG_EXEC): $(OBJS)
	$(CXX) $(OBJS) -o $(DEBUG_EXEC) $(LDFLAGS)

# Compile source files into object files in ./obj/
obj/%.o: %.cpp
	@mkdir -p obj
	$(CXX) $(CXXFLAGS) -c $< -o $@

# Clean up build files
clean:
	rm -f $(OBJS) $(EXEC) $(DEBUG_EXEC) $(OBJS:.o=.d)

# インクルードされた依存関係ファイル (.d) を読み込む
-include $(OBJS:.o=.d)
