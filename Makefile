CXX := clang++
MCPU ?= apple-m4
CXXFLAGS := -std=c++20 -O3 -DNDEBUG -mcpu=$(MCPU) -flto -fno-math-errno -ffp-contract=fast -DACCELERATE_NEW_LAPACK -Wall -Wextra -Isrc
LDFLAGS := -framework Accelerate -flto -lpthread

TARGET := Local-Quen4-35B-Apple-M4-Engine
SRCS := src/main.cpp src/gguf.cpp src/m4_pool.cpp src/quant_m4.cpp src/tokenizer.cpp src/model_qwen4exp.cpp src/server.cpp
OBJS := $(patsubst src/%.cpp,build/%.o,$(SRCS))

all: $(TARGET)

build/%.o: src/%.cpp src/*.hpp
	@mkdir -p build
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(TARGET): $(OBJS)
	@rm -f $(TARGET)
	$(CXX) $(CXXFLAGS) $(OBJS) -o $(TARGET) $(LDFLAGS)

clean:
	rm -rf build $(TARGET)

.PHONY: all clean
