CXX := clang++
CXXFLAGS := -std=c++17 -O3 -ffast-math -march=native
INCLUDES := -I/opt/homebrew/include -I/opt/homebrew/opt/libomp/include
LDFLAGS := -L/opt/homebrew/lib -L/opt/homebrew/opt/libomp/lib
LIBS := -lfaiss -lomp

all: hnsw_compare

hnsw_compare: hnsw_compare.cpp
	$(CXX) $(CXXFLAGS) $(INCLUDES) $< $(LDFLAGS) $(LIBS) -o $@

clean:
	rm -f hnsw_compare
