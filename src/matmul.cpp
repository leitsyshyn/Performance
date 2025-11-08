#include <vector>
#include <random>
#include <chrono>
#include <cstdio>
#include <cstdlib>

static void matmul_kernel(const float* __restrict A,
                          const float* __restrict B,
                          float* __restrict C,
                          int N)
{
  for (int i = 0; i < N; ++i)
    for (int k = 0; k < N; ++k) {
      float aik = A[i*N + k];
      for (int j = 0; j < N; ++j)
        C[i*N + j] += aik * B[k*N + j];
    }
}

int main(int argc, char** argv) {
  int N     = (argc > 1) ? std::atoi(argv[1]) : 1024;
  int iters = (argc > 2) ? std::atoi(argv[2]) : 6;

  std::vector<float> A(N*N), B(N*N), C(N*N, 0.0f);
  std::mt19937 rng(42);
  std::uniform_real_distribution<float> dist(0.f,1.f);
  for (auto& x: A) x = dist(rng);
  for (auto& x: B) x = dist(rng);

  auto t0 = std::chrono::high_resolution_clock::now();
  for (int it=0; it<iters; ++it) matmul_kernel(A.data(), B.data(), C.data(), N);
  auto t1 = std::chrono::high_resolution_clock::now();

  double ms = std::chrono::duration<double,std::milli>(t1-t0).count();
  double sum = 0; for (int i=0;i<N;i+=N) sum += C[i*N];
  std::printf("ms=%.2f sum=%.3f N=%d iters=%d\n", ms, sum, N, iters);
}
