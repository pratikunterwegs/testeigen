#include <iostream>
#include <unsupported/Eigen/CXX11/Tensor>

int main() {
  using namespace Eigen;

  const int I = 1;
  const int J = 2;
  const int K = 3;
  const int L = 2;

  // example rank-3 and rank-2 tensor multiplication
  Tensor<float, 3> A(I, J, K);
  Tensor<float, 2> B(K, L);

  A.setConstant(1.f);
  B.setConstant(2.f);

  // contract A along dim 2 (dim 3 in 1-indexing)
  // contact B along dim 0 (dim 1 in 1-indexing)
  Eigen::array<Eigen::IndexPair<int>, 1> contract_dims = {
      Eigen::IndexPair<int>(2, 0)};

  Tensor<float, 3> C = A.contract(B, contract_dims);

  std::cout << "Result dimensions: " << C.dimension(0) << ", " << C.dimension(1)
            << ", " << C.dimension(2) << std::endl;
  std::cout << C << "\n";
}
