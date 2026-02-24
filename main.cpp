/* This example is to show how to implement contacts across multiple settings
as a rank 3 Tensor (3D array), scale each setting by a scalar factor, sum
scaled contacts to get total contacts, and finally multiplying by a vector
of infectious individuals to get (some part of) the force of infection
*/
#include <iostream>
#include <unsupported/Eigen/CXX11/Tensor>

int main() {
  using namespace Eigen;

  const int I = 2;
  const int J = 2;
  const int K = 3;
  const int L = 2;

  // example rank-3 and rank-2 tensor multiplication
  Tensor<float, 3> A(I, J, K);
  Tensor<float, 2> B(J, 1);  // essentially a col vector, matrix with dims Jx1

  A.setConstant(1.f);
  B.setConstant(2.f);

  /* Scaling a Tensor index of size K by element i of vector of size K*/
  // multiply each layer (dim 2/3) of A by a constant float from
  // a rank-1 tensor/vector
  Tensor<float, 1> D(K);  // must have same length as layers K
  D.setConstant(4.f);

  Tensor<float, 3> Aprime = A;
  for (size_t i = 0; i < K; i++) {
    Aprime.chip(i, 2) *= Aprime.chip(i, 2).constant(D(i));
  }
  std::cout << "Aprime scaled = " << Aprime << "\n";

  /* Reduce a Tensor along a dimension to get summed contacts across settings */
  Eigen::Tensor<float, 2> Aprimesum = Aprime.sum(Eigen::array<int, 1>({2}));
  std::cout << "Aprime summed = " << Aprimesum << "\n";
  std::cout << "Result dimensions: " << Aprimesum.dimension(0) << ", "
            << Aprimesum.dimension(1) << "\n";

  /* Contract the summed contacts over the number of infectious */
  // contract A along dim 2 (dim 3 in 1-indexing)
  // contact B along dim 0 (dim 1 in 1-indexing)
  Eigen::array<Eigen::IndexPair<int>, 1> contract_dims = {
      Eigen::IndexPair<int>(1, 0)};
  Tensor<float, 2> C = Aprimesum.contract(B, contract_dims);

  std::cout << "Result dimensions: " << C.dimension(0) << ", " << C.dimension(1)
            << ", " << C.dimension(2) << std::endl;
  std::cout << C << "\n";
}
