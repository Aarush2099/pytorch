#pragma once

#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include <c10/macros/Export.h>
#include <torch/csrc/distributed/rdma/VerbsAbi.h>

namespace torch::distributed::rdma {

class TORCH_API RdmaError : public std::runtime_error {
 public:
  RdmaError(int errnum, const std::string& message)
      : std::runtime_error(message), errnum_(errnum) {}

  int errnum() const {
    return errnum_;
  }

 private:
  int errnum_;
};

TORCH_API bool isAvailable();
TORCH_API std::string unavailableReason();
TORCH_API bool hasDmabuf();

} // namespace torch::distributed::rdma
