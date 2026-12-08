#include <torch/csrc/distributed/rdma/rdma.h>

#include <torch/csrc/distributed/rdma/Verbs.h>
#include <torch/csrc/utils/pybind.h>

namespace torch::distributed::rdma {

namespace {

py::handle rdmaErrorType;

PyObject* rdma_init(PyObject* /*_unused*/, PyObject* /*noargs*/) {
  static bool initialized = false;
  if (initialized) {
    Py_RETURN_TRUE;
  }
  initialized = true;
  auto torch_C = py::module::import("torch._C");
  auto m = torch_C.def_submodule("_distributed_rdma", "RDMA verbs bindings");

  rdmaErrorType = PyErr_NewException(
      "torch._C._distributed_rdma.RdmaError", PyExc_OSError, nullptr);
  m.attr("RdmaError") = rdmaErrorType;
  py::register_exception_translator([](std::exception_ptr p) {
    try {
      if (p) {
        std::rethrow_exception(p);
      }
    } catch (const RdmaError& e) {
      py::object args = py::make_tuple(e.errnum(), e.what());
      PyErr_SetObject(rdmaErrorType.ptr(), args.ptr());
    }
  });

  m.def("is_available", &isAvailable)
      .def("unavailable_reason", &unavailableReason)
      .def("has_dmabuf", &hasDmabuf);

  Py_RETURN_TRUE;
}

// NOLINTNEXTLINE(*c-arrays*)
PyMethodDef methods[] = {
    {"_rdma_init", rdma_init, METH_NOARGS, nullptr},
    {nullptr, nullptr, 0, nullptr}};

} // namespace

PyMethodDef* python_functions() {
  return methods;
}

} // namespace torch::distributed::rdma
