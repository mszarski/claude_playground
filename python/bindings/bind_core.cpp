// Python bindings for zero-copy borrowed DLPack v1.0 tensor views (`DeviceTensorView` and
// `Samples.__dlpack__` / `__dlpack_device__`).
//
// Sources and status:
// - DMLC DLPack v1.0 Python specification (`__dlpack__`, `__dlpack_device__`, `"dltensor"` ->
//   `"used_dltensor"` single-consumption PyCapsule lifecycle, Apache-2.0): `confirmed`.
// - `py_keepalive` GIL-safe owner retention and the `DeviceTensorView` Python bindings are our
//   design (`ours`). A related idea (borrowed `DLTensor` views) is in `NVIDIA/cuRF` v0.1.0
//   (Apache-2.0), read at README / architecture-document level only (docs/OPEN_SOURCE.md 3.15).
#include <pybind11/complex.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <complex>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "sonar/core/dlpack_abi.hpp"
#include "sonar/core/record.hpp"

namespace py = pybind11;

namespace sonar {

std::shared_ptr<void> py_keepalive(py::object owner) {
  auto* holder = new py::object(std::move(owner));
  return std::shared_ptr<void>(holder, [](void* p) {
    auto* obj = static_cast<py::object*>(p);
    if (Py_IsInitialized() != 0) {
      py::gil_scoped_acquire gil;
      delete obj;
    }
  });
}

namespace {

void dlpack_capsule_destructor(PyObject* cap) {
  PyObject *err_type = nullptr, *err_value = nullptr, *err_tb = nullptr;
  PyErr_Fetch(&err_type, &err_value, &err_tb);
  if (PyCapsule_IsValid(cap, kDlpackCapsuleName) != 0) {
    auto* m = static_cast<DLManagedTensor*>(PyCapsule_GetPointer(cap, kDlpackCapsuleName));
    if (m != nullptr && m->deleter != nullptr) {
      m->deleter(m);
    }
  }
  PyErr_Restore(err_type, err_value, err_tb);
}

[[noreturn]] void raise_buffer_error(const char* msg) {
  PyErr_SetString(PyExc_BufferError, msg);
  throw py::error_already_set();
}

py::object make_dlpack_capsule(const DeviceTensorView& view, py::object self_owner,
                               const py::object& stream, const py::object& max_version,
                               const py::object& dl_device, const py::object& copy) {
  (void)max_version;
  if (!copy.is_none() && copy.cast<bool>()) {
    raise_buffer_error("Zero-copy DLPack view does not copy; pass copy=False or None");
  }
  if (!dl_device.is_none()) {
    const auto req = dl_device.cast<std::pair<int, int>>();
    if (req != view.dlpack_device()) {
      raise_buffer_error("Unsupported dl_device requested for zero-copy DLPack view");
    }
  }
  if (!stream.is_none()) {
    if (view.device.device_type == kDLCPU) {
      raise_buffer_error("CPU DLPack view only supports stream=None");
    }
    const auto s_val = stream.cast<std::int64_t>();
    if (view.device.device_type == kDLCUDA && s_val == 0) {
      raise_buffer_error("stream=0 is disallowed by the CUDA DLPack specification");
    }
  }
  DLManagedTensor* managed = view.to_dlpack(py_keepalive(std::move(self_owner)));
  PyObject* cap = PyCapsule_New(managed, kDlpackCapsuleName, &dlpack_capsule_destructor);
  if (cap == nullptr) {
    managed->deleter(managed);
    throw py::error_already_set();
  }
  return py::reinterpret_steal<py::object>(cap);
}

DLDataType numpy_to_dlpack_dtype(const py::dtype& dt) {
  const char kind = dt.kind();
  const auto itemsize = static_cast<std::uint8_t>(dt.itemsize());
  const auto bits = static_cast<std::uint8_t>(itemsize * 8U);
  if (kind == 'f' && (bits == 16 || bits == 32 || bits == 64)) {
    return DLDataType{static_cast<std::uint8_t>(kDLFloat), bits, 1};
  }
  if (kind == 'c' && (bits == 64 || bits == 128)) {
    return DLDataType{static_cast<std::uint8_t>(kDLComplex), bits, 1};
  }
  if (kind == 'i' && (bits == 8 || bits == 16 || bits == 32 || bits == 64)) {
    return DLDataType{static_cast<std::uint8_t>(kDLInt), bits, 1};
  }
  if (kind == 'u' && (bits == 8 || bits == 16 || bits == 32 || bits == 64)) {
    return DLDataType{static_cast<std::uint8_t>(kDLUInt), bits, 1};
  }
  if (kind == 'b' && bits == 8) {
    return DLDataType{static_cast<std::uint8_t>(kDLBool), 8, 1};
  }
  throw std::invalid_argument("DeviceTensorView: unsupported NumPy dtype for DLPack");
}

DeviceTensorView view_from_numpy(py::array arr) {
  const DLDataType dt = numpy_to_dlpack_dtype(arr.dtype());
  const py::ssize_t itemsize = arr.itemsize();
  bool aligned_strides = itemsize > 0;
  for (py::ssize_t i = 0; i < arr.ndim(); ++i) {
    if (arr.strides(i) % itemsize != 0) {
      aligned_strides = false;
      break;
    }
  }
  if (!aligned_strides) {
    arr = py::array::ensure(arr, py::array::c_style);
    if (!arr) throw std::invalid_argument("DeviceTensorView: array is not element-stride aligned");
  }
  std::vector<std::int64_t> shape(static_cast<std::size_t>(arr.ndim()));
  std::vector<std::int64_t> strides(static_cast<std::size_t>(arr.ndim()));
  for (py::ssize_t i = 0; i < arr.ndim(); ++i) {
    shape[static_cast<std::size_t>(i)] = static_cast<std::int64_t>(arr.shape(i));
    strides[static_cast<std::size_t>(i)] = static_cast<std::int64_t>(arr.strides(i) / itemsize);
  }
  void* ptr = arr.size() == 0 ? nullptr : const_cast<void*>(arr.data());
  return DeviceTensorView(ptr, DLDevice{kDLCPU, 0}, dt, std::move(shape), std::move(strides),
                          py_keepalive(std::move(arr)));
}

}  // namespace

}  // namespace sonar

void bind_core(py::module_& m) {
  using namespace sonar;  // NOLINT(google-build-using-namespace)

  py::class_<DeviceTensorView>(
      m, "DeviceTensorView",
      "Zero-copy borrowed DLPack tensor view on CPU, CUDA, or Metal memory.")
      .def(py::init(&view_from_numpy), py::arg("array"))
      .def_property_readonly("shape", [](const DeviceTensorView& v) {
        py::tuple out(v.shape.size());
        for (std::size_t i = 0; i < v.shape.size(); ++i) out[i] = v.shape[i];
        return out;
      })
      .def_property_readonly("strides", [](const DeviceTensorView& v) {
        py::tuple out(v.strides.size());
        for (std::size_t i = 0; i < v.strides.size(); ++i) out[i] = v.strides[i];
        return out;
      })
      .def_property_readonly("dtype", &DeviceTensorView::dtype_str)
      .def_property_readonly("device_type", &DeviceTensorView::device_type)
      .def_property_readonly("device_id", &DeviceTensorView::device_id)
      .def_property_readonly("nbytes", &DeviceTensorView::nbytes)
      .def("data_ptr", &DeviceTensorView::data_ptr)
      .def(
          "__dlpack__",
          [](py::object self, const py::object& stream, const py::object& max_version,
             const py::object& dl_device, const py::object& copy) {
            const auto& v = self.cast<const DeviceTensorView&>();
            return make_dlpack_capsule(v, std::move(self), stream, max_version, dl_device, copy);
          },
          py::arg("stream") = py::none(), py::kw_only(), py::arg("max_version") = py::none(),
          py::arg("dl_device") = py::none(), py::arg("copy") = py::none())
      .def("__dlpack_device__", [](const DeviceTensorView& v) {
        return py::make_tuple(v.device_type(), v.device_id());
      });

  auto samples_cls = py::reinterpret_borrow<py::class_<Samples>>(m.attr("Samples"));
  samples_cls
      .def("data_ptr",
           [](const Samples& s) {
             return s.data.empty() ? std::uintptr_t{0} : reinterpret_cast<std::uintptr_t>(s.data.data());
           })
      .def("__getitem__",
           [](const Samples& s, std::pair<std::int64_t, std::int64_t> idx) -> py::object {
             const std::int64_t c = idx.first < 0 ? idx.first + s.n_channels : idx.first;
             const std::int64_t n = idx.second < 0 ? idx.second + s.n_samples : idx.second;
             if (c < 0 || c >= s.n_channels || n < 0 || n >= s.n_samples ||
                 s.data.size() != s.expected_size()) {
               throw py::index_error("Samples index out of range");
             }
             const auto off = static_cast<std::size_t>(c * s.n_samples + n);
             if (s.is_complex()) {
               return py::cast(std::complex<float>(s.data[2 * off], s.data[2 * off + 1]));
             }
             return py::cast(s.data[off]);
           })
      .def("__setitem__",
           [](Samples& s, std::pair<std::int64_t, std::int64_t> idx, const py::object& val) {
             const std::int64_t c = idx.first < 0 ? idx.first + s.n_channels : idx.first;
             const std::int64_t n = idx.second < 0 ? idx.second + s.n_samples : idx.second;
             if (c < 0 || c >= s.n_channels || n < 0 || n >= s.n_samples ||
                 s.data.size() != s.expected_size()) {
               throw py::index_error("Samples index out of range");
             }
             const auto off = static_cast<std::size_t>(c * s.n_samples + n);
             if (s.is_complex()) {
               const auto z = val.cast<std::complex<float>>();
               s.data[2 * off] = z.real();
               s.data[2 * off + 1] = z.imag();
             } else {
               s.data[off] = val.cast<float>();
             }
           })
      .def(
          "__dlpack__",
          [](py::object self, const py::object& stream, const py::object& max_version,
             const py::object& dl_device, const py::object& copy) {
            auto& s = self.cast<Samples&>();
            const DeviceTensorView view = samples_dlpack_view(s);
            return make_dlpack_capsule(view, std::move(self), stream, max_version, dl_device, copy);
          },
          py::arg("stream") = py::none(), py::kw_only(), py::arg("max_version") = py::none(),
          py::arg("dl_device") = py::none(), py::arg("copy") = py::none())
      .def("__dlpack_device__", [](const Samples&) {
        return py::make_tuple(static_cast<int>(kDLCPU), 0);
      });
  m.attr("SampleBuffer") = samples_cls;
}
