#pragma once

// Helpers shared by the binding source files. The module is split across
// bindings.cpp, bindings_forward.cpp and bindings_compressible.cpp only so the
// three compile in parallel; bindings.cpp calls the register functions in the
// original order, because later definitions use types registered earlier.

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/numpy.h>
#include <array>
#include "ForwardModel.hpp"

namespace py = pybind11;

inline void requirePreparedMesh(const Mesh &mesh) {
    if (mesh.nCells() <= 0 || !mesh.wallDistanceValid())
        throw py::value_error("compute_wall_distance() is required before constructing a solver");
}

// Helper: extract scalar field as numpy array (n_cells,)
inline py::array_t<double> scalarToNumpy(const ScalarField &f) {
    int n = f.size();
    py::array_t<double> arr(n);
    auto r = arr.mutable_unchecked<1>();
    for (int i = 0; i < n; ++i)
        r(i) = f[i];
    return arr;
}

// Helper: extract vector field as numpy array (n_cells, 3)
inline py::array_t<double> vectorToNumpy(const VectorField &f) {
    int n = f.size();
    py::array_t<double> arr({n, 3});
    auto r = arr.mutable_unchecked<2>();
    for (int i = 0; i < n; ++i) {
        r(i, 0) = f[i].x;
        r(i, 1) = f[i].y;
        r(i, 2) = f[i].z;
    }
    return arr;
}

// Every exported array owns its storage; callbacks cannot retain solver views.
inline py::array_t<double> vectorValues(const std::vector<Vec3> &values) {
    py::array_t<double> result({static_cast<py::ssize_t>(values.size()), py::ssize_t(3)});
    auto a = result.mutable_unchecked<2>();
    for (size_t i = 0; i < values.size(); ++i) {
        a(i, 0) = values[i].x;
        a(i, 1) = values[i].y;
        a(i, 2) = values[i].z;
    }
    return result;
}
inline py::array_t<double> scalarValues(const std::vector<double> &values) {
    py::array_t<double> result(values.size());
    std::copy(values.begin(), values.end(), result.mutable_data());
    return result;
}
template <class T> inline std::vector<T> boundaryValues(const Field<T> &field) {
    std::vector<T> values(field.nBnd());
    for (int i = 0; i < field.nBnd(); ++i)
        values[i] = field.bnd(i);
    return values;
}
using ScalarMember = ScalarField FlowFields::*;
inline const std::array<std::pair<const char *, ScalarMember>, 8> flowScalars{
    {{"p", &FlowFields::p},
     {"k", &FlowFields::k},
     {"omega", &FlowFields::omega},
     {"nuT", &FlowFields::nuT},
     {"F1", &FlowFields::F1},
     {"F2", &FlowFields::F2},
     {"Pk", &FlowFields::Pk},
     {"CDkw", &FlowFields::CDkw}}};
inline py::dict completeFields(const FlowFields &fields) {
    py::dict result, boundary;
    result["U"] = vectorToNumpy(fields.U);
    boundary["U"] = vectorValues(boundaryValues(fields.U));
    for (const auto &[name, member] : flowScalars) {
        result[name] = scalarToNumpy(fields.*member);
        boundary[name] = scalarValues(boundaryValues(fields.*member));
    }
    result["boundary"] = boundary;
    result["turb_established"] = fields.turbEstablished;
    return result;
}

void registerForwardBindings(py::module_ &m);
void registerCompressibleBindings(py::module_ &m);
