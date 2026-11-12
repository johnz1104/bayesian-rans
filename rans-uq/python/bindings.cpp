#include <stdexcept>
#include <array>
#include "BindingHelpers.hpp"
#include "cfdr/BuildInfo.hpp"
#include "ForwardModel.hpp"
#include "ForwardBatch.hpp"

// Helper: extract cell centers from Mesh as numpy array (n_cells, 3)
static py::array_t<double> meshCellCenters(const Mesh &mesh) {
    int nc = mesh.nCells();
    py::array_t<double> arr({nc, 3});
    auto r = arr.mutable_unchecked<2>();
    for (int i = 0; i < nc; ++i) {
        const Vec3 &c = mesh.cell(i).center;
        r(i, 0) = c.x;
        r(i, 1) = c.y;
        r(i, 2) = c.z;
    }
    return arr;
}

// Helper: extract cell volumes from Mesh as numpy array (n_cells,)
static py::array_t<double> meshCellVolumes(const Mesh &mesh) {
    int nc = mesh.nCells();
    py::array_t<double> arr(nc);
    auto r = arr.mutable_unchecked<1>();
    for (int i = 0; i < nc; ++i)
        r(i) = mesh.cell(i).volume;
    return arr;
}

// Helper: extract node coordinates from Mesh as numpy array (n_nodes, 3)
static py::array_t<double> meshNodeCoords(const Mesh &mesh) {
    int nn = mesh.nNodes();
    py::array_t<double> arr({nn, 3});
    auto r = arr.mutable_unchecked<2>();
    for (int i = 0; i < nn; ++i) {
        const Vec3 &n = mesh.node(i);
        r(i, 0) = n.x;
        r(i, 1) = n.y;
        r(i, 2) = n.z;
    }
    return arr;
}

// Helper: extract face centers from Mesh as numpy array (n_faces, 3)
// Patch introspection helpers for wall-function diagnostics.
// We don't bind the full Patch / Face structs (too much surface area); we
// just expose enough per-wall-face data to compute y+ and Cf in Python.

static std::vector<std::string> meshPatchNames(const Mesh &mesh) {
    std::vector<std::string> out;
    out.reserve(mesh.nPatches());
    for (int pi = 0; pi < mesh.nPatches(); ++pi)
        out.push_back(mesh.patch(pi).name);
    return out;
}

static std::vector<std::string> meshPatchTypes(const Mesh &mesh) {
    std::vector<std::string> out;
    out.reserve(mesh.nPatches());
    for (int pi = 0; pi < mesh.nPatches(); ++pi)
        out.push_back(mesh.patch(pi).type);
    return out;
}

static py::dict meshWallPatchData(const Mesh &mesh, const std::string &name) {
    int patchIdx = -1;
    for (int pi = 0; pi < mesh.nPatches(); ++pi) {
        if (mesh.patch(pi).name == name) {
            patchIdx = pi;
            break;
        }
    }
    if (patchIdx < 0)
        throw std::runtime_error("Mesh::wall_patch_data: unknown patch '" + name + "'");
    const Patch &pat = mesh.patch(patchIdx);
    int nf = static_cast<int>(pat.faces.size());

    py::array_t<int> owner_arr(nf);
    py::array_t<double> delta_arr(nf);
    py::array_t<double> center_arr({nf, 3});
    py::array_t<double> normal_arr({nf, 3});
    py::array_t<double> area_arr(nf);
    auto own = owner_arr.mutable_unchecked<1>();
    auto del = delta_arr.mutable_unchecked<1>();
    auto cen = center_arr.mutable_unchecked<2>();
    auto nor = normal_arr.mutable_unchecked<2>();
    auto are = area_arr.mutable_unchecked<1>();

    for (int k = 0; k < nf; ++k) {
        const Face &face = mesh.face(pat.faces[k]);
        own(k) = face.owner;
        del(k) = face.delta;
        cen(k, 0) = face.center.x;
        cen(k, 1) = face.center.y;
        cen(k, 2) = face.center.z;
        nor(k, 0) = face.normal.x;
        nor(k, 1) = face.normal.y;
        nor(k, 2) = face.normal.z;
        are(k) = face.area;
    }

    py::dict d;
    d["name"] = pat.name;
    d["type"] = pat.type;
    d["n_faces"] = nf;
    d["owner"] = owner_arr;
    d["delta"] = delta_arr;
    d["center"] = center_arr;
    d["normal"] = normal_arr;
    d["area"] = area_arr;
    return d;
}

static py::array_t<double> meshFaceCenters(const Mesh &mesh) {
    int nf = mesh.nFaces();
    py::array_t<double> arr({nf, 3});
    auto r = arr.mutable_unchecked<2>();
    for (int i = 0; i < nf; ++i) {
        const Vec3 &c = mesh.face(i).center;
        r(i, 0) = c.x;
        r(i, 1) = c.y;
        r(i, 2) = c.z;
    }
    return arr;
}

static void restoreFields(FlowFields &fields, const py::dict &data) {
    FlowFields next(fields.U.mesh());
    const auto boundary = data["boundary"].cast<py::dict>();
    auto copyVector = [](VectorField &f, py::handle value, bool bnd) {
        auto arr = py::array_t<double, py::array::c_style | py::array::forcecast>::ensure(value);
        if (!arr || arr.ndim() != 2 || arr.shape(0) != (bnd ? f.nBnd() : f.size()) ||
            arr.shape(1) != 3)
            throw py::value_error("U snapshot has an invalid shape");
        auto a = arr.unchecked<2>();
        for (py::ssize_t i = 0; i < a.shape(0); ++i) {
            for (int j = 0; j < 3; ++j)
                if (!std::isfinite(a(i, j)))
                    throw py::value_error("snapshot values must be finite");
            (bnd ? f.bnd(i) : f[i]) = Vec3(a(i, 0), a(i, 1), a(i, 2));
        }
    };
    copyVector(next.U, data["U"], false);
    copyVector(next.U, boundary["U"], true);
    for (const auto &[name, member] : flowScalars) {
        auto &f = next.*member;
        for (bool bnd : {false, true}) {
            auto arr = py::array_t<double, py::array::c_style | py::array::forcecast>::ensure(
                bnd ? boundary[name] : data[name]);
            if (!arr || arr.ndim() != 1 || arr.shape(0) != (bnd ? f.nBnd() : f.size()))
                throw py::value_error(std::string(name) + " snapshot has an invalid shape");
            auto a = arr.unchecked<1>();
            for (py::ssize_t i = 0; i < a.shape(0); ++i) {
                if (!std::isfinite(a(i)))
                    throw py::value_error("snapshot values must be finite");
                (bnd ? f.bnd(i) : f[i]) = a(i);
            }
        }
    }
    next.turbEstablished = data["turb_established"].cast<bool>();
    fields = std::move(next);
}

// Own the target vector that the legacy C++ SIMPLE interface borrows.
struct PythonSIMPLESolver {
    const Mesh &mesh;
    std::vector<double> target;
    bool solving = false;
    SIMPLESolver solver;
    PythonSIMPLESolver(const Mesh &m, const SSTCoefficients &coefficients,
                       const FlowBoundaryConditions &bcs, double nu, const SolverSettings &settings)
        : mesh(m), solver(m, SSTModel(coefficients, static_cast<SSTVariant>(settings.sstVariant)),
                          bcs, nu, settings) {
        requirePreparedMesh(m);
    }
    void validate(const FlowFields &fields) const {
        if (&fields.U.mesh() != &mesh)
            throw py::value_error("FlowFields must belong to this solver's mesh");
    }
    void setTarget(py::array_t<double, py::array::c_style | py::array::forcecast> values) {
        if (values.ndim() != 2 || values.shape(0) != mesh.nCells() || values.shape(1) != 6)
            throw py::value_error("target requires shape (n_cells, 6): xx yy zz xy xz yz");
        std::vector<double> next(values.data(), values.data() + values.size());
        for (double value : next)
            if (!std::isfinite(value))
                throw py::value_error("target must contain finite values");
        target = std::move(next);
        solver.setTargetAnisotropy(&target);
    }
};

static py::dict ownedSnapshot(const OwnedFlowSnapshot &f) {
    py::dict data, boundary;
    data["U"] = vectorValues(f.U);
    boundary["U"] = vectorValues(f.UBoundary);
#define CFDR_SNAPSHOT_SCALAR(name)                                                                 \
    data[#name] = scalarValues(f.name);                                                            \
    boundary[#name] = scalarValues(f.name##Boundary)
    CFDR_SNAPSHOT_SCALAR(p);
    CFDR_SNAPSHOT_SCALAR(k);
    CFDR_SNAPSHOT_SCALAR(omega);
    CFDR_SNAPSHOT_SCALAR(nuT);
    CFDR_SNAPSHOT_SCALAR(F1);
    CFDR_SNAPSHOT_SCALAR(F2);
    CFDR_SNAPSHOT_SCALAR(Pk);
    CFDR_SNAPSHOT_SCALAR(CDkw);
#undef CFDR_SNAPSHOT_SCALAR
    data["boundary"] = boundary;
    data["face_fluxes"] = scalarValues(f.faceFluxes);
    data["turb_established"] = f.turbEstablished;
    data["source_digest"] = cfdr::sourceDigest;
    return data;
}

PYBIND11_MODULE(_core, m) {
    m.doc() = "RANS-SST Bayesian Calibration – C++ Forward Model";
    m.def("build_info", []() {
        py::dict d;
        d["version"] = cfdr::version;
        d["revision"] = cfdr::sourceRevision;
        d["source_digest"] = cfdr::sourceDigest;
        d["compiler"] = cfdr::compiler;
        d["compiler_flags"] = cfdr::compilerFlags;
        d["python_version"] = PY_VERSION;
        d["build_type"] = cfdr::buildType;
        return d;
    });
    // EvaluationStatus
    py::enum_<EvaluationStatus>(m, "EvaluationStatus")
        .value("Converged", EvaluationStatus::Converged)
        .value("Unconverged", EvaluationStatus::Unconverged)
        .value("DivergenceDetected", EvaluationStatus::Diverged)
        .value("InvalidParameters", EvaluationStatus::InvalidParameters)
        .value("Unknown", EvaluationStatus::Unknown);

    // EvaluationResult
    py::class_<EvaluationResult>(m, "EvaluationResult")
        .def_readonly("status", &EvaluationResult::status)
        .def_readonly("log_lik", &EvaluationResult::loglik)
        .def_readonly("predictions", &EvaluationResult::predictions)
        .def_readonly("simple_iters", &EvaluationResult::simpleIters);

    // SSTCoefficients
    py::class_<SSTCoefficients>(m, "SSTCoefficients")
        .def(py::init<>())
        .def_readwrite("sigma_k1", &SSTCoefficients::sigma_k1)
        .def_readwrite("sigma_w1", &SSTCoefficients::sigma_w1)
        .def_readwrite("beta1", &SSTCoefficients::beta1)
        .def_readwrite("alpha1", &SSTCoefficients::alpha1)
        .def_readwrite("sigma_k2", &SSTCoefficients::sigma_k2)
        .def_readwrite("sigma_w2", &SSTCoefficients::sigma_w2)
        .def_readwrite("beta2", &SSTCoefficients::beta2)
        .def_readwrite("alpha2", &SSTCoefficients::alpha2)
        .def_readwrite("betaStar", &SSTCoefficients::betaStar)
        .def_readwrite("a1", &SSTCoefficients::a1)
        .def_readwrite("kappa", &SSTCoefficients::kappa);

    // InferenceParameterSet
    py::class_<InferenceParameterSet>(m, "InferenceParameterSet")
        .def(py::init<>())
        .def_readonly("name", &InferenceParameterSet::name)
        .def("n_active", &InferenceParameterSet::nActive)
        .def("active_names", &InferenceParameterSet::activeNames)
        .def("pack", &InferenceParameterSet::pack)
        .def("unpack", &InferenceParameterSet::unpack)
        .def("in_bounds", &InferenceParameterSet::inBounds)
        .def("lower_bounds", &InferenceParameterSet::lowerBounds)
        .def("upper_bounds", &InferenceParameterSet::upperBounds)
        .def_static("a1_betaStar", &InferenceParameterSet::a1_betaStar)
        .def_static("inlet_turb", &InferenceParameterSet::inletTurb)
        .def_static("near_wall4", &InferenceParameterSet::nearWall4)
        .def_static("all11", &InferenceParameterSet::all11)
        .def_static("live10", &InferenceParameterSet::live10)
        .def_static("from_indices", &InferenceParameterSet::fromIndices, py::arg("name"),
                    py::arg("indices"));

    // Mesh
    py::class_<Mesh>(m, "Mesh")
        .def_static("make_periodic_channel_2d", &Mesh::makePeriodicChannel2D, py::arg("nx"),
                    py::arg("ny"), py::arg("Lx"), py::arg("half_height"), py::arg("re_tau"),
                    py::arg("y_plus_target") = 1.0)
        .def_static("make_channel_2d",
                    py::overload_cast<int, int, double, double>(&Mesh::makeChannel2D),
                    py::arg("nx"), py::arg("ny"), py::arg("Lx"), py::arg("Ly"))
        .def_static("make_plate_2d", &Mesh::makePlate2D, py::arg("nx"), py::arg("ny"),
                    py::arg("Lx"), py::arg("Ly"), py::arg("Re"), py::arg("y_plus_target") = 1.0)
        .def_static(
            "make_channel_2d",
            py::overload_cast<int, int, double, double, double, double>(&Mesh::makeChannel2D),
            py::arg("nx"), py::arg("ny"), py::arg("Lx"), py::arg("Ly"), py::arg("Re"),
            py::arg("yPlusTarget") = 1.0)
        .def_static("make_backward_facing_step_2d",
                    py::overload_cast<int, int, int, int, double, double, double, double>(
                        &Mesh::makeBackwardFacingStep2D),
                    py::arg("nx_up"), py::arg("nx_down"), py::arg("ny_up"), py::arg("ny_down"),
                    py::arg("Lu"), py::arg("Ld"), py::arg("h_s"), py::arg("H"))
        .def_static(
            "make_backward_facing_step_2d",
            py::overload_cast<int, int, int, int, double, double, double, double, double, double>(
                &Mesh::makeBackwardFacingStep2D),
            py::arg("nx_up"), py::arg("nx_down"), py::arg("ny_up"), py::arg("ny_down"),
            py::arg("Lu"), py::arg("Ld"), py::arg("h_s"), py::arg("H"), py::arg("Re"),
            py::arg("yPlusTarget") = 1.0)
        .def_static(
            "make_curved_channel_periodic_2d",
            [](py::array_t<double, py::array::c_style | py::array::forcecast> xN,
               py::array_t<double, py::array::c_style | py::array::forcecast> yB, double yTop,
               int ny, double Re, double yPlusTarget) {
                auto x = xN.unchecked<1>();
                auto y = yB.unchecked<1>();
                std::vector<double> xv(x.shape(0)), yv(y.shape(0));
                for (py::ssize_t i = 0; i < x.shape(0); ++i)
                    xv[i] = x(i);
                for (py::ssize_t i = 0; i < y.shape(0); ++i)
                    yv[i] = y(i);
                return Mesh::makeCurvedChannelPeriodic2D(xv, yv, yTop, ny, Re, yPlusTarget);
            },
            py::arg("x_nodes"), py::arg("y_bottom"), py::arg("y_top"), py::arg("ny"), py::arg("Re"),
            py::arg("yPlusTarget") = 1.0)
        .def_static("load_from_file", &Mesh::loadFromFile)
        .def("compute_wall_distance", &Mesh::computeWallDistance)
        .def("compute_geometry", &Mesh::computeGeometry)
        .def("wall_distance_valid", &Mesh::wallDistanceValid)
        .def("set_patch_type", &Mesh::setPatchType, py::arg("name"), py::arg("type"))
        .def("n_cells", &Mesh::nCells)
        .def("n_faces", &Mesh::nFaces)
        .def("n_nodes", &Mesh::nNodes)
        .def("n_patches", &Mesh::nPatches)
        .def("n_internal_faces", &Mesh::nInternalFaces)
        // Patch introspection
        .def("patch_names", &meshPatchNames)
        .def("patch_types", &meshPatchTypes)
        .def("wall_patch_data", &meshWallPatchData, py::arg("name"))
        .def("cell_centers", &meshCellCenters)
        .def("cell_volumes", &meshCellVolumes)
        .def("node_coords", &meshNodeCoords)
        .def("face_centers", &meshFaceCenters);

    // FlowBoundaryConditions
    py::class_<FlowBoundaryConditions>(m, "FlowBoundaryConditions")
        .def(py::init<>())
        .def_static("channel_defaults", &FlowBoundaryConditions::channelDefaults)
        .def_static("flat_plate_defaults", &FlowBoundaryConditions::flatPlateDefaults)
        .def_static("bfs_defaults", &FlowBoundaryConditions::bfsDefaults)
        .def_static("couette_defaults", &FlowBoundaryConditions::couetteDefaults, py::arg("mesh"),
                    py::arg("Uwall"), py::arg("kIn"), py::arg("omIn"))
        // per-face boundary profiles (patch-face order = wall_patch_data(name))
        .def(
            "set_velocity_profile",
            [](FlowBoundaryConditions &bc, const Mesh &mesh, const std::string &name,
               py::array_t<double, py::array::c_style | py::array::forcecast> vals) {
                auto v = vals.unchecked<2>();
                if (v.shape(1) != 3)
                    throw std::runtime_error("velocity profile must be (n_faces, 3)");
                std::vector<Vec3> out(v.shape(0));
                for (py::ssize_t i = 0; i < v.shape(0); ++i)
                    out[i] = Vec3(v(i, 0), v(i, 1), v(i, 2));
                bc.setVelocityProfile(mesh, name, out);
            },
            py::arg("mesh"), py::arg("name"), py::arg("values"))
        .def(
            "set_k_profile",
            [](FlowBoundaryConditions &bc, const Mesh &mesh, const std::string &name,
               py::array_t<double, py::array::c_style | py::array::forcecast> vals) {
                auto v = vals.unchecked<1>();
                std::vector<double> out(v.shape(0));
                for (py::ssize_t i = 0; i < v.shape(0); ++i)
                    out[i] = v(i);
                bc.setKProfile(mesh, name, out);
            },
            py::arg("mesh"), py::arg("name"), py::arg("values"))
        .def(
            "set_omega_profile",
            [](FlowBoundaryConditions &bc, const Mesh &mesh, const std::string &name,
               py::array_t<double, py::array::c_style | py::array::forcecast> vals) {
                auto v = vals.unchecked<1>();
                std::vector<double> out(v.shape(0));
                for (py::ssize_t i = 0; i < v.shape(0); ++i)
                    out[i] = v(i);
                bc.setOmegaProfile(mesh, name, out);
            },
            py::arg("mesh"), py::arg("name"), py::arg("values"));

    // SolverSettings
    py::class_<SolverSettings>(m, "SolverSettings")
        .def(py::init<>())
        .def_readwrite("max_iterations", &SolverSettings::maxIterations)
        .def_readwrite("convergence_tol", &SolverSettings::convergenceTol)
        .def_readwrite("convergence_window", &SolverSettings::convergenceWindow)
        .def_readwrite("monitor_interval", &SolverSettings::monitorInterval)
        .def_readwrite("legacy_convergence", &SolverSettings::legacyConvergence)
        .def_readwrite("momentum_convection", &SolverSettings::momentumConvection)
        .def_readwrite("turbulence_convection", &SolverSettings::turbulenceConvection)
        .def_readwrite("divergence_limit", &SolverSettings::divergenceLimit)
        .def_readwrite("alpha_u", &SolverSettings::alphaU)
        .def_readwrite("alpha_p", &SolverSettings::alphaP)
        .def_readwrite("alpha_k", &SolverSettings::alphaK)
        .def_readwrite("alpha_omega", &SolverSettings::alphaOmega)
        .def_readwrite("inner_iterations", &SolverSettings::innerIterations)
        .def_readwrite("inner_tolerance", &SolverSettings::innerTolerance)
        .def_readwrite("turb_start_iter", &SolverSettings::turbStartIter)
        .def_readwrite("turb_update_interval", &SolverSettings::turbUpdateInterval)
        .def_readwrite("nut_floor_iters", &SolverSettings::nuTFloorIters)
        .def_readwrite("legacy_rhie_chow_gate", &SolverSettings::legacyRhieChowGate)
        .def_readwrite("legacy_omega_wall_pinning", &SolverSettings::legacyOmegaWallPinning)
        .def_readwrite("alpha_injection", &SolverSettings::alphaInjection)
        .def_readwrite("body_force", &SolverSettings::bodyForce)
        .def_readwrite("k_min", &SolverSettings::kMin)
        .def_readwrite("omega_min", &SolverSettings::omegaMin)
        .def_readwrite("verbose", &SolverSettings::verbose)
        .def_readwrite("report_interval", &SolverSettings::reportInterval)
        .def_readwrite("alpha_t", &SolverSettings::alphaT)
        // Wall-function settings
        .def_readwrite("use_wall_functions", &SolverSettings::useWallFunctions)
        .def_readwrite("von_karman", &SolverSettings::vonKarman)
        .def_readwrite("wall_fn_E", &SolverSettings::wallFnE)
        // Closure selection: 0=Full, 1=NoLimiter, 2=KOmega
        .def_readwrite("sst_variant", &SolverSettings::sstVariant);

    py::class_<PreparedObservation>(m, "PreparedObservation")
        .def("n_obs", &PreparedObservation::nObs)
        .def("evaluate",
             py::overload_cast<const FlowFields &, double>(&PreparedObservation::evaluate,
                                                           py::const_),
             py::arg("fields"), py::arg("nu"));
    // ObservationOperator
    py::class_<ObservationOperator>(m, "ObservationOperator")
        .def(py::init<>())
        .def("add_drag", &ObservationOperator::addDrag, py::arg("wall_patch"), py::arg("cd_obs"),
             py::arg("sigma"), py::arg("ref_area"), py::arg("ref_vel"),
             py::arg("sigma_model") = 0.0)
        .def("add_skin_friction", &ObservationOperator::addSkinFriction, py::arg("wall_patch"),
             py::arg("location"), py::arg("cf_obs"), py::arg("sigma"), py::arg("ref_vel"),
             py::arg("sigma_model") = 0.0)
        .def("add_velocity_profile", &ObservationOperator::addVelocityProfile, py::arg("location"),
             py::arg("component"), py::arg("u_obs"), py::arg("sigma"), py::arg("sigma_model") = 0.0)
        .def("add_reattachment_length", &ObservationOperator::addReattachmentLength,
             py::arg("wall_patch"), py::arg("xr_obs"), py::arg("sigma"),
             py::arg("sigma_model") = 0.0)
        .def("prepare", &ObservationOperator::prepare, py::arg("mesh"), py::keep_alive<0, 2>())
        .def("evaluate", &ObservationOperator::evaluate, py::arg("mesh"), py::arg("fields"),
             py::arg("nu"))
        .def("n_obs", &ObservationOperator::nObs)
        .def("log_likelihood_from_predictions",
             py::overload_cast<const std::vector<double> &>(&ObservationOperator::logLikelihood,
                                                            py::const_));

    // Vec3 (for location arguments)
    py::class_<Vec3>(m, "Vec3")
        .def(py::init<double, double, double>())
        .def_readwrite("x", &Vec3::x)
        .def_readwrite("y", &Vec3::y)
        .def_readwrite("z", &Vec3::z);

    py::class_<ResidualEntry>(m, "ResidualEntry")
        .def_readonly("iteration", &ResidualEntry::iteration)
        .def_readonly("momentum_scaled", &ResidualEntry::momentumScaled)
        .def_readonly("continuity_scaled", &ResidualEntry::continuityScaled)
        .def_readonly("change_u", &ResidualEntry::changeU)
        .def_readonly("remaining_u", &ResidualEntry::remainingU);
    py::class_<ConvergenceHistory>(m, "ConvergenceHistory")
        .def_readonly("entries", &ConvergenceHistory::entries)
        .def_readonly("converged", &ConvergenceHistory::converged)
        .def_readonly("diverged", &ConvergenceHistory::diverged)
        .def_readonly("stalled", &ConvergenceHistory::stalled)
        .def_readonly("final_iteration", &ConvergenceHistory::finalIter)
        .def_readonly("final_worst_measure", &ConvergenceHistory::finalWorstMeasure)
        .def_readonly("contraction_rate_u", &ConvergenceHistory::contractionRateU);
    py::class_<FlowFields>(m, "FlowFields")
        .def(py::init<const Mesh &>(), py::arg("mesh"), py::keep_alive<1, 2>())
        .def("snapshot", &completeFields,
             "Owned interior and boundary arrays; mesh/config identity is external.")
        .def("restore", &restoreFields, py::arg("snapshot"),
             "Restore shape-checked numeric fields; caller must ensure mesh/config identity. "
             "This does not restore solver workspaces or face fluxes.");
    py::class_<SIMPLESolver::DiagnosticResidual>(m, "DiagnosticResidual")
        .def_readonly("transport", &SIMPLESolver::DiagnosticResidual::transport)
        .def_readonly("continuity", &SIMPLESolver::DiagnosticResidual::continuity)
        .def_readonly("face_fluxes", &SIMPLESolver::DiagnosticResidual::faceFluxes);
    py::class_<PythonSIMPLESolver>(m, "SIMPLESolver")
        .def(py::init<const Mesh &, const SSTCoefficients &, const FlowBoundaryConditions &, double,
                      const SolverSettings &>(),
             py::arg("mesh"), py::arg("coefficients"), py::arg("bcs"), py::arg("nu"),
             py::arg("settings") = SolverSettings{}, py::keep_alive<1, 2>())
        .def("diagnostic_residual",
             [](PythonSIMPLESolver &s, const FlowFields &f, const SSTCoefficients &theta) {
                 s.validate(f);
                 return s.solver.diagnosticResidual(f, theta);
             })
        .def("diagnostic_parameter_partials",
             [](PythonSIMPLESolver &s, const FlowFields &f, const SSTCoefficients &theta) {
                 s.validate(f);
                 return s.solver.diagnosticParameterPartials(f, theta);
             })
        .def(
            "init_uniform",
            [](PythonSIMPLESolver &s, FlowFields &f, const Vec3 &u, double p, double k,
               double omega) {
                s.validate(f);
                s.solver.initUniform(f, u, p, k, omega);
            },
            py::arg("fields"), py::arg("u"), py::arg("p"), py::arg("k"), py::arg("omega"))
        .def(
            "solve",
            [](PythonSIMPLESolver &s, FlowFields &f, py::object observer) {
                // Reject before any callback installation/cleanup can touch an
                // outer solve's observer, including a caught recursive error.
                if (s.solving)
                    throw std::logic_error("recursive solve from source observer is unsupported");
                s.validate(f);
                if (!observer.is_none() && !PyCallable_Check(observer.ptr()))
                    throw py::type_error("source_observer must be callable or None");
                // Clear even when Python raises. No native callback ownership remains
                // after this call, so a callback may safely capture its solver.
                struct ClearObserver {
                    PythonSIMPLESolver &owner;
                    ~ClearObserver() {
                        owner.solver.setSourceObserver({});
                        owner.solving = false;
                    }
                } clear{s};
                s.solving = true;
                if (!observer.is_none()) {
                    s.solver.setSourceObserver([observer](
                                                   const SIMPLESolver::SourceSnapshotView &v) {
                        py::dict data;
                        data["iteration"] = v.iteration;
                        data["stage"] = "pre_momentum_x";
                        data["fields"] = completeFields(v.fields);
                        data["face_fluxes"] = scalarValues(v.faceFluxes);
                        data["fresh_integrated_force"] = vectorValues(v.freshIntegratedForce);
                        data["applied_integrated_force"] = vectorValues(v.appliedIntegratedForce);
                        observer(data);
                    });
                }
                return s.solver.solve(f);
            },
            py::arg("fields"), py::arg("source_observer") = py::none(),
            "Optional observer receives owned snapshots under the GIL and is retained only for "
            "this solve.")
        .def("set_target_anisotropy", &PythonSIMPLESolver::setTarget)
        .def("clear_target_anisotropy",
             [](PythonSIMPLESolver &s) {
                 s.solver.setTargetAnisotropy(nullptr);
                 s.target.clear();
             })
        .def("set_injection_scale",
             [](PythonSIMPLESolver &s, double scale) { s.solver.setInjectionScale(scale); })
        .def("face_fluxes",
             [](const PythonSIMPLESolver &s) { return scalarValues(s.solver.faceFluxes()); })
        .def(
            "diagnose_momentum",
            [](PythonSIMPLESolver &s, const FlowFields &fields, const SSTCoefficients &theta,
               const std::vector<double> &flux, bool recompute) {
                s.validate(fields);
                auto d = s.solver.diagnoseMomentum(fields, theta, flux,
                                                   recompute ? SIMPLESolver::ClosureMode::Recomputed
                                                             : SIMPLESolver::ClosureMode::Stored);
                py::dict result;
                result["fields"] = completeFields(d.fields);
                result["residual"] = vectorValues(d.residual);
                result["fresh_integrated_force"] = vectorValues(d.freshIntegratedForce);
                return result;
            },
            py::arg("fields"), py::arg("coefficients"), py::arg("face_fluxes"),
            py::arg("recompute_closure") = false);

    py::class_<SIMPLESolver::InjectionDiagnostics>(m, "InjectionDiagnostics")
        .def_readonly("active", &SIMPLESolver::InjectionDiagnostics::active)
        .def_readonly("checked_iterations", &SIMPLESolver::InjectionDiagnostics::checkedIters)
        .def_readonly("all_realizable", &SIMPLESolver::InjectionDiagnostics::allRealizable)
        .def_readonly("max_violation", &SIMPLESolver::InjectionDiagnostics::maxViolation);
    py::class_<ForwardEvaluationResult>(m, "ForwardEvaluationResult")
        .def_readonly("result", &ForwardEvaluationResult::result)
        .def_readonly("convergence", &ForwardEvaluationResult::convergence)
        .def_readonly("injection", &ForwardEvaluationResult::injection)
        .def_readonly("error", &ForwardEvaluationResult::error)
        .def_readonly("used_warm_start", &ForwardEvaluationResult::usedWarmStart)
        .def_property_readonly(
            "snapshot",
            [](const ForwardEvaluationResult &result) -> py::object {
                if (!result.snapshot)
                    return py::none();
                return ownedSnapshot(*result.snapshot);
            },
            "Owned numeric interiors, boundaries, corrected face fluxes and turbulence marker. "
            "A restart additionally requires matching mesh and configuration identity.");
    py::class_<WarmStartCache>(m, "WarmStartCache")
        .def("size", &WarmStartCache::size)
        .def("clear", &WarmStartCache::clear)
        .def("set_byte_budget", &WarmStartCache::setByteBudget)
        .def("byte_budget", &WarmStartCache::byteBudget)
        .def("retained_bytes", &WarmStartCache::retainedBytes);

    py::class_<ForwardBatchRow>(m, "ForwardBatchRow")
        .def_readonly("result", &ForwardBatchRow::result)
        .def_readonly("final_worst_measure", &ForwardBatchRow::finalWorstMeasure)
        .def_readonly("contraction_rate_u", &ForwardBatchRow::contractionRateU)
        .def_readonly("stalled", &ForwardBatchRow::stalled)
        .def_readonly("error", &ForwardBatchRow::error);
    py::class_<ForwardBatchResult>(m, "ForwardBatchResult")
        .def_readonly("rows", &ForwardBatchResult::rows)
        .def_property_readonly("predictions",
                               [](const ForwardBatchResult &r) {
                                   py::array_t<double> a(
                                       {static_cast<py::ssize_t>(r.rows.size()),
                                        static_cast<py::ssize_t>(r.nObservations)});
                                   auto v = a.mutable_unchecked<2>();
                                   for (size_t i = 0; i < r.rows.size(); ++i)
                                       for (int j = 0; j < r.nObservations; ++j)
                                           v(i, j) = r.rows[i].result.predictions[j];
                                   return a;
                               })
        .def_property_readonly("log_likelihoods",
                               [](const ForwardBatchResult &r) {
                                   std::vector<double> values;
                                   values.reserve(r.rows.size());
                                   for (const auto &row : r.rows)
                                       values.push_back(row.result.loglik);
                                   return scalarValues(values);
                               })
        .def_property_readonly("statuses",
                               [](const ForwardBatchResult &r) {
                                   std::vector<EvaluationStatus> values;
                                   values.reserve(r.rows.size());
                                   for (const auto &row : r.rows)
                                       values.push_back(row.result.status);
                                   return values;
                               })
        .def_property_readonly("iteration_counts",
                               [](const ForwardBatchResult &r) {
                                   py::array_t<int> a(r.rows.size());
                                   auto v = a.mutable_unchecked<1>();
                                   for (size_t i = 0; i < r.rows.size(); ++i)
                                       v(i) = r.rows[i].result.simpleIters;
                                   return a;
                               })
        .def_property_readonly("errors",
                               [](const ForwardBatchResult &r) {
                                   std::vector<std::string> values;
                                   values.reserve(r.rows.size());
                                   for (const auto &row : r.rows)
                                       values.push_back(row.error);
                                   return values;
                               })
        .def_property_readonly("convergence_mask", [](const ForwardBatchResult &r) {
            py::array_t<bool> a(r.rows.size());
            auto v = a.mutable_unchecked<1>();
            for (size_t i = 0; i < r.rows.size(); ++i)
                v(i) = r.converged[i] != 0;
            return a;
        });
    py::class_<ForwardBatch>(m, "ForwardBatch")
        .def(py::init<const Mesh &, const InferenceParameterSet &, const ObservationOperator &,
                      const FlowBoundaryConditions &, double, const SolverSettings &, const Vec3 &,
                      double, double, double>(),
             py::arg("mesh"), py::arg("param_set"), py::arg("obs_op"), py::arg("bcs"),
             py::arg("nu"), py::arg("settings") = SolverSettings{},
             py::arg("u_init") = Vec3{1, 0, 0}, py::arg("p_init") = 0.0, py::arg("k_init") = 1e-4,
             py::arg("omega_init") = 1.0)
        .def(
            "evaluate",
            [](const ForwardBatch &batch,
               py::array_t<double, py::array::c_style | py::array::forcecast> theta, int workers) {
                if (theta.ndim() != 2 || theta.shape(1) != batch.nParameters())
                    throw py::value_error("theta must have shape (n_rows, n_parameters)");
                const auto values = theta.unchecked<2>();
                std::vector<std::vector<double>> rows(values.shape(0),
                                                      std::vector<double>(values.shape(1)));
                for (py::ssize_t i = 0; i < values.shape(0); ++i)
                    for (py::ssize_t j = 0; j < values.shape(1); ++j)
                        rows[i][j] = values(i, j);
                ForwardBatchResult result;
                {
                    py::gil_scoped_release release;
                    result = batch.evaluate(rows, workers);
                }
                return result;
            },
            py::arg("theta"), py::arg("workers") = 1);

    registerForwardBindings(m);
    registerCompressibleBindings(m);
}
