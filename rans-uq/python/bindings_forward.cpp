#include <stdexcept>
#include "BindingHelpers.hpp"
#include "ForwardModel.hpp"
#include "ParameterSensitivity.hpp"

// Helper: extract all fields from ForwardModel's last solution as a dict of numpy arrays
static py::dict extractFields(const ForwardModel &fm) {
    if (!fm.hasLastFields())
        throw std::runtime_error("No fields available — call evaluate() first");
    const FlowFields &ff = fm.lastFields();
    py::dict d;
    d["U"] = vectorToNumpy(ff.U);
    d["p"] = scalarToNumpy(ff.p);
    d["k"] = scalarToNumpy(ff.k);
    d["omega"] = scalarToNumpy(ff.omega);
    d["nuT"] = scalarToNumpy(ff.nuT);
    d["F1"] = scalarToNumpy(ff.F1);
    d["F2"] = scalarToNumpy(ff.F2);
    d["Pk"] = scalarToNumpy(ff.Pk);
    d["CDkw"] = scalarToNumpy(ff.CDkw);
    return d;
}

void registerForwardBindings(py::module_ &m) {
    // ForwardModel
    py::class_<ForwardModel>(m, "ForwardModel")
        .def(py::init([](const Mesh &mesh, const InferenceParameterSet &params,
                         const ObservationOperator &obs, const FlowBoundaryConditions &bcs,
                         double nu, const SolverSettings &settings, const Vec3 &u, double p,
                         double k, double omega) {
                 requirePreparedMesh(mesh);
                 return std::make_unique<ForwardModel>(mesh, params, obs, bcs, nu, settings, u, p,
                                                       k, omega);
             }),
             py::arg("mesh"), py::arg("param_set"), py::arg("obs_op"), py::arg("bcs"),
             py::arg("nu"), py::arg("settings") = SolverSettings{},
             py::arg("u_init") = Vec3{1, 0, 0}, py::arg("p_init") = 0.0, py::arg("k_init") = 1e-4,
             py::arg("omega_init") = 1.0, py::keep_alive<1, 2>())
        .def("evaluate", &ForwardModel::evaluate)
        .def("evaluate_with_diagnostics", &ForwardModel::evaluateWithDiagnostics, py::arg("theta"),
             py::arg("snapshot") = false)
        .def("set_retain_last_fields", &ForwardModel::setRetainLastFields)
        .def("cache", &ForwardModel::cache, py::return_value_policy::reference_internal)
        .def("penalized_log_likelihood", &ForwardModel::penalizedLogLikelihood)
        .def("param_set", &ForwardModel::paramSet, py::return_value_policy::reference_internal)
        .def("has_last_fields", &ForwardModel::hasLastFields)
        .def("last_fields", &extractFields)
        // a-posteriori Reynolds-stress injection: (nCells, 3, 3) symmetric
        // anisotropy batch (project it into the realizable set first); stored
        // by value, applied by every subsequent evaluate() until cleared
        .def(
            "set_target_anisotropy",
            [](ForwardModel &fm, py::array_t<double, py::array::c_style | py::array::forcecast> b) {
                auto v = b.unchecked<3>();
                if (v.shape(1) != 3 || v.shape(2) != 3)
                    throw std::runtime_error("set_target_anisotropy: expected (n_cells, 3, 3)");
                const py::ssize_t n = v.shape(0);
                std::vector<double> b6(6 * n);
                for (py::ssize_t i = 0; i < n; ++i) {
                    // xx, yy, zz, xy, xz, yz (symmetrised off-diagonals)
                    b6[6 * i + 0] = v(i, 0, 0);
                    b6[6 * i + 1] = v(i, 1, 1);
                    b6[6 * i + 2] = v(i, 2, 2);
                    b6[6 * i + 3] = 0.5 * (v(i, 0, 1) + v(i, 1, 0));
                    b6[6 * i + 4] = 0.5 * (v(i, 0, 2) + v(i, 2, 0));
                    b6[6 * i + 5] = 0.5 * (v(i, 1, 2) + v(i, 2, 1));
                }
                fm.setTargetAnisotropy(std::move(b6));
            },
            py::arg("b_target"))
        .def("clear_target_anisotropy", &ForwardModel::clearTargetAnisotropy)
        .def("has_target_anisotropy", &ForwardModel::hasTargetAnisotropy)
        .def("injection_diagnostics", [](const ForwardModel &fm) {
            const auto &d = fm.injectionDiagnostics();
            py::dict out;
            out["active"] = d.active;
            out["checked_iters"] = d.checkedIters;
            out["all_realizable"] = d.allRealizable;
            out["max_violation"] = d.maxViolation;
            return out;
        });

    // Results of experimental tangent and finite-difference sensitivity interfaces,
    // including per-coefficient Krylov diagnostics.
    py::class_<TangentGradientResult>(m, "TangentGradientResult")
        .def_readonly("d_obs_d_theta", &TangentGradientResult::dObsDTheta)        // nObs × 11
        .def_readonly("log_lik_gradient", &TangentGradientResult::logLikGradient) // 11 (warm-FD)
        .def_readonly("krylov_iters", &TangentGradientResult::krylovIters)
        .def_readonly("krylov_rel_res", &TangentGradientResult::krylovRelRes)
        .def_readonly("krylov_converged", &TangentGradientResult::krylovConverged)
        .def_readonly("n_residual_evals", &TangentGradientResult::nResidualEvals)
        .def_readonly("finite_difference_steps", &TangentGradientResult::finiteDifferenceSteps)
        .def_readonly("perturbed_solve_tolerances",
                      &TangentGradientResult::perturbedSolveTolerances)
        .def_readonly("positive_status", &TangentGradientResult::positiveStatus)
        .def_readonly("negative_status", &TangentGradientResult::negativeStatus)
        .def_readonly("n_colors", &TangentGradientResult::nColors);

    py::class_<SIMPLESolver::SteadyResidual>(m, "SteadyResidual")
        .def_readonly("equations", &SIMPLESolver::SteadyResidual::equations)
        .def_readonly("continuity", &SIMPLESolver::SteadyResidual::continuity)
        .def_readonly("face_fluxes", &SIMPLESolver::SteadyResidual::faceFluxes)
        .def_readonly("removed_continuity", &SIMPLESolver::SteadyResidual::removedContinuity)
        .def_readonly("pressure_gauge", &SIMPLESolver::SteadyResidual::pressureGauge);
    py::class_<SteadySensitivityOptions>(m, "SteadySensitivityOptions")
        .def(py::init<>())
        .def_readwrite("state_scales", &SteadySensitivityOptions::stateScales)
        .def_readwrite("equation_scales", &SteadySensitivityOptions::equationScales)
        .def_readwrite("action_step", &SteadySensitivityOptions::actionStep)
        .def_readwrite("parameter_relative_step", &SteadySensitivityOptions::parameterRelativeStep)
        .def_readwrite("krylov_tolerance", &SteadySensitivityOptions::krylovTolerance)
        .def_readwrite("restart", &SteadySensitivityOptions::restart)
        .def_readwrite("max_iterations", &SteadySensitivityOptions::maxIterations);
    py::class_<SteadyTangentResult>(m, "SteadyTangentResult")
        .def_readonly("derivatives", &SteadyTangentResult::derivatives)
        .def_readonly("state_tangents", &SteadyTangentResult::stateTangents)
        .def_readonly("branch_qualified", &SteadyTangentResult::branchQualified)
        .def_readonly("normalized_base_residual", &SteadyTangentResult::normalizedBaseResidual)
        .def_readonly("removed_continuity", &SteadyTangentResult::removedContinuity)
        .def_readonly("krylov_basis_bytes", &SteadyTangentResult::krylovBasisBytes)
        .def_readonly("experimental", &SteadyTangentResult::experimental)
        .def_readonly("qualification", &SteadyTangentResult::qualification);

    // Fixed-state coefficient partials, experimental tangents and total finite
    // differences are separate interfaces. theta is the full 11-coefficient vector.
    // A converged matching state is required by the solve-based sensitivity paths;
    // each derivative retains its own qualification limits.
    py::class_<ParameterSensitivity>(m, "ParameterSensitivity")
        // keep_alive<1,2>: ParameterSensitivity stores `const Mesh&`, so the Python Mesh
        // (arg 2) must outlive the instance (arg 1).  Without this, `ParameterSensitivity(
        // *build_case())` would free the mesh temporary right after construction and the
        // stored reference would dangle.
        .def(py::init([](const Mesh &mesh, const ObservationOperator &obs,
                         const FlowBoundaryConditions &bcs, double nu,
                         const SolverSettings &settings, const Vec3 &u, double p, double k,
                         double omega) {
                 requirePreparedMesh(mesh);
                 return std::make_unique<ParameterSensitivity>(mesh, obs, bcs, nu, settings, u, p,
                                                               k, omega);
             }),
             py::arg("mesh"), py::arg("obs_op"), py::arg("bcs"), py::arg("nu"),
             py::arg("settings") = SolverSettings{}, py::arg("u_init") = Vec3{1, 0, 0},
             py::arg("p_init") = 0.0, py::arg("k_init") = 1e-4, py::arg("omega_init") = 1.0,
             py::keep_alive<1, 2>())
        .def("solve_state", &ParameterSensitivity::solveState, py::arg("theta"))
        .def("has_state", &ParameterSensitivity::hasState)
        .def("n_state", &ParameterSensitivity::nState)
        .def("n_cells", &ParameterSensitivity::nCells)
        .def("n_obs", &ParameterSensitivity::nObs)
        .def("set_coupled_krylov_restart", &ParameterSensitivity::setCoupledKrylovRestart)
        .def("coupled_krylov_restart", &ParameterSensitivity::coupledKrylovRestart)
        .def("coupled_krylov_basis_bytes", &ParameterSensitivity::coupledKrylovBasisBytes)
        .def("set_allow_experimental_tangents", &ParameterSensitivity::setAllowExperimentalTangents,
             "Explicitly opt into derivative paths with known operator inconsistencies; "
             "this does not certify the returned sensitivity.")
        .def("residual", &ParameterSensitivity::residual, py::arg("theta"))
        .def("d_residual_d_theta", &ParameterSensitivity::dResidualDTheta, py::arg("theta"))
        .def("observe", &ParameterSensitivity::observe, py::arg("theta"))
        .def("log_lik", &ParameterSensitivity::logLik, py::arg("theta"))
        .def("d_obs_d_theta", &ParameterSensitivity::dObsDTheta, py::arg("theta"))
        // Experimental frozen-pressure tangent. Requires a converged solve_state(theta)
        // and the same theta; explicit experimental opt-in is also required.
        .def("eta_jacobian_tangent", &ParameterSensitivity::etaJacobianTangent, py::arg("theta"),
             py::arg("krylov_tol") = 1e-8, py::arg("max_iter") = 3000, py::arg("fd_step") = 1e-6)
        // Experimental pressure-coupled sensitivity. Explicit opt-in and a
        // converged matching base state are required. Krylov convergence does
        // not certify derivative correctness while operator inconsistencies remain.
        .def("eta_jacobian_tangent_coupled", &ParameterSensitivity::etaJacobianTangentCoupled,
             py::arg("theta"), py::arg("krylov_tol") = 1e-7, py::arg("max_iter") = 2000,
             py::arg("fd_step") = 1e-6)
        .def("steady_state_vector", &ParameterSensitivity::steadyStateVector)
        .def("require_steady_pair", &ParameterSensitivity::requireSteadyPair)
        .def("steady_residual_at", &ParameterSensitivity::steadyResidualAt)
        .def("steady_state_action", &ParameterSensitivity::steadyStateAction, py::arg("direction"),
             py::arg("step") = 1e-5)
        .def("steady_krylov_basis_bytes", &ParameterSensitivity::steadyKrylovBasisBytes)
        .def("eta_jacobian_steady", &ParameterSensitivity::etaJacobianSteady,
             py::arg("options") = SteadySensitivityOptions{})
        .def("steady_base",
             [](const ParameterSensitivity &sensitivity) {
                 const auto base = sensitivity.steadyBase();
                 py::dict result;
                 result["fields"] = completeFields(base.fields);
                 result["corrected_fluxes"] = base.correctedFluxes;
                 result["history"] = base.history;
                 result["coefficients"] = base.coefficients;
                 result["settings"] = base.settings;
                 result["boundaries"] = base.boundaries;
                 result["molecular_viscosity"] = base.molecularViscosity;
                 result["source_digest"] = base.sourceDigest;
                 return result;
             })
        // Total sensitivities from warm-started central finite differences.
        // Base and perturbed solves must converge; step refinement remains necessary.
        .def("eta_jacobian_warm_fd", &ParameterSensitivity::etaJacobianWarmFD, py::arg("theta"),
             py::arg("h_rel") = 5e-4, py::arg("h_floor") = 1e-7, py::arg("warm_max_iter") = 0,
             py::arg("warm_tol") = 0.0, py::arg("absolute_steps") = std::vector<double>{});
}
