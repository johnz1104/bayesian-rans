#include <stdexcept>
#include <array>
#include "BindingHelpers.hpp"
#include "CompressibleForwardModel.hpp"
#include "IdealGasEOS.hpp"
#include "CompressibleBCs.hpp"
#include "DBNSSolver.hpp"
#include "DBNSObservation.hpp"
#include "RealizabilityProjection.hpp"

// Extract the density-based solver state as a dict of numpy arrays.
static py::dict dbnsFields(const dbns::DBNSSolver &s) {
    int nc = s.nCells();
    py::array_t<double> rho(nc), u(nc), v(nc), p(nc), T(nc), mach(nc), muT(nc);
    py::array_t<double> k(nc), omega(nc);
    auto r = rho.mutable_unchecked<1>();
    auto uu = u.mutable_unchecked<1>();
    auto vv = v.mutable_unchecked<1>();
    auto pp = p.mutable_unchecked<1>();
    auto tt = T.mutable_unchecked<1>();
    auto mm = mach.mutable_unchecked<1>();
    auto mt = muT.mutable_unchecked<1>();
    auto kk = k.mutable_unchecked<1>();
    auto om = omega.mutable_unchecked<1>();
    const IdealGasEOS &eos = s.eos();
    for (int i = 0; i < nc; ++i) {
        dbns::Primitive V = s.primitive(i);
        double Tc = V.p / (V.rho * eos.R);
        double a = std::sqrt(eos.gamma * V.p / V.rho);
        r(i) = V.rho;
        uu(i) = V.u;
        vv(i) = V.v;
        pp(i) = V.p;
        tt(i) = Tc;
        mm(i) = std::sqrt(V.u * V.u + V.v * V.v) / a;
        mt(i) = s.eddyViscosity(i);
        kk(i) = V.k;
        om(i) = V.omega;
    }
    py::dict d;
    d["rho"] = rho;
    d["u"] = u;
    d["v"] = v;
    d["p"] = p;
    d["T"] = T;
    d["mach"] = mach;
    d["muT"] = muT;
    d["k"] = k;
    d["omega"] = omega;
    return d;
}

// Set the solver state from a numpy array of primitives, shape (n_cells, >=4)
// columns [rho, u, v, p] (k, omega optional as columns 4,5).
static void dbnsInitField(dbns::DBNSSolver &s, py::array_t<double> arr) {
    auto a = arr.unchecked<2>();
    int nc = s.nCells();
    if (a.shape(0) != nc || a.shape(1) < 4 || a.shape(1) > 6)
        throw py::value_error("init_field requires (n_cells, 4..6) primitives");
    std::vector<dbns::Primitive> f(nc);
    for (int i = 0; i < nc; ++i) {
        f[i].rho = a(i, 0);
        f[i].u = a(i, 1);
        f[i].v = a(i, 2);
        f[i].p = a(i, 3);
        f[i].k = a.shape(1) > 4 ? a(i, 4) : 0.0;
        f[i].omega = a.shape(1) > 5 ? a(i, 5) : 0.0;
    }
    s.initField(f);
}

// Wall observation record -> dict of numpy arrays.
static py::dict dbnsWallToDict(const dbns::WallRecord &w) {
    auto toArr = [](const std::vector<double> &v) {
        py::array_t<double> a((py::ssize_t)v.size());
        auto r = a.mutable_unchecked<1>();
        for (size_t i = 0; i < v.size(); ++i)
            r(i) = v[i];
        return a;
    };
    py::dict d;
    d["x"] = toArr(w.x);
    d["Cf"] = toArr(w.Cf);
    d["Cp"] = toArr(w.Cp);
    d["qw"] = toArr(w.qw);
    d["St"] = toArr(w.St);
    return d;
}

static py::dict dbnsWall(const dbns::DBNSObservation &obs, const std::string &patch,
                         double wallTemp) {
    dbns::WallRecord w = obs.wall(patch, wallTemp);
    return dbnsWallToDict(w);
}

static py::dict dbnsWallProfile(const dbns::DBNSObservation &obs, const std::string &patch,
                                py::array_t<double> wallTemps, double fallback) {
    auto a = wallTemps.unchecked<1>();
    std::vector<double> tw(static_cast<size_t>(a.shape(0)));
    for (py::ssize_t i = 0; i < a.shape(0); ++i)
        tw[i] = a(i);
    dbns::WallRecord w = obs.wallProfile(patch, tw, fallback);
    return dbnsWallToDict(w);
}

// Realizability projection of a Reynolds stress given its six components.
static std::vector<double> dbnsProjectStress(double xx, double yy, double zz, double xy, double xz,
                                             double yz) {
    dbns::Sym3 R{xx, yy, zz, xy, xz, yz};
    dbns::Sym3 P = dbns::RealizabilityProjection::projectReynoldsStress(R);
    return {P.xx, P.yy, P.zz, P.xy, P.xz, P.yz};
}

// Helper: extract fields from CompressibleForwardModel as a dict.
// Includes density and temperature on top of the incompressible field set so
// the existing visualization/observation tooling can reuse the keys.
static py::dict extractCompressibleFields(const CompressibleForwardModel &fm) {
    if (!fm.hasLastFields())
        throw std::runtime_error("No fields available — call evaluate() first");
    const CompressibleFlowFields &ff = fm.lastCompressibleFields();
    py::dict d;
    d["U"] = vectorToNumpy(ff.U);
    // the field stores the MECHANICAL working pressure; consumers get the
    // thermodynamic static pressure under "p" (the physical quantity every
    // diagnostic compares against) and the raw working variable separately
    ScalarField pThermo = ff.p;
    for (int ci = 0; ci < pThermo.mesh().nCells(); ++ci)
        pThermo[ci] = ff.p[ci] - (2.0 / 3.0) * ff.rho[ci] * std::max(ff.k[ci], 0.0);
    d["p"] = scalarToNumpy(pThermo);
    d["p_mechanical"] = scalarToNumpy(ff.p);
    d["T"] = scalarToNumpy(ff.T);
    d["rho"] = scalarToNumpy(ff.rho);
    d["k"] = scalarToNumpy(ff.k);
    d["omega"] = scalarToNumpy(ff.omega);
    d["nuT"] = scalarToNumpy(ff.nuT);
    d["F1"] = scalarToNumpy(ff.F1);
    d["F2"] = scalarToNumpy(ff.F2);
    d["Pk"] = scalarToNumpy(ff.Pk);
    d["CDkw"] = scalarToNumpy(ff.CDkw);
    return d;
}

void registerCompressibleBindings(py::module_ &m) {
    // ---- Compressible bindings -------------------------------------------
    //
    // Mirrors the incompressible API: same EvaluationStatus / EvaluationResult
    // (already bound above), same SSTCoefficients / InferenceParameterSet, but
    // with a temperature/density-aware solver and EOS.

    py::class_<IdealGasEOS>(m, "IdealGasEOS")
        .def(py::init<>())
        .def_readwrite("gamma", &IdealGasEOS::gamma)
        .def_readwrite("R", &IdealGasEOS::R)
        .def_readwrite("Pr", &IdealGasEOS::Pr)
        .def_readwrite("Pr_T", &IdealGasEOS::Pr_T)
        .def_readwrite("mu_ref", &IdealGasEOS::mu_ref)
        .def_readwrite("T_ref", &IdealGasEOS::T_ref)
        .def_readwrite("S_suth", &IdealGasEOS::S_suth)
        .def("Cp", &IdealGasEOS::Cp)
        .def("Cv", &IdealGasEOS::Cv)
        .def("viscosity", &IdealGasEOS::viscosity, py::arg("T"))
        .def("conductivity", &IdealGasEOS::conductivity, py::arg("mu"), py::arg("muT"))
        .def("density", &IdealGasEOS::density, py::arg("p"), py::arg("T"))
        .def("temperature", &IdealGasEOS::temperature, py::arg("p"), py::arg("rho"))
        .def("pressure", &IdealGasEOS::pressure, py::arg("rho"), py::arg("T"))
        .def("sound_speed", &IdealGasEOS::soundSpeed, py::arg("T"))
        .def("mach_number", &IdealGasEOS::machNumber, py::arg("Umag"), py::arg("T"))
        .def("total_enthalpy", &IdealGasEOS::totalEnthalpy, py::arg("T"), py::arg("Umag2"));

    py::class_<CompressibleBoundaryConditions>(m, "CompressibleBoundaryConditions")
        .def(py::init<>())
        .def_static("channel_defaults", &CompressibleBoundaryConditions::channelDefaults,
                    py::arg("mesh"), py::arg("Uin"), py::arg("T_in"), py::arg("p_out"),
                    py::arg("kIn"), py::arg("omIn"));

    py::class_<CompressibleForwardModel>(m, "CompressibleForwardModel")
        .def(py::init([](const Mesh &mesh, const InferenceParameterSet &params,
                         const ObservationOperator &obs, const CompressibleBoundaryConditions &bcs,
                         const IdealGasEOS &eos, const SolverSettings &settings, const Vec3 &u,
                         double p, double temperature, double k, double omega) {
                 requirePreparedMesh(mesh);
                 return std::make_unique<CompressibleForwardModel>(
                     mesh, params, obs, bcs, eos, settings, u, p, temperature, k, omega);
             }),
             py::arg("mesh"), py::arg("param_set"), py::arg("obs_op"), py::arg("bcs"),
             py::arg("eos"), py::arg("settings") = SolverSettings{},
             py::arg("u_init") = Vec3{1.0, 0.0, 0.0}, py::arg("p_init") = 101325.0,
             py::arg("T_init") = 300.0, py::arg("k_init") = 1e-4, py::arg("omega_init") = 100.0,
             py::keep_alive<1, 2>())
        .def("evaluate", &CompressibleForwardModel::evaluate)
        .def("penalized_log_likelihood", &CompressibleForwardModel::penalizedLogLikelihood)
        .def("param_set", &CompressibleForwardModel::paramSet,
             py::return_value_policy::reference_internal)
        .def("has_last_fields", &CompressibleForwardModel::hasLastFields)
        .def("last_fields", &extractCompressibleFields);

    // ---- Density-based shock-capturing solver (dbns) ----------------------
    using namespace dbns;

    py::class_<Primitive>(m, "Primitive")
        .def(py::init<>())
        .def(py::init([](double rho, double u, double v, double p, double k, double w) {
                 Primitive V;
                 V.rho = rho;
                 V.u = u;
                 V.v = v;
                 V.p = p;
                 V.k = k;
                 V.omega = w;
                 return V;
             }),
             py::arg("rho"), py::arg("u"), py::arg("v"), py::arg("p"), py::arg("k") = 0.0,
             py::arg("omega") = 0.0)
        .def_readwrite("rho", &Primitive::rho)
        .def_readwrite("u", &Primitive::u)
        .def_readwrite("v", &Primitive::v)
        .def_readwrite("p", &Primitive::p)
        .def_readwrite("k", &Primitive::k)
        .def_readwrite("omega", &Primitive::omega);

    py::enum_<TimeMode>(m, "TimeMode")
        .value("Steady", TimeMode::Steady)
        .value("Unsteady", TimeMode::Unsteady);
    py::enum_<CompressibilityModel>(m, "CompressibilityModel")
        .value("None_", CompressibilityModel::None)
        .value("Sarkar", CompressibilityModel::Sarkar)
        .value("Zeman", CompressibilityModel::Zeman);
    py::enum_<BoundaryKind>(m, "DBNSBoundaryKind")
        .value("SupersonicInflow", BoundaryKind::SupersonicInflow)
        .value("Extrapolate", BoundaryKind::Extrapolate)
        .value("SubsonicInflow", BoundaryKind::SubsonicInflow)
        .value("SubsonicOutflow", BoundaryKind::SubsonicOutflow)
        .value("SlipWall", BoundaryKind::SlipWall)
        .value("NoSlipAdiabatic", BoundaryKind::NoSlipAdiabatic)
        .value("NoSlipIsothermal", BoundaryKind::NoSlipIsothermal)
        .value("FixedState", BoundaryKind::FixedState);

    py::class_<BoundarySpec>(m, "DBNSBoundarySpec")
        .def(py::init<>())
        .def_readwrite("kind", &BoundarySpec::kind)
        .def_readwrite("freestream", &BoundarySpec::freestream)
        .def_readwrite("wall_temp", &BoundarySpec::wallTemp)
        .def_readwrite("back_pressure", &BoundarySpec::backPressure)
        .def_readwrite("wall_velocity", &BoundarySpec::wallVelocity)
        .def(
            "set_wall_temp_profile",
            [](BoundarySpec &spec, py::array_t<double> arr) {
                // per-face wall temperatures for NoSlipIsothermal patches in
                // the patch's own face order (the measured wall-temperature
                // row: recovery upstream of the thermal switch, the imposed
                // s-condition downstream)
                auto a = arr.unchecked<1>();
                spec.wallTempProfile.resize(static_cast<size_t>(a.shape(0)));
                for (py::ssize_t i = 0; i < a.shape(0); ++i)
                    spec.wallTempProfile[i] = a(i);
            },
            py::arg("array"))
        .def(
            "set_profile",
            [](BoundarySpec &spec, py::array_t<double> arr) {
                // per-face prescribed states for SupersonicInflow/FixedState
                // patches, (n_faces, 6) rows of rho, u, v, p, k, omega in the
                // patch's own face order (e.g. a measured incoming-layer
                // profile, or an imposed-shock top boundary)
                auto a = arr.unchecked<2>();
                if (a.shape(1) != 6)
                    throw std::runtime_error("set_profile: expected (n_faces, 6)");
                spec.profile.resize(a.shape(0));
                for (py::ssize_t i = 0; i < a.shape(0); ++i) {
                    Primitive &V = spec.profile[i];
                    V.rho = a(i, 0);
                    V.u = a(i, 1);
                    V.v = a(i, 2);
                    V.p = a(i, 3);
                    V.k = a(i, 4);
                    V.omega = a(i, 5);
                }
            },
            py::arg("array"))
        .def("clear_profile", [](BoundarySpec &spec) { spec.profile.clear(); });

    py::class_<DBNSBoundaryConditions>(m, "DBNSBoundaryConditions")
        .def(py::init<>())
        .def("set", &DBNSBoundaryConditions::set, py::arg("patch"), py::arg("spec"));

    py::class_<DBNSSettings>(m, "DBNSSettings")
        .def(py::init<>())
        .def_readwrite("time_mode", &DBNSSettings::timeMode)
        .def_readwrite("cfl", &DBNSSettings::cfl)
        .def_readwrite("max_iterations", &DBNSSettings::maxIterations)
        .def_readwrite("t_end", &DBNSSettings::tEnd)
        .def_readwrite("convergence_tol", &DBNSSettings::convergenceTol)
        .def_readwrite("reconstruct_order", &DBNSSettings::reconstructOrder)
        .def_readwrite("limit_reconstruction", &DBNSSettings::limitReconstruction)
        .def_readwrite("viscous", &DBNSSettings::viscous)
        .def_readwrite("turbulent", &DBNSSettings::turbulent)
        .def_readwrite("const_mu", &DBNSSettings::constMu)
        .def_readwrite("compressibility", &DBNSSettings::compressibility)
        .def_readwrite("rk_stages", &DBNSSettings::rkStages)
        .def_readwrite("verbose", &DBNSSettings::verbose)
        .def_readwrite("report_interval", &DBNSSettings::reportInterval)
        .def_readwrite("early_abort_iter", &DBNSSettings::earlyAbortIter)
        .def_readwrite("early_abort_rel_max", &DBNSSettings::earlyAbortRelMax)
        .def_readwrite("injection_ramp_iters", &DBNSSettings::injectionRampIters)
        .def_readwrite("injection_frozen_k", &DBNSSettings::injectionFrozenK)
        .def_readwrite("frozen_mean_flow", &DBNSSettings::frozenMeanFlow)
        .def_readwrite("implicit_steady", &DBNSSettings::implicitSteady)
        .def_readwrite("legacy_auto_freeze_limiter", &DBNSSettings::legacyAutoFreezeLimiter)
        .def_readwrite("cfl_implicit", &DBNSSettings::cflImplicit)
        .def_readwrite("cfl_ramp_start", &DBNSSettings::cflRampStart)
        .def_readwrite("cfl_ramp_iters", &DBNSSettings::cflRampIters);

    py::class_<ReferenceState>(m, "ReferenceState")
        .def(py::init<>())
        .def_readwrite("rho", &ReferenceState::rho)
        .def_readwrite("U", &ReferenceState::U)
        .def_readwrite("T", &ReferenceState::T)
        .def_readwrite("p", &ReferenceState::p)
        .def_readwrite("recovery_factor", &ReferenceState::recoveryFactor);

    py::class_<SolveReport>(m, "DBNSSolveReport")
        .def_readonly("status", &SolveReport::status)
        .def_readonly("iterations", &SolveReport::iterations)
        .def_readonly("final_residual", &SolveReport::finalResidual)
        .def_readonly("quiescent", &SolveReport::quiescent)
        .def_readonly("t_final", &SolveReport::tFinal);

    py::class_<DBNSSolver>(m, "DBNSSolver")
        .def(py::init<const Mesh &, const IdealGasEOS &, const SSTCoefficients &,
                      const DBNSBoundaryConditions &, const DBNSSettings &>(),
             py::arg("mesh"), py::arg("eos"), py::arg("sst"), py::arg("bcs"),
             py::arg("settings") = DBNSSettings{}, py::keep_alive<1, 2>())
        .def("init_uniform", &DBNSSolver::initUniform, py::arg("state"))
        .def("init_field", &dbnsInitField, py::arg("array"))
        .def("solve", &DBNSSolver::solve)
        .def("prepare_properties", &DBNSSolver::prepareProperties)
        .def("n_cells", &DBNSSolver::nCells)
        .def(
            "primitive",
            [](const DBNSSolver &s, int cell) {
                if (cell < 0 || cell >= s.nCells())
                    throw py::index_error("cell index must lie in [0, n_cells)");
                return s.primitive(cell);
            },
            py::arg("cell"))
        .def("fields", &dbnsFields)
        .def(
            "set_target_correction",
            [](DBNSSolver &s, py::array_t<double> db, py::array_t<double> b, py::array_t<double> dq,
               bool energy_reach, py::array_t<bool> mask) {
                // db: (n_cells, 3, 3) STORED anisotropy discrepancy, the
                // operative injection input (db = 0 is exactly zero flux,
                // the discrete zero-correction contract); b: (n_cells, 3, 3)
                // absolute target anisotropy, used only for the running
                // realizability diagnostics; dq: (n_cells, 2) or (0,)
                // turbulent heat-flux correction in solver units
                // (<rho u_i''T''>/<rho>, m/s K). Values are copied into the
                // solver (no lifetime coupling, unlike the incompressible
                // forward model's reference semantics).
                const int nc = s.nCells();
                if (db.ndim() != 3 || db.shape(0) != nc || db.shape(1) != 3 || db.shape(2) != 3 ||
                    b.ndim() != 3 || b.shape(0) != nc || b.shape(1) != 3 || b.shape(2) != 3)
                    throw py::value_error(
                        "set_target_correction: db and b must have shape (n_cells, 3, 3)");
                if (dq.size() > 0 && (dq.ndim() != 2 || dq.shape(0) != nc || dq.shape(1) != 2))
                    throw py::value_error("set_target_correction: dq must have shape (n_cells, 2)");
                if (mask.size() > 0 && (mask.ndim() != 1 || mask.shape(0) != nc))
                    throw py::value_error("set_target_correction: mask must have shape (n_cells,)");

                // Compare full-width array dimensions before any conversion or copy.
                // Buffer sizes come from the admitted native mesh, not user row counts.
                auto adb = db.unchecked<3>();
                auto ab = b.unchecked<3>();
                std::vector<double> db6(6 * static_cast<size_t>(nc)), b6(db6.size());
                for (int ci = 0; ci < nc; ++ci) {
                    db6[6 * ci + 0] = adb(ci, 0, 0);
                    db6[6 * ci + 1] = adb(ci, 1, 1);
                    db6[6 * ci + 2] = adb(ci, 2, 2);
                    db6[6 * ci + 3] = adb(ci, 0, 1);
                    db6[6 * ci + 4] = adb(ci, 0, 2);
                    db6[6 * ci + 5] = adb(ci, 1, 2);
                    b6[6 * ci + 0] = ab(ci, 0, 0);
                    b6[6 * ci + 1] = ab(ci, 1, 1);
                    b6[6 * ci + 2] = ab(ci, 2, 2);
                    b6[6 * ci + 3] = ab(ci, 0, 1);
                    b6[6 * ci + 4] = ab(ci, 0, 2);
                    b6[6 * ci + 5] = ab(ci, 1, 2);
                }
                std::vector<double> dq2;
                if (dq.size() > 0) {
                    auto aq = dq.unchecked<2>();
                    dq2.resize(2 * static_cast<size_t>(nc));
                    for (int ci = 0; ci < nc; ++ci) {
                        dq2[2 * ci] = aq(ci, 0);
                        dq2[2 * ci + 1] = aq(ci, 1);
                    }
                }
                std::vector<std::uint8_t> m8;
                if (mask.size() > 0) {
                    auto am = mask.unchecked<1>();
                    m8.resize(static_cast<size_t>(nc));
                    for (int ci = 0; ci < nc; ++ci)
                        m8[ci] = am(ci) ? 1 : 0;
                }
                s.setTargetCorrection(db6, b6, dq2, energy_reach, m8);
            },
            py::arg("db"), py::arg("b"), py::arg("dq"), py::arg("energy_reach") = true,
            py::arg("mask") = py::array_t<bool>())
        .def("clear_target_correction", &DBNSSolver::clearTargetCorrection)
        .def(
            "limiter_active",
            [](const DBNSSolver &s) {
                const auto &v = s.limiterActive();
                py::array_t<bool> out((py::ssize_t)v.size());
                auto a = out.mutable_unchecked<1>();
                for (py::ssize_t i = 0; i < (py::ssize_t)v.size(); ++i)
                    a(i) = v[i] != 0;
                return out;
            },
            "Per-cell omega-production limiter activation of the last "
            "residual evaluation (the solver's own branch record).")
        .def(
            "reconstruction_limiter",
            [](const DBNSSolver &s) {
                auto v = s.reconstructionLimiter();
                py::ssize_t nc = (py::ssize_t)(v.size() / 6);
                py::array_t<double> out({nc, (py::ssize_t)6});
                auto a = out.mutable_unchecked<2>();
                for (py::ssize_t ci = 0; ci < nc; ++ci)
                    for (py::ssize_t k = 0; k < 6; ++k)
                        a(ci, k) = v[6 * ci + k];
                return out;
            },
            "Venkatakrishnan reconstruction-limiter values of the last "
            "evaluation (n_cells, 6), the checkpointable frozen-limiter "
            "state of a converged solve.")
        .def(
            "set_frozen_reconstruction_limiter",
            [](DBNSSolver &s, py::array_t<double> lim) {
                auto a = lim.unchecked<2>();
                if (a.shape(1) != 6)
                    throw std::runtime_error("set_frozen_reconstruction_limiter: lim must be "
                                             "(n_cells, 6)");
                std::vector<double> v(6 * a.shape(0));
                for (py::ssize_t ci = 0; ci < a.shape(0); ++ci)
                    for (py::ssize_t k = 0; k < 6; ++k)
                        v[6 * ci + k] = a(ci, k);
                s.setFrozenReconstructionLimiter(v);
            },
            py::arg("lim"),
            "Restore a checkpointed reconstruction-limiter state and start "
            "the implicit march limiter-frozen, so a reloaded converged "
            "state resumes the exact discrete operator it converged under.")
        .def("injection_diagnostics", [](const DBNSSolver &s) {
            // the realizability record is on the EFFECTIVE RUNNING
            // anisotropy b_eff(W) = b_B(W) + db_stored, diagnostic
            // only (never projected or clipped); the extremes carry
            // the residual-evaluation ordinal and the cell index
            const auto &d = s.injectionDiagnostics();
            py::dict out;
            out["active"] = d.active;
            out["checked_iters"] = d.checkedIters;
            out["all_realizable"] = d.allRealizable;
            out["min_margin"] = d.minMargin;
            out["min_margin_iter"] = d.minMarginIter;
            out["min_margin_cell"] = d.minMarginCell;
            out["max_violation"] = d.maxViolation;
            out["max_violation_iter"] = d.maxViolationIter;
            out["max_violation_cell"] = d.maxViolationCell;
            out["max_db"] = d.maxDb;
            out["max_dq"] = d.maxDq;
            return out;
        });

    py::class_<DBNSObservation>(m, "DBNSObservation")
        .def(py::init<const DBNSSolver &, const ReferenceState &>(), py::arg("solver"),
             py::arg("ref"), py::keep_alive<1, 2>())
        .def("wall", &dbnsWall, py::arg("patch"), py::arg("wall_temp"))
        .def("wall_profile", &dbnsWallProfile, py::arg("patch"), py::arg("wall_temps"),
             py::arg("fallback"));

    // Realizability projection (also reused by the Track B Python layer).
    m.def("project_reynolds_stress", &dbnsProjectStress, py::arg("xx"), py::arg("yy"),
          py::arg("zz"), py::arg("xy"), py::arg("xz") = 0.0, py::arg("yz") = 0.0,
          "Project a Reynolds-stress tensor into the realizable (barycentric) set.");

    m.def(
        "odd_even_energy_ratio",
        [](const Mesh &mesh, const std::vector<double> &values) {
            if ((int)values.size() != mesh.nCells()) {
                throw std::invalid_argument(
                    "odd_even_energy_ratio requires exactly one value per cell");
            }
            ScalarField phi(mesh, "probe");
            for (int ci = 0; ci < mesh.nCells(); ++ci)
                phi[ci] = values[ci];
            return oddEvenEnergyRatio(mesh, phi);
        },
        py::arg("mesh"), py::arg("values"),
        "Checkerboard energy ratio of a cell field (companion diagnostic to "
        "SolverSettings.legacy_rhie_chow_gate).");
}
