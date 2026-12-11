# Tests of the energy equation and its steady solution. The bump, the house mesh
# and the circulation come from test_diffusion.jl and test_convection.jl, and the
# traced radiation case from test_radiation.jl, which all run first.

# the wall temperatures of the cases with radiation [K], from the wall midpoints
function energy_wall_temperatures(mesh)
    mid = mesh.edge_midpoints[mesh.wall_edges, :]
    return 800 .+ 300 .* mid[:, 1] .+ 100 .* mid[:, 2] .^ 2
end

# Checks of a steady solution: the heat that enters at every wall [W/m], the
# largest residual of the rows that balance heat relative to the largest wall heat,
# and the sum of the wall heats and the cell sources relative to the sum of the
# sizes of the wall heats
function energy_checks(mesh, equation, result, sources)
    heat = RadiativeFlow._wall_heat_flows(mesh, equation, result.solution)
    R = RadiativeFlow._energy_residual(equation, result.solution)
    residual = maximum(abs, R[equation.radiating]) / maximum(abs, heat)
    balance = abs(sum(heat) + sum(sources)) / sum(abs, heat)
    return (; heat, residual, balance)
end

# the Jacobian of the residual against a central difference, relative to its size
function energy_jacobian_error(equation, T)
    dT = sin.(1:length(T))
    J = RadiativeFlow._energy_jacobian(equation, T)
    difference = (RadiativeFlow._energy_residual(equation, T .+ 1e-3 .* dT) .-
                  RadiativeFlow._energy_residual(equation, T .- 1e-3 .* dT)) ./ 2e-3
    return maximum(abs, J * dT .- difference) / maximum(abs, J * dT)
end

@testset "energy" begin
    println("  energy: a linear field with mixed walls")
    @testset "linear field" begin
        mesh = house_mesh(0.1)
        n_cells = size(mesh.cells, 1)
        n_walls = length(mesh.wall_edges)
        k = 0.5
        cloud = RadiativeFlow._value_points(mesh)
        T_exact = 1000 .+ 20 .* cloud[:, 1] .- 30 .* cloud[:, 2]
        normals = mesh.edge_normals[mesh.wall_edges, :]
        lengths = mesh.edge_lengths[mesh.wall_edges]
        # every other wall is set by the heat flux of the field, the rest by its
        # temperature
        flux_walls = isodd.(1:n_walls)
        kinds = ifelse.(flux_walls, :heat_flux, :temperature)
        flux = k .* (20 .* normals[:, 1] .- 30 .* normals[:, 2])
        wall_values = ifelse.(flux_walls, flux, T_exact[n_cells+1:end])
        equation = RadiativeFlow._energy_equation(mesh; conductivity = k,
                                                  wall_kinds = kinds,
                                                  wall_values = wall_values)
        at_exact = maximum(abs, RadiativeFlow._energy_residual(equation, T_exact))
        result = RadiativeFlow._solve_steady(equation)
        checks = energy_checks(mesh, equation, result, zeros(n_cells))
        error = maximum(abs, result.solution .- T_exact)
        heat_error = maximum(abs, checks.heat .- flux .* lengths)
        println("    residual at the field: ", at_exact, ", error: ", error, " K")
        println("    wall heat error: ", heat_error, ", balance: ", checks.balance)

        @test equation isa RadiativeFlow.EnergyEquation{Float64}
        @test RadiativeFlow._energy_jacobian(equation, T_exact) isa SparseMatrixCSC
        @test equation.radiating == vcat(fill(true, n_cells), flux_walls)
        @test at_exact < 1e-10
        @test result.converged
        @test result.iterations == 2
        @test error < 1e-10
        @test heat_error < 1e-10
        @test checks.balance < 1e-11

        given = RadiativeFlow._solve_steady(equation; start = fill(500, n_cells + n_walls))
        @test given.converged
        @test maximum(abs, given.solution .- T_exact) < 1e-10
    end

    println("  energy: convection and conduction, against a manufactured solution")
    @testset "manufactured solution" begin
        bump = (T0 = 1000.0, dT = 500.0, a = 2.0, xc = 0.8, yc = 0.9)
        k = 1.0
        cp = 1000.0
        mesh = house_mesh(0.1)
        n_cells = size(mesh.cells, 1)
        cloud = RadiativeFlow._value_points(mesh)
        T_exact = [bump_temperature(cloud[i, 1], cloud[i, 2], bump) for i in axes(cloud, 1)]
        stream = circulation(house_outline(), 0.01)
        mdot = circulation_flows(mesh, stream)
        exact = -k .* exact_normal_gradients(mesh, bump) .+
                exact_convected_flows(mesh, cp, bump, stream)
        sources = RadiativeFlow._cell_balance_matrix(mesh) * exact
        common = (conductivity = k, wall_values = T_exact[n_cells+1:end],
                  sources = sources, mass_flows = mdot, heat_capacity = cp)

        rms = zeros(2)                                # reconstructed, then upwind
        for (i, scheme) in enumerate((:reconstructed, :upwind))
            equation = RadiativeFlow._energy_equation(mesh; common..., scheme = scheme)
            result = RadiativeFlow._solve_steady(equation)
            checks = energy_checks(mesh, equation, result, sources)
            err = (result.solution[1:n_cells] .- T_exact[1:n_cells]) ./ bump.dT
            rms[i] = sqrt(sum(mesh.cell_areas .* err .^ 2) / sum(mesh.cell_areas))
            println("    ", scheme, ": rms ", rms[i], ", residual ", checks.residual,
                    ", balance ", checks.balance)

            @test result.converged
            @test result.iterations == 2
            @test checks.residual < 1e-10
            @test checks.balance < 1e-10
        end
        # the errors of the convection test on the same mesh, with a margin
        @test rms[1] < 4e-3
        @test rms[1] < rms[2] < 6e-2
    end

    println("  energy: tracing a domain with grey walls and scattering")
    mesh = radiation_test_mesh(0.2)
    n_cells = size(mesh.cells, 1)
    n_walls = length(mesh.wall_edges)
    domain, coupling = radiation_test_case(mesh; kappa = 0.5, sigma_s = 0.3,
                                           epsilon = 0.7)
    T_walls = energy_wall_temperatures(mesh)
    mdot = circulation_flows(mesh, circulation(house_outline(), 0.01))

    println("  energy: radiation alone, against the equilibrium of the ray solver")
    @testset "radiative equilibrium" begin
        equation = RadiativeFlow._energy_equation(mesh; conductivity = 0.0,
                                                  wall_values = T_walls,
                                                  radiation = coupling)
        result = RadiativeFlow._solve_steady(equation)
        # the same walls in the order of the domain, with the cells left unknown
        wall_order = coupling.order[1:n_walls] .- n_cells
        setConditions!(domain; T_in_w = T_walls[wall_order], T_in_g = -1.0, q_in_g = 0.0)
        solveEquilibrium!(domain, domain.F_smooth; verbose = false)
        difference = maximum(abs, result.solution[coupling.order] .- domain.T) /
                     maximum(T_walls)
        println("    iterations: ", result.iterations, ", steps: ", result.steps)
        println("    against the solver: ", difference)

        @test RadiativeFlow._energy_jacobian(equation, result.solution) isa Matrix
        @test result.converged
        @test difference < 1e-12
    end

    println("  energy: an isothermal enclosure with flow")
    @testset "isothermal enclosure" begin
        equation = RadiativeFlow._energy_equation(mesh; conductivity = 10.0,
                                                  wall_values = fill(1000.0, n_walls),
                                                  mass_flows = mdot,
                                                  heat_capacity = 1000.0,
                                                  radiation = coupling)
        result = RadiativeFlow._solve_steady(equation)
        heat = RadiativeFlow._wall_heat_flows(mesh, equation, result.solution)
        emitted = maximum(coupling.emission .* 1000.0^4)
        println("    largest deviation: ", maximum(abs, result.solution .- 1000), " K",
                ", largest wall heat: ", maximum(abs, heat) / emitted)

        @test result.converged
        @test result.iterations == 1
        @test maximum(abs, result.solution .- 1000) < 1e-8
        @test maximum(abs, heat) / emitted < 1e-10
    end

    # the walls that face down are adiabatic in the last case
    floor = mesh.edge_normals[mesh.wall_edges, 2] .< -0.5
    floor_kinds = ifelse.(floor, :heat_flux, :temperature)
    floor_values = ifelse.(floor, 0.0, T_walls)
    cases = (("conduction and radiation",
              (conductivity = 10.0, wall_values = T_walls, radiation = coupling)),
             ("conduction, convection and radiation",
              (conductivity = 10.0, wall_values = T_walls, radiation = coupling,
               mass_flows = mdot, heat_capacity = 1000.0)),
             ("the same with an adiabatic floor",
              (conductivity = 10.0, wall_values = floor_values, radiation = coupling,
               mass_flows = mdot, heat_capacity = 1000.0, wall_kinds = floor_kinds)))
    for (name, settings) in cases
        println("  energy: ", name)
        @testset "$name" begin
            equation = RadiativeFlow._energy_equation(mesh; settings...)
            result = RadiativeFlow._solve_steady(equation)
            checks = energy_checks(mesh, equation, result, zeros(n_cells))
            shifted = result.solution .+ 50 .* sin.(1:n_cells+n_walls)
            jacobian = energy_jacobian_error(equation, shifted)
            closed = equation.radiating[n_cells+1:end]
            println("    iterations: ", result.iterations, ", steps: ", result.steps)
            println("    cells from ", minimum(result.solution[1:n_cells]), " to ",
                    maximum(result.solution[1:n_cells]), " K, walls from ",
                    minimum(result.solution[n_cells+1:end]), " to ",
                    maximum(result.solution[n_cells+1:end]), " K")
            println("    residual: ", checks.residual, ", balance: ", checks.balance,
                    ", Jacobian: ", jacobian)

            @test result.converged
            @test result.iterations <= 8
            # quadratic convergence: the step before the last is far below the
            # square of the one before it
            @test result.steps[end-1] < 1e-2 * result.steps[end-2]^2
            @test checks.residual < 1e-12
            @test checks.balance < 1e-12
            @test jacobian < 1e-8
            if any(closed)
                @test maximum(abs, checks.heat[closed]) / maximum(abs, checks.heat) < 1e-10
            end
        end
    end

    println("  energy: refused input")
    @testset "refused input" begin
        other_mesh = house_mesh(0.1)
        other_walls = length(other_mesh.wall_edges)
        C = RadiativeFlow._edge_difference_matrix(mesh)
        # mass flows that cross the walls
        through = C * (sin.(3 .* mesh.points[:, 1]) .* cos.(2 .* mesh.points[:, 2]))
        refused = ((conductivity = -1.0, wall_values = T_walls),
                   (conductivity = 1.0, wall_values = T_walls[2:end]),
                   (conductivity = 1.0, wall_values = T_walls, sources = zeros(3)),
                   (conductivity = 1.0, wall_values = T_walls,
                    wall_kinds = fill(:insulated, n_walls)),
                   (conductivity = 1.0, wall_values = T_walls, mass_flows = mdot),
                   (conductivity = 1.0, wall_values = zeros(n_walls), mass_flows = through,
                    heat_capacity = 1000.0, wall_kinds = fill(:heat_flux, n_walls)))
        for settings in refused
            @test_throws ArgumentError RadiativeFlow._energy_equation(mesh; settings...)
        end
        @test_throws ArgumentError RadiativeFlow._energy_equation(
            other_mesh; conductivity = 1.0, wall_values = zeros(other_walls),
            radiation = coupling)

        insulated = RadiativeFlow._energy_equation(mesh; conductivity = 1.0,
                                                   wall_values = zeros(n_walls),
                                                   wall_kinds = fill(:heat_flux, n_walls))
        @test_throws ArgumentError RadiativeFlow._solve_steady(insulated)
        set = RadiativeFlow._energy_equation(mesh; conductivity = 1.0,
                                             wall_values = T_walls)
        @test_throws ArgumentError RadiativeFlow._solve_steady(set; start = zeros(3))
    end
end