# Tests of the radiation coupling: the heat sources of a traced domain in the order
# of the flow solver, against the equilibrium solve of the ray solver.

# the divided house outline at one cell size, as a flow mesh
function radiation_test_mesh(cell_size)
    outline = [0.0 0.0; 2.0 0.0; 2.0 1.0; 1.0 2.0; 0.0 2.0]
    blocks = block_mesh(outline; cell_size = cell_size)
    fine = refine_mesh(blocks.points, blocks.cells, blocks.divisions)
    return flow_mesh(fine.points, fine.cells; parents = fine.parents)
end

# a traced and smoothed domain on the mesh, with its coupling
function radiation_test_case(mesh; kappa, sigma_s, epsilon)
    domain = RadiativeFlow._radiation_domain(mesh; kappa = kappa, sigma_s = sigma_s,
                                             epsilon = epsilon)
    n_elements = domain.n_wall_elements + domain.n_volume_elements
    domain(2000 * n_elements; method = :pathlength, verbose = false)
    smooth!(domain; verbose = false)
    coupling = RadiativeFlow._radiation_coupling(mesh, domain)
    return domain, coupling
end

# The four checks of a coupling, each relative to the size of what it compares:
# the sum of the sources, the sources of an isothermal enclosure, the difference
# to the sources of the ray solver's own solve, and the Jacobian against a central
# difference
function radiation_checks(mesh, domain, coupling)
    n_walls = domain.n_wall_elements
    n_values = n_walls + domain.n_volume_elements
    cloud = RadiativeFlow._value_points(mesh)
    T = 800 .+ 300 .* cloud[:, 1] .+ 100 .* cloud[:, 2] .^ 2
    Q = RadiativeFlow._radiation_source(coupling, T)
    scale = maximum(abs, Q)
    total = abs(sum(Q)) / scale

    uniform = RadiativeFlow._radiation_source(coupling, fill(1000.0, n_values))
    isothermal = maximum(abs, uniform) / maximum(coupling.emission .* 1000.0^4)

    T_domain = T[coupling.order]
    setConditions!(domain; T_in_w = T_domain[1:n_walls],
                   T_in_g = T_domain[n_walls+1:end])
    solveEquilibrium!(domain, domain.F_smooth; verbose = false)
    solver = maximum(abs, domain.Q .- Q[coupling.order]) / scale

    J = RadiativeFlow._radiation_jacobian(coupling, T)
    dT = sin.(1:n_values)
    difference = (RadiativeFlow._radiation_source(coupling, T .+ 1e-3 .* dT) .-
                  RadiativeFlow._radiation_source(coupling, T .- 1e-3 .* dT)) ./ 2e-3
    jacobian = maximum(abs, J * dT .- difference) / maximum(abs, J * dT)
    return (; total, isothermal, solver, jacobian)
end

@testset "radiation" begin
    mesh = radiation_test_mesh(0.2)
    n_cells = size(mesh.cells, 1)
    n_walls = length(mesh.wall_edges)

    println("  radiation: the domain on the flow mesh")
    @testset "domain on the flow mesh" begin
        domain = RadiativeFlow._radiation_domain(mesh; kappa = 0.5)
        parents = elementParents(domain)
        @test domain.n_volume_elements == n_cells
        @test domain.n_wall_elements == n_walls
        @test sort(parents[1:n_walls]) == 1:n_walls
        @test sort(parents[n_walls+1:end]) == 1:n_cells
        # a domain that has not been traced has no exchange factors to couple
        @test_throws ErrorException RadiativeFlow._radiation_coupling(mesh, domain)
    end

    cases = (("black walls, no scattering", (kappa = 0.5, sigma_s = 0.0, epsilon = 1.0)),
             ("grey walls, scattering", (kappa = 0.5, sigma_s = 0.3, epsilon = 0.7)))
    for (name, properties) in cases
        println("  radiation: ", name)
        @testset "$name" begin
            domain, coupling = radiation_test_case(mesh; properties...)
            checks = radiation_checks(mesh, domain, coupling)
            println("    sum of the sources:   ", checks.total)
            println("    isothermal sources:   ", checks.isothermal)
            println("    against the solver:   ", checks.solver)
            println("    Jacobian:             ", checks.jacobian)

            @test size(coupling.exchange) == (n_cells + n_walls, n_cells + n_walls)
            @test sort(coupling.order) == 1:n_cells+n_walls
            @test all(coupling.emission .>= 0)
            @test checks.total < 1e-12
            @test checks.isothermal < 1e-12
            @test checks.solver < 1e-12
            @test checks.jacobian < 1e-8

            # a mesh with other cells than the domain is refused
            other_mesh = radiation_test_mesh(0.1)
            @test_throws ErrorException RadiativeFlow._radiation_coupling(other_mesh,
                                                                          domain)
        end
    end
end