# Tests of the convection operators: the edge-difference matrix for the mass flows
# and the face-value matrix, alone and together with conduction. The bump, its exact
# normal gradients and the house mesh come from test_diffusion.jl, which runs first.

# the corners of the house outline, counter-clockwise
function house_outline()
    return [0.0 0.0; 2.0 0.0; 2.0 1.0; 1.0 2.0; 0.0 2.0]
end

# the wall lines of a counter-clockwise outline, each as a point on the line and the
# unit normal into the domain
function wall_lines(outline)
    n = size(outline, 1)
    lines = NTuple{4, Float64}[]
    for k in 1:n
        next = mod1(k + 1, n)
        dx = outline[next, 1] - outline[k, 1]
        dy = outline[next, 2] - outline[k, 2]
        len = hypot(dx, dy)
        push!(lines, (outline[k, 1], outline[k, 2], -dy / len, dx / len))
    end
    return lines
end

# the product of the distances to all wall lines at (x, y), and its gradient
function distance_product(x, y, lines)
    n = length(lines)
    d = [(x - line[1]) * line[3] + (y - line[2]) * line[4] for line in lines]
    gx = 0.0
    gy = 0.0
    for i in 1:n
        rest = 1.0                                    # product of the other distances
        for j in 1:n
            if j != i
                rest *= d[j]
            end
        end
        gx += lines[i][3] * rest
        gy += lines[i][4] * rest
    end
    return prod(d), gx, gy
end

# A closed circulation: the mass streamfunction is psi0 [kg/(m s)] at the mean of
# the corners of the outline and falls to zero on every wall
function circulation(outline, psi0)
    lines = wall_lines(outline)
    xc = sum(outline[:, 1]) / size(outline, 1)
    yc = sum(outline[:, 2]) / size(outline, 1)
    centre_value, gx, gy = distance_product(xc, yc, lines)
    return (; psi0, lines, centre_value)
end

# the streamfunction of a circulation at (x, y)
function stream_value(x, y, stream)
    value, gx, gy = distance_product(x, y, stream.lines)
    return stream.psi0 * value / stream.centre_value
end

# the gradient of the streamfunction of a circulation at (x, y)
function stream_gradient(x, y, stream)
    value, gx, gy = distance_product(x, y, stream.lines)
    return stream.psi0 * gx / stream.centre_value, stream.psi0 * gy / stream.centre_value
end

# The mass flow of a circulation through every edge, out of its owner [kg/(m s)].
# The streamfunction is set to exactly zero at the wall points, so the walls are
# closed without any rounding.
function circulation_flows(mesh, stream)
    psi = [stream_value(mesh.points[p, 1], mesh.points[p, 2], stream)
           for p in axes(mesh.points, 1)]
    for e in mesh.wall_edges
        psi[mesh.edge_points[e, 1]] = 0.0
        psi[mesh.edge_points[e, 2]] = 0.0
    end
    return RadiativeFlow._edge_difference_matrix(mesh) * psi
end

# The exact heat flow convected through every edge, out of its owner [W/m]: the
# integral of cp T d(psi) along the edge, by five-point Gauss quadrature
function exact_convected_flows(mesh, cp, bump, stream)
    nodes = (0.0, -0.5384693101056831, 0.5384693101056831, -0.9061798459386640,
             0.9061798459386640)
    weights = (0.5688888888888889, 0.4786286704993665, 0.4786286704993665,
               0.2369268850561891, 0.2369268850561891)
    result = zeros(length(mesh.edge_owner))
    for e in eachindex(result)
        xa = mesh.points[mesh.edge_points[e, 1], 1]
        ya = mesh.points[mesh.edge_points[e, 1], 2]
        dx = mesh.points[mesh.edge_points[e, 2], 1] - xa
        dy = mesh.points[mesh.edge_points[e, 2], 2] - ya
        total = 0.0
        for q in 1:5
            t = (1 + nodes[q]) / 2                    # position along the edge, 0 to 1
            x = xa + t * dx
            y = ya + t * dy
            gx, gy = stream_gradient(x, y, stream)
            total += weights[q] / 2 * (gx * dx + gy * dy) * bump_temperature(x, y, bump)
        end
        result[e] = cp * total
    end
    return result
end

# the largest cell Peclet number: convection over conduction between two cells
function cell_peclet(mesh, mass_flows, cp, k)
    largest = 0.0
    for e in eachindex(mesh.edge_owner)
        if mesh.edge_neighbour[e] > 0
            owner = mesh.edge_owner[e]
            neighbour = mesh.edge_neighbour[e]
            dx = mesh.cell_centroids[neighbour, 1] - mesh.cell_centroids[owner, 1]
            dy = mesh.cell_centroids[neighbour, 2] - mesh.cell_centroids[owner, 2]
            dn = dx * mesh.edge_normals[e, 1] + dy * mesh.edge_normals[e, 2]
            ratio = cp * abs(mass_flows[e]) * dn / (k * mesh.edge_lengths[e])
            largest = max(largest, ratio)
        end
    end
    return largest
end

# whether an upwind face-value matrix follows the wall rule for the mass flows: the
# wall value where the flow enters, the owner's value elsewhere
function wall_rule_holds(mesh, F, mass_flows)
    n_cells = size(mesh.cells, 1)
    holds = true
    for (k, e) in enumerate(mesh.wall_edges)
        if mass_flows[e] < 0
            holds = holds && F[e, n_cells + k] == 1
        else
            holds = holds && F[e, mesh.edge_owner[e]] == 1
        end
    end
    return holds
end

# whether a face-value matrix carries the wall value alone, and unchanged, through
# every wall edge where the flow enters
function wall_inflow_untouched(mesh, F, mass_flows)
    n_cells = size(mesh.cells, 1)
    holds = true
    for (k, e) in enumerate(mesh.wall_edges)
        if mass_flows[e] < 0
            holds = holds && F[e, n_cells + k] == 1 && sum(abs, F[e, :]) == 1
        end
    end
    return holds
end

# Convection with conduction on the house outline at one cell size, for a closed
# circulation of psi0 [kg/(m s)], the conductivity k [W/(m K)] and the heat capacity
# cp [J/(kg K)]. The walls have the temperature of the bump and every cell has its
# exact heat source, so the exact solution is the bump. Returns the largest cell
# Peclet number, the largest mass defect of a cell and the largest wall flow, both
# relative to the largest mass flow, the largest energy defect of a cell relative
# to the largest edge flow, and the rms error of the cell temperatures relative to
# dT with upwind and with reconstructed face values.
function convection_errors(cell_size, k, cp, psi0, bump)
    mesh = house_mesh(cell_size)
    n_cells = size(mesh.cells, 1)
    n_walls = length(mesh.wall_edges)
    cloud = RadiativeFlow._value_points(mesh)
    Gx, Gy = RadiativeFlow._value_gradients(mesh)
    balance = RadiativeFlow._cell_balance_matrix(mesh)
    # the conducted heat flow through every edge, out of its owner [W/m]
    conduction = -k * RadiativeFlow._normal_gradient_matrix(mesh, Gx, Gy)

    stream = circulation(house_outline(), psi0)
    mdot = circulation_flows(mesh, stream)
    mass_defect = maximum(abs, balance * mdot) / maximum(abs, mdot)
    wall_flow = maximum(abs, mdot[mesh.wall_edges]) / maximum(abs, mdot)

    exact = -k .* exact_normal_gradients(mesh, bump) .+
            exact_convected_flows(mesh, cp, bump, stream)
    source = balance * exact
    T_exact = [bump_temperature(cloud[i, 1], cloud[i, 2], bump) for i in axes(cloud, 1)]
    walls = n_cells+1:n_cells+n_walls
    pick = sparse(1:n_walls, walls, ones(n_walls), n_walls, n_cells + n_walls)

    rms = zeros(2)                                    # upwind, then reconstructed
    energy_defect = 0.0
    for (i, scheme) in enumerate((:upwind, :reconstructed))
        face = RadiativeFlow._face_value_matrix(mesh, Gx, Gy, mdot; scheme = scheme)
        total = conduction + spdiagm(cp .* mdot) * face
        # the balance of every cell, then the temperature of every wall
        T = vcat(balance * total, pick) \ vcat(source, T_exact[walls])
        flows = total * T
        defect = maximum(abs, balance * flows .- source) / maximum(abs, flows)
        energy_defect = max(energy_defect, defect)
        err = (T[1:n_cells] .- T_exact[1:n_cells]) ./ bump.dT
        rms[i] = sqrt(sum(mesh.cell_areas .* err .^ 2) / sum(mesh.cell_areas))
    end
    return (; n_cells, peclet = cell_peclet(mesh, mdot, cp, k), mass_defect, wall_flow,
            energy_defect, rms_upwind = rms[1], rms_reconstructed = rms[2])
end

@testset "convection" begin
    println("  convection: mass flows and face values")
    @testset "operators" begin
        mesh = house_mesh(0.1)
        n_cells = size(mesh.cells, 1)
        n_edges = length(mesh.edge_owner)
        n_points = size(mesh.points, 1)
        n_values = n_cells + length(mesh.wall_edges)
        cloud = RadiativeFlow._value_points(mesh)
        Gx, Gy = RadiativeFlow._value_gradients(mesh)
        C = RadiativeFlow._edge_difference_matrix(mesh)
        B = RadiativeFlow._cell_balance_matrix(mesh)
        # a streamfunction that varies along the walls, so mass enters and leaves
        psi = sin.(3 .* mesh.points[:, 1]) .* cos.(2 .* mesh.points[:, 2])
        mdot = C * psi
        wall_flows = mdot[mesh.wall_edges]
        upwind = RadiativeFlow._face_value_matrix(mesh, Gx, Gy, mdot)
        reconstructed = RadiativeFlow._face_value_matrix(mesh, Gx, Gy, mdot;
                                                         scheme = :reconstructed)

        @test size(C) == (n_edges, n_points)
        @test maximum(abs, B * C) == 0
        @test maximum(abs, C * ones(n_points)) == 0
        @test maximum(abs, B * mdot) / maximum(abs, mdot) < 1e-12

        @test size(upwind) == (n_edges, n_values)
        @test size(reconstructed) == (n_edges, n_values)
        @test maximum(abs, sum(upwind; dims = 2) .- 1) == 0
        @test maximum(abs, sum(reconstructed; dims = 2) .- 1) < 1e-12

        @test count(<(0), wall_flows) > 0
        @test count(>(0), wall_flows) > 0
        @test wall_rule_holds(mesh, upwind, mdot)
        @test !wall_rule_holds(mesh, upwind, -mdot)
        @test wall_inflow_untouched(mesh, upwind, mdot)
        @test wall_inflow_untouched(mesh, reconstructed, mdot)

        linear = 2 .+ 3 .* cloud[:, 1] .- cloud[:, 2]
        at_edges = 2 .+ 3 .* mesh.edge_midpoints[:, 1] .- mesh.edge_midpoints[:, 2]
        @test maximum(abs, upwind * linear .- at_edges) > 1e-3
        @test maximum(abs, reconstructed * linear .- at_edges) < 1e-10
        carried = mdot .* (reconstructed * ones(n_values))
        @test maximum(abs, B * carried) / maximum(abs, mdot) < 1e-12

        still = RadiativeFlow._face_value_matrix(mesh, Gx, Gy, zeros(n_edges))
        @test still == sparse(1:n_edges, mesh.edge_owner, ones(n_edges), n_edges, n_values)

        short = mdot[2:end]
        small = Gy[1:10, 1:10]
        @test_throws ArgumentError RadiativeFlow._face_value_matrix(mesh, Gx, Gy, short)
        @test_throws ArgumentError RadiativeFlow._face_value_matrix(mesh, Gx, small, mdot)
        @test_throws ArgumentError RadiativeFlow._face_value_matrix(mesh, Gx, Gy, mdot;
                                                                    scheme = :central)
    end

    println("  convection: with conduction, against a manufactured solution")
    @testset "manufactured solution" begin
        bump = (T0 = 1000.0, dT = 500.0, a = 2.0, xc = 0.8, yc = 0.9)
        k = 1.0
        cp = 1000.0
        # The weak circulation has cell Peclet numbers of a few, where both schemes
        # converge at their orders. The strong one has cell Peclet numbers of
        # hundreds, where the false diffusion of the upwind scheme swamps the
        # conduction and its error does not fall on these meshes.
        cases = ((psi0 = 0.01, resolved = true), (psi0 = 1.0, resolved = false))
        for case in cases
            println("    circulation: ", case.psi0, " kg/(m s)")
            results = [convection_errors(cell_size, k, cp, case.psi0, bump)
                       for cell_size in (0.2, 0.1, 0.05)]
            for r in results
                println("      cells: ", r.n_cells, ", cell Pe: ", r.peclet,
                        ", mass defect: ", r.mass_defect, ", energy defect: ",
                        r.energy_defect)
                println("        rms upwind: ", r.rms_upwind, ", rms reconstructed: ",
                        r.rms_reconstructed)
            end
            orders_upwind = [log2(results[i].rms_upwind / results[i+1].rms_upwind)
                             for i in 1:2]
            orders_reconstructed = [log2(results[i].rms_reconstructed /
                                         results[i+1].rms_reconstructed) for i in 1:2]
            println("      orders upwind: ", orders_upwind)
            println("      orders reconstructed: ", orders_reconstructed)

            @test all(r.mass_defect < 1e-12 for r in results)
            @test all(r.wall_flow == 0 for r in results)
            @test all(r.energy_defect < 1e-12 for r in results)
            @test all(r.rms_reconstructed < r.rms_upwind for r in results)
            @test results[1].rms_reconstructed > results[2].rms_reconstructed >
                  results[3].rms_reconstructed
            if case.resolved
                @test all(orders_upwind .> 0.6)
                @test all(orders_reconstructed .> 1.8)
            end
        end
    end
end