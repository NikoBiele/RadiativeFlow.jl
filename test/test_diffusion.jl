# Tests of the diffusion operator: the normal-gradient matrix with the cell balance.

# a Runge-type bump: T = T0 + dT / (1 + a r^2), with r measured from (xc, yc)
function bump_temperature(x, y, bump)
    r2 = (x - bump.xc)^2 + (y - bump.yc)^2
    return bump.T0 + bump.dT / (1 + bump.a * r2)
end

# the gradient of the bump
function bump_gradient(x, y, bump)
    r2 = (x - bump.xc)^2 + (y - bump.yc)^2
    factor = -2 * bump.a * bump.dT / (1 + bump.a * r2)^2
    return factor * (x - bump.xc), factor * (y - bump.yc)
end

# The exact normal gradient of the bump integrated along every edge [K], out of the
# edge's owner, by five-point Gauss quadrature
function exact_normal_gradients(mesh, bump)
    nodes = (0.0, -0.5384693101056831, 0.5384693101056831, -0.9061798459386640,
             0.9061798459386640)
    weights = (0.5688888888888889, 0.4786286704993665, 0.4786286704993665,
               0.2369268850561891, 0.2369268850561891)
    result = zeros(length(mesh.edge_owner))
    for e in eachindex(result)
        xa = mesh.points[mesh.edge_points[e, 1], 1]
        ya = mesh.points[mesh.edge_points[e, 1], 2]
        xb = mesh.points[mesh.edge_points[e, 2], 1]
        yb = mesh.points[mesh.edge_points[e, 2], 2]
        total = 0.0
        for q in 1:5
            t = (1 + nodes[q]) / 2                    # position along the edge, 0 to 1
            gx, gy = bump_gradient(xa + t * (xb - xa), ya + t * (yb - ya), bump)
            normal_part = gx * mesh.edge_normals[e, 1] + gy * mesh.edge_normals[e, 2]
            total += weights[q] / 2 * normal_part
        end
        result[e] = mesh.edge_lengths[e] * total
    end
    return result
end

# the divided house outline at one cell size, as a flow mesh
function house_mesh(cell_size)
    outline = [0.0 0.0; 2.0 0.0; 2.0 1.0; 1.0 2.0; 0.0 2.0]
    blocks = block_mesh(outline; cell_size = cell_size)
    fine = refine_mesh(blocks.points, blocks.cells, blocks.divisions)
    return flow_mesh(fine.points, fine.cells; parents = fine.parents)
end

# Conduction with the conductivity k [W/(m K)] on the house outline at one cell
# size. The walls have the temperature of the bump and every cell has its exact
# heat source, so the exact solution is the bump. Returns the rms and the largest
# error of the cell temperatures relative to dT, and the largest cell defect
# relative to the largest edge flow.
function conduction_errors(cell_size, k, bump)
    mesh = house_mesh(cell_size)
    n_cells = size(mesh.cells, 1)
    n_walls = length(mesh.wall_edges)
    cloud = RadiativeFlow._value_points(mesh)
    Gx, Gy = RadiativeFlow._value_gradients(mesh)
    # the heat flow through every edge, out of its owner [W/m]
    flow = -k * RadiativeFlow._normal_gradient_matrix(mesh, Gx, Gy)
    balance = RadiativeFlow._cell_balance_matrix(mesh)

    source = balance * (-k .* exact_normal_gradients(mesh, bump))
    T_exact = [bump_temperature(cloud[i, 1], cloud[i, 2], bump) for i in axes(cloud, 1)]
    walls = n_cells+1:n_cells+n_walls
    pick = sparse(1:n_walls, walls, ones(n_walls), n_walls, n_cells + n_walls)
    # the balance of every cell, then the temperature of every wall
    T = vcat(balance * flow, pick) \ vcat(source, T_exact[walls])

    flows = flow * T
    defect = maximum(abs, balance * flows .- source) / maximum(abs, flows)
    err = (T[1:n_cells] .- T_exact[1:n_cells]) ./ bump.dT
    rms = sqrt(sum(mesh.cell_areas .* err .^ 2) / sum(mesh.cell_areas))
    return (; n_cells, rms, largest = maximum(abs, err), defect)
end

@testset "diffusion" begin
    println("  diffusion: a linear field")
    @testset "linear field" begin
        mesh = house_mesh(0.1)
        cloud = RadiativeFlow._value_points(mesh)
        Gx, Gy = RadiativeFlow._value_gradients(mesh)
        A = RadiativeFlow._normal_gradient_matrix(mesh, Gx, Gy)
        B = RadiativeFlow._cell_balance_matrix(mesh)
        n_values = size(mesh.cells, 1) + length(mesh.wall_edges)
        linear = 2 .* cloud[:, 1] .- 3 .* cloud[:, 2] .+ 1
        exact = mesh.edge_lengths .*
                (2 .* mesh.edge_normals[:, 1] .- 3 .* mesh.edge_normals[:, 2])

        @test size(cloud) == (n_values, 2)
        @test size(A) == (length(mesh.edge_owner), n_values)
        @test size(B) == (size(mesh.cells, 1), length(mesh.edge_owner))
        @test maximum(abs, A * linear .- exact) < 1e-10
        @test maximum(abs, B * (A * linear)) < 1e-10
        @test maximum(abs, A * ones(n_values)) < 1e-10
        @test_throws ErrorException RadiativeFlow._normal_gradient_matrix(mesh, Gx,
                                                                          Gy[1:10, 1:10])
    end

    println("  diffusion: conduction with a manufactured solution")
    @testset "manufactured solution" begin
        bump = (T0 = 1000.0, dT = 500.0, a = 2.0, xc = 0.8, yc = 0.9)
        results = [conduction_errors(cell_size, 0.5, bump)
                   for cell_size in (0.2, 0.1, 0.05)]
        for r in results
            println("    cells: ", r.n_cells, ", rms: ", r.rms, ", largest: ", r.largest,
                    ", defect: ", r.defect)
        end
        orders = [log2(results[i].rms / results[i+1].rms) for i in 1:2]
        println("    orders in rms: ", orders)

        @test all(r.defect < 1e-10 for r in results)
        @test results[1].rms > results[2].rms > results[3].rms
        @test all(orders .> 1.8)
    end
end