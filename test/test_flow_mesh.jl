# Tests of the flow mesh: the edge table and the geometry of cells and edges.

# area, centroid and perimeter of an outline, from absolute coordinates
function outline_measures(outline)
    n = size(outline, 1)
    twice_area = 0.0
    sum_x = 0.0
    sum_y = 0.0
    perimeter = 0.0
    for k in 1:n
        x1 = outline[k, 1]
        y1 = outline[k, 2]
        x2 = outline[mod1(k + 1, n), 1]
        y2 = outline[mod1(k + 1, n), 2]
        term = x1 * y2 - x2 * y1
        twice_area += term
        sum_x += (x1 + x2) * term
        sum_y += (y1 + y2) * term
        perimeter += hypot(x2 - x1, y2 - y1)
    end
    return twice_area / 2, sum_x / (3 * twice_area), sum_y / (3 * twice_area), perimeter
end

# largest sum of length times outward normal over the edges of one cell, which is
# zero for a closed cell
function largest_open_cell(mesh)
    closure = zeros(size(mesh.cells, 1), 2)
    for e in eachindex(mesh.edge_owner)
        for k in 1:2
            part = mesh.edge_lengths[e] * mesh.edge_normals[e, k]
            closure[mesh.edge_owner[e], k] += part
            if mesh.edge_neighbour[e] > 0
                closure[mesh.edge_neighbour[e], k] -= part
            end
        end
    end
    return maximum(abs, closure)
end

# smallest projection of the line from the owner's centroid to the neighbour's
# centroid on the edge normal, positive when every normal points from owner to
# neighbour
function smallest_projection(mesh)
    smallest = Inf
    for e in eachindex(mesh.edge_owner)
        neighbour = mesh.edge_neighbour[e]
        if neighbour > 0
            owner = mesh.edge_owner[e]
            dx = mesh.cell_centroids[neighbour, 1] - mesh.cell_centroids[owner, 1]
            dy = mesh.cell_centroids[neighbour, 2] - mesh.cell_centroids[owner, 2]
            projection = dx * mesh.edge_normals[e, 1] + dy * mesh.edge_normals[e, 2]
            smallest = min(smallest, projection)
        end
    end
    return smallest
end

@testset "flow mesh" begin
    println("  flow mesh: divided house outline")
    @testset "divided house outline" begin
        outline = [0.0 0.0; 2.0 0.0; 2.0 1.0; 1.0 2.0; 0.0 2.0]
        blocks = block_mesh(outline; cell_size = 0.1)
        fine = refine_mesh(blocks.points, blocks.cells, blocks.divisions)
        mesh = flow_mesh(fine.points, fine.cells; parents = fine.parents)
        area, cx, cy, perimeter = outline_measures(outline)
        total = sum(mesh.cell_areas)
        n_points = size(mesh.points, 1)
        n_edges = length(mesh.edge_owner)
        n_cells = size(mesh.cells, 1)

        @test mesh isa FlowMesh{Float64}
        @test n_cells == size(fine.cells, 1)
        @test mesh.parents == fine.parents
        @test count(==(3), mesh.cell_corners) > 0
        @test abs(total - area) < 1e-12
        @test abs(sum(mesh.cell_areas .* mesh.cell_centroids[:, 1]) / total - cx) < 1e-12
        @test abs(sum(mesh.cell_areas .* mesh.cell_centroids[:, 2]) / total - cy) < 1e-12
        @test abs(sum(mesh.edge_lengths[mesh.wall_edges]) - perimeter) < 1e-12
        @test largest_open_cell(mesh) < 1e-12
        @test smallest_projection(mesh) > 0
        @test n_points - n_edges + n_cells == 1
        @test all(mesh.edge_neighbour[mesh.wall_edges] .== 0)

        # every cell given clockwise is turned
        turned = flow_mesh(fine.points, reverse(fine.cells, dims = 2))
        @test maximum(abs, turned.cell_areas .- mesh.cell_areas) < 1e-14
        @test turned.parents == collect(1:n_cells)
    end

    println("  flow mesh: two triangles in a table of three columns")
    @testset "two triangles" begin
        points = [0.0 0.0; 1.0 0.0; 1.0 1.0; 0.0 1.0]
        mesh = flow_mesh(points, [1 2 3; 1 3 4])

        @test mesh.cells == [1 2 3 3; 1 3 4 4]
        @test mesh.cell_corners == [3, 3]
        @test mesh.cell_areas ≈ [0.5, 0.5]
        @test mesh.cell_centroids ≈ [2/3 1/3; 1/3 2/3]
        @test size(mesh.edge_points, 1) == 5
        @test mesh.wall_edges == [1, 2, 4, 5]
        @test mesh.edge_points[3, :] == [3, 1]
        @test mesh.edge_owner[3] == 1
        @test mesh.edge_neighbour[3] == 2
        @test mesh.edge_normals[3, :] ≈ [-1, 1] ./ sqrt(2)
        @test mesh.edge_midpoints[3, :] ≈ [0.5, 0.5]
        @test mesh.edge_lengths[3] ≈ sqrt(2)

        clockwise = flow_mesh(points, [3 2 1; 4 3 1])
        @test clockwise.cell_areas ≈ [0.5, 0.5]
    end

    println("  flow mesh: float types and refused tables")
    @testset "float types and refused tables" begin
        square = [0 0; 1 0; 1 1; 0 1]
        @test flow_mesh(square, [1 2 3 4]) isa FlowMesh{Float64}
        @test flow_mesh(Float32.(square), [1 2 3 4]) isa FlowMesh{Float32}

        # point 7 lies inside the edge between points 2 and 3: a hanging node
        points = [0.0 0.0; 1.0 0.0; 1.0 1.0; 0.0 1.0; 2.0 0.0; 2.0 1.0; 1.0 0.5; 2.0 0.5]
        cells = [1 2 3 4; 2 5 8 7; 7 8 6 3]
        @test_throws ErrorException flow_mesh(points, cells)

        @test_throws ErrorException flow_mesh(square, [1 2 3 4]; parents = [1, 1])
    end
end