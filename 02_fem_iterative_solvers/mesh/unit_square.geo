// Unit square for the 2D Laplace (steady heat conduction) problem, meshed with quadrilaterals.
// Same geometry as built in the Gmsh GUI: 4 points with element size 1.0, 4 lines, one plane
// surface, and a physical surface so that only the 2D elements are written to the .msh file.
// Boundary temperatures are applied later by fem.c: bottom and left = 0, top and right = 1.
Point(1) = {0, 0, 0, 1.0};
Point(2) = {1, 0, 0, 1.0};
Point(3) = {1, 1, 0, 1.0};
Point(4) = {0, 1, 0, 1.0};
Line(1) = {1, 2};
Line(2) = {2, 3};
Line(3) = {3, 4};
Line(4) = {4, 1};
Line Loop(5) = {1, 2, 3, 4};
Plane Surface(6) = {5};
Physical Surface(7) = {6};
Recombine Surface{6};       // combine the triangles into quadrilaterals (fem.c needs 4-node elements)
