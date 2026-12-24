#!/bin/bash
# Builds the three FEM systems used in the study: Gmsh mesh -> mshtofem.c -> fem.c -> Kmat.txt, Fvec.txt
#
# Needs Gmsh 3.0.6 (the version used in the course) and the course programs mshtofem.c and
# fem.c in this folder. Run from this folder:   bash make_fem_systems.sh
# Output: mesh1/, mesh2/, mesh3/, each with Kmat.txt (full matrix, one value per line) and Fvec.txt.
#
# My meshes were made in the Gmsh 3.0.6 GUI (Mesh -> 1D, 2D, Recombine 2D) with size factors 0.1, 0.0312
# and 0.012, giving 142, 1,340 and 9,186 nodes. Meshing from the command line, as here, gives the
# same 142-node mesh, but 1,338 and 9,179 nodes for the other two.
set -e
GMSH=${GMSH:-gmsh}
gcc -O2 -w -o mshtofem mshtofem.c -lm
gcc -O2 -w -o fem fem.c -lm

i=1
for factor in 0.1 0.03125 0.012; do        # 0.03125 = 1/32 gives the 32 divisions per side of my mesh 2
    mkdir -p mesh$i
    "$GMSH" unit_square.geo -2 -clscale $factor -format msh2 -o mesh$i/unstrucquad.msh > /dev/null
    (cd mesh$i && ../mshtofem unstrucquad > /dev/null && { ../fem > /dev/null || true; })   # fem.c's main() returns no exit code
    echo "mesh$i: size factor $factor, $(head -1 mesh$i/nodeinfo.txt) nodes, $(head -1 mesh$i/eleminfo.txt) quadrilaterals"
    i=$((i + 1))
done
