"""Render a GMM onto a reference MRC grid with Gaussian smoothing."""

from argparse import ArgumentParser
from math import isfinite
from pathlib import Path


def grid_geometry(volume):
    header = volume.get_header()
    return (
        header.get_nx(), header.get_ny(), header.get_nz(),
        volume.get_spacing(), tuple(volume.get_origin()),
    )


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("gmm", type=Path, help="Input GMM text file")
    parser.add_argument("--reference", type=Path, required=True, help="MRC defining the output grid")
    parser.add_argument("--sigma", type=float, help="Smoothing standard deviation in Å (default: half a voxel)")
    parser.add_argument("--output", type=Path, required=True, help="Output visualization MRC")
    args = parser.parse_args()

    for path in (args.gmm, args.reference):
        if not path.is_file():
            parser.error(f"Input file not found: {path}")
    if args.output.resolve() in (args.gmm.resolve(), args.reference.resolve()):
        parser.error("Choose a separate output path for the visualization.")

    import IMP
    import IMP.algebra
    import IMP.atom
    import IMP.core
    import IMP.em
    import IMP.isd.gmm_tools

    reference = IMP.em.read_map(str(args.reference), IMP.em.MRCReaderWriter())
    spacing = reference.get_spacing()
    sigma = spacing / 2 if args.sigma is None else args.sigma
    if not isfinite(sigma) or sigma <= 0:
        parser.error("--sigma must be positive and finite.")

    particles = []
    model = IMP.Model()
    IMP.isd.gmm_tools.decorate_gmm_from_text(str(args.gmm), particles, model)
    if not particles:
        parser.error(f"No Gaussian components found in {args.gmm}.")

    # Convolution with an isotropic Gaussian adds sigma² to each principal variance.
    shapes = []
    weights = []
    for particle in particles:
        gaussian = IMP.core.Gaussian(particle).get_gaussian()
        variances = IMP.algebra.Vector3D(*(v + sigma ** 2 for v in gaussian.get_variances()))
        shapes.append(IMP.algebra.Gaussian3D(gaussian.get_reference_frame(), variances))
        weights.append(IMP.atom.Mass(particle).get_mass())

    grid = IMP.algebra.get_rasterized_fast(
        shapes, weights, spacing, IMP.em.get_bounding_box(reference), 5.0,
    )
    rendered = IMP.em.create_density_map(grid)
    if grid_geometry(rendered) != grid_geometry(reference):
        raise RuntimeError("The rendered map does not match the reference grid.")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    IMP.em.write_map(rendered, str(args.output), IMP.em.MRCReaderWriter())
    print(f"Wrote {args.output} with σ = {sigma:g} Å on the reference grid.")


if __name__ == "__main__":
    main()
