"""Fit a Gaussian mixture to an MRC density map, with an optional mask."""

from argparse import ArgumentParser
from pathlib import Path


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("reference_map", type=Path)
    parser.add_argument("--mask", type=Path, help="Mask map on the reference grid")
    parser.add_argument("--components", type=int, default=18,
                        help="Components outside the mask, or in the full map")
    parser.add_argument("--masked-components", type=int, default=7,
                        help="Components inside the mask")
    parser.add_argument("--samples", type=int, default=30000, help="Samples per fit")
    parser.add_argument("--threshold", type=float, default=0.0)
    parser.add_argument("--mask-threshold", type=float, default=0.116)
    parser.add_argument("--output", type=Path, required=True, help="Output GMM text file")
    args = parser.parse_args()

    if args.output.suffix != ".txt":
        parser.error("--output must end in .txt")

    from ETMap import MapLoader

    reference = MapLoader()
    reference.load_ET_map(str(args.reference_map))
    mask = None
    if args.mask is not None:
        mask = MapLoader()
        mask.load_ET_map(str(args.mask))

    data = reference.get_data_in_numpyarray(lowresmask=mask)
    coords, intensities = data[:, :3], data[:, 3]
    if mask is None:
        gmm, _ = reference.model_map_as_gmm(
            coords, intensities, args.components, args.samples, threshold=args.threshold,
        )
        weights, means, covariances = gmm.weights_, gmm.means_, gmm.covariances_
    else:
        inside = data[:, 4] > args.mask_threshold
        outside_gmm, _ = reference.model_map_as_gmm(
            coords[~inside], intensities[~inside], args.components, args.samples,
            threshold=args.threshold,
        )
        inside_gmm, _ = reference.model_map_as_gmm(
            coords[inside], intensities[inside], args.masked_components, args.samples,
            threshold=args.threshold,
        )
        weights, means, covariances = reference.combine_gmms([outside_gmm, inside_gmm])

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(reference.format_gmm_output(weights, means, covariances))
    reference.create_map_from_txt(str(args.output), str(args.reference_map), reference.get_voxel_size())


if __name__ == "__main__":
    main()
