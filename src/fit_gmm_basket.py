"""Fit the 500-component NRIRCR_C1 basket model from prepared density and mask maps."""

from argparse import ArgumentParser
from pathlib import Path


DENSITY_THRESHOLD = 0.1
MASK_THRESHOLD = 0.3
Z_CUTOFF = -20.0
SAMPLES_PER_REGION = 100_000
UNOCCUPIED_COMPONENTS = 450
OCCUPIED_COMPONENTS = 50
OUTPUT_STEM = "NRIRCR_gmmFit_withMask_Res30_gm500"


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("reference_map", type=Path, help="Dusted and smoothed membrane-removed MRC")
    parser.add_argument("--mask", type=Path, required=True, help="Combined 30 Å structural mask MRC")
    parser.add_argument("--output-dir", type=Path, default=Path("output/basket"))
    args = parser.parse_args()

    for path in (args.reference_map, args.mask):
        if not path.is_file():
            parser.error(f"Input map not found: {path}. Unpack the MRC from its ZIP first.")

    from ETMap import MapLoader

    reference = MapLoader()
    reference.load_ET_map(str(args.reference_map))
    mask = MapLoader()
    mask.load_ET_map(str(args.mask))

    reference_bounds = reference.get_bounding_box()
    mask_bounds = mask.get_bounding_box()
    same_bounds = all(
        tuple(reference_bounds.get_corner(i)) == tuple(mask_bounds.get_corner(i))
        for i in (0, 1)
    )
    if (
        not same_bounds
        or reference.get_voxel_size() != mask.get_voxel_size()
        or reference.get_num_voxels() != mask.get_num_voxels()
    ):
        parser.error("The combined structural mask must be aligned to the reference map grid.")

    data = reference.get_data_in_numpyarray(lowresmask=mask)
    valid = (data[:, 3] > DENSITY_THRESHOLD) & (data[:, 2] < Z_CUTOFF)
    occupied = data[:, 4] > MASK_THRESHOLD
    outside = valid & ~occupied
    inside = valid & occupied
    if not outside.any() or not inside.any():
        parser.error("The basket cutoffs must select voxels both outside and inside the mask.")

    unoccupied_gmm, _ = reference.model_map_as_gmm(
        data[outside, :3], data[outside, 3], UNOCCUPIED_COMPONENTS,
        SAMPLES_PER_REGION, threshold=DENSITY_THRESHOLD,
    )
    occupied_gmm, _ = reference.model_map_as_gmm(
        data[inside, :3], data[inside, 3], OCCUPIED_COMPONENTS,
        SAMPLES_PER_REGION, threshold=DENSITY_THRESHOLD,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for gmm, suffix in ((unoccupied_gmm, "_unoccu"), (occupied_gmm, "_occu")):
        output = args.output_dir / f"{OUTPUT_STEM}{suffix}.txt"
        output.write_text(reference.format_gmm_output(gmm.weights_, gmm.means_, gmm.covariances_))

    combined = args.output_dir / f"{OUTPUT_STEM}.txt"
    weights, means, covariances = reference.combine_gmms([unoccupied_gmm, occupied_gmm])
    combined.write_text(reference.format_gmm_output(weights, means, covariances))
    print(f"Wrote {combined}")
    reference.create_map_from_txt(str(combined), str(args.reference_map), reference.get_voxel_size())


if __name__ == "__main__":
    main()
